#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Subtitle Studio — 视频字幕制作 + 翻译工具

流程：视频 → 提音频 → ASR 转写 → 翻译 → 输出 SRT

用法：
    python subtitle_studio.py video.mp4                  # 转写+翻译（默认日语→中文）
    python subtitle_studio.py a.mp4 b.mkv c.mp4          # 批量
    python subtitle_studio.py --gui                       # 图形界面
    python subtitle_studio.py --no-translate v.mp4        # 只转写
    python subtitle_studio.py --from-srt v.ja.srt         # 已有字幕，只翻译
    python subtitle_studio.py --lang auto v.mp4           # 自动识别语种

输出（与视频同目录）：
    video.ja.srt   原文
    video.zh.srt   译文
    video.bi.srt   双语（--bilingual）

设计要点：
  * 整段转写，不使用分块 —— 时间轴唯一，不存在逐块漂移
  * VAD 默认关闭（开启会吞掉片头长静音后的语音）
  * 翻译走本地 Hy-MT3-1.8B（OpenAI 兼容），服务未起时自动拉起
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"

DEFAULTS = {
    # kotoba-whisper 日语微调（faster-whisper CT2 格式）
    "model_dir": r"F:\1\autosub\model",
    "model_fallback": "large-v3",
    "ffmpeg_candidates": [r"D:\tools\ffmpeg.exe", r"F:\1\autosub\bin\ffmpeg.exe"],
    "work_dir": str(ROOT / "work"),
    # 本地翻译服务
    "translate_endpoint": "http://127.0.0.1:8095",
    "translate_model": "Hy-MT3-1.8B",
    "translate_start_bat": r"D:\aimodel\Hy-MT3-1.8B\start-hymt3.bat",
    "translate_timeout": 30,
    # ASR 参数
    "asr_backend": "kotoba",          # kotoba | cohere
    "cohere_dir": r"D:\aimodel\cohere-transcribe-2",
    "beam_size": 5,
    "vad_filter": False,
    "no_speech_threshold": 0.9,
    "device": "cuda",
    "compute_type": "float16",
    # VAD 分段（关键）：先找出真正有人说话的区间，只对这些区间做识别。
    # 纯音乐/静音段会让 whisper 产生幻觉（实测每 30 秒硬凑一句）。
    "vad_threshold": 0.35,
    "vad_min_speech_ms": 150,
    "vad_min_silence_ms": 300,
    "vad_merge_gap": 0.8,      # 相邻语音段间隔小于此值就合并
    "vad_max_span": 20.0,      # 单块上限，避免过长导致跨句截断
    "vad_pad": 0.25,           # 每块前后留白，防止吃掉首尾音节
    # 翻译参数
    "batch_size": 8,
    "concurrency": 3,
    "max_line_chars": 90,
}

LANG_NAMES = {
    "ja": ("日语", "Japanese"),
    "en": ("英语", "English"),
    "zh": ("中文", "Chinese"),
    "ko": ("韩语", "Korean"),
    "auto": ("自动识别", "the source language"),
}

FFMPEG_FALLBACK_NAME = "ffmpeg.exe"


# ---------------------------------------------------------------- 基础设施

def log(msg):
    print(msg, flush=True)


def load_config():
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            user = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            cfg.update({k: v for k, v in user.items() if k in DEFAULTS})
        except Exception as e:
            log("[warn] config.json 读取失败，使用默认配置: %s" % e)
    return _resolve_paths(cfg)


# 哪些键是路径，需要按包根目录解析相对路径
_PATH_KEYS = ("model_dir", "cohere_dir", "work_dir", "translate_start_bat")
_PATH_LIST_KEYS = ("ffmpeg_candidates",)


def _resolve_paths(cfg):
    """把相对路径按项目根目录解析成绝对路径。

    支持两种布局，都能整体搬到任意盘符 / U 盘：
      * 仓库布局   root/subtitle_studio.py, root/models/...  -> base = root
      * 整合包布局 root/app/subtitle_studio.py, root/models/ -> base = root.parent

    判据用「本文件是否在名为 app 的目录里」，而不是看 models 是否存在 ——
    后者会被无关的兄弟目录误判（项目根旁边恰好也叫 models 就翻车）。
    """
    base = ROOT.parent if ROOT.name.lower() == "app" else ROOT
    for k in _PATH_KEYS:
        v = cfg.get(k)
        if isinstance(v, str) and v and not os.path.isabs(v):
            cfg[k] = str((base / v).resolve())
    for k in _PATH_LIST_KEYS:
        vals = cfg.get(k) or []
        cfg[k] = [str((base / v).resolve()) if isinstance(v, str) and v and not os.path.isabs(v) else v
                  for v in vals]
    return cfg


def find_ffmpeg(cfg):
    for p in cfg["ffmpeg_candidates"]:
        if Path(p).exists():
            return p
    found = shutil.which(FFMPEG_FALLBACK_NAME)
    if found:
        return found
    raise RuntimeError("找不到 ffmpeg。请把路径写进 config.json 的 ffmpeg_candidates。")


def safe_stem(name, limit=50):
    return re.sub(r"[^\w\-]", "_", name)[:limit]


def srt_ts(t):
    if t < 0:
        t = 0.0
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t - h * 3600 - m * 60
    return "%02d:%02d:%02d,%03d" % (h, m, int(s), int(round((s - int(s)) * 1000)) % 1000)


SRT_TS_RE = re.compile(r"(\d+):(\d\d):(\d\d)[,.](\d{1,3})")


def parse_ts(m):
    return (int(m.group(1)) * 3600 + int(m.group(2)) * 60
            + int(m.group(3)) + int(m.group(4).ljust(3, "0")) / 1000.0)


# ---------------------------------------------------------------- 音频提取

def extract_audio(cfg, video, work_dir):
    """16kHz 单声道 WAV。返回 (wav_path, duration_seconds)。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    wav = work_dir / (safe_stem(Path(video).stem) + ".wav")
    ffmpeg = find_ffmpeg(cfg)

    if wav.exists() and wav.stat().st_size > 2048 and wav.stat().st_mtime > os.path.getmtime(video):
        log("[audio] 复用缓存 %s" % wav.name)
        return wav, probe_duration(ffmpeg, video)

    log("[audio] 提取音频 -> %s" % wav.name)
    t0 = time.time()
    r = subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(video),
         "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("ffmpeg 提取音频失败:\n%s" % (r.stderr or "")[-800:])
    log("[audio] 完成 %.1fs" % (time.time() - t0))
    return wav, probe_duration(ffmpeg, video)


def probe_duration(ffmpeg, video):
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", r.stderr or "")
    if not m:
        return 0.0
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


# ---------------------------------------------------------------- ASR

class Transcriber:
    """ASR 封装。支持两种后端：

      * "kotoba"  — faster-whisper + kotoba-whisper v2.0 日语微调（默认，快）
      * "cohere"  — Cohere Transcribe 2.0（2.15B，日语 CER 更低，带字级时间戳）

    模型只加载一次，批量复用。
    """

    def __init__(self, cfg, on_status=None):
        self.cfg = cfg
        self.backend = cfg.get("asr_backend", "kotoba")
        self._model = None
        self._processor = None
        self._lock = threading.Lock()
        self.on_status = on_status or (lambda s: None)

    def _load(self):
        if self.backend == "cohere":
            return self._load_cohere()
        return self._load_kotoba()

    def _load_cohere(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            import torch
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

            mdir = self.cfg.get("cohere_dir", r"D:\aimodel\cohere-transcribe-2")
            if not Path(mdir, "model.safetensors").exists():
                raise RuntimeError(
                    "Cohere 模型未下载：%s\n请先运行 python cohere_asr.py 触发下载，"
                    "或改用 --backend kotoba" % mdir)
            device = self.cfg["device"]
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            t0 = time.time()
            self._processor = AutoProcessor.from_pretrained(mdir, local_files_only=True)
            self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                mdir, dtype=dtype, device_map=device, local_files_only=True)
            self._model.eval()
            self.on_status("Cohere 模型加载 %.1fs (%s)" % (time.time() - t0, device))
            return self._model

    def _load_kotoba(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            from faster_whisper import WhisperModel
            import torch

            model_ref = self.cfg["model_dir"]
            if not Path(model_ref).exists():
                model_ref = self.cfg["model_fallback"]
                self.on_status("模型目录不存在，回退到 %s" % model_ref)

            device = self.cfg["device"]
            ctype = self.cfg["compute_type"]
            if device == "cuda" and not torch.cuda.is_available():
                self.on_status("CUDA 不可用，改用 CPU")
                device, ctype = "cpu", "int8"

            t0 = time.time()
            self._model = WhisperModel(str(model_ref), device=device, compute_type=ctype)
            self.on_status("模型加载 %.1fs (%s/%s)" % (time.time() - t0, device, ctype))
            return self._model

    def transcribe(self, wav, lang="ja", progress=None):
        """VAD 引导的分段转写。返回 ([(start, end, text), ...], detected_lang)。

        为什么要先 VAD 再切：
          1. 无对白但有背景音乐/环境声的段落，whisper 会持续产生幻觉
             （实测某片前 7 分钟无人声，整段转写每 30 秒硬凑出一句「ごめん」）
          2. 把纯静音/纯音乐送给 whisper 既浪费算力又污染结果
        所以先用 silero VAD 找出真正有人说话的区间，把语音段合并成不长的
        块（默认上限 60s，避免跨句截断），只对这些块做识别，时间戳平移回
        全局。实测同一 10 分钟片：整段转写 53 条（大量幻觉），VAD 分段后
        只保留真实的 20 条完整对白。
        """
        model = self._load()
        wav = Path(wav)
        duration = self._wav_duration(wav)
        t0 = time.time()

        if self.backend == "cohere":
            return self._transcribe_cohere(wav, lang, progress, t0)

        regions = self._vad_regions(wav)
        if not regions:
            self.on_status("VAD 未检出任何人声，跳过")
            return [], lang

        speech_sec = sum(e - s for s, e in regions)
        self.on_status("VAD 检出 %d 段语音，合计 %.0fs / %.0fs"
                       % (len(regions), speech_sec, duration))

        all_cues = []
        detected = lang
        done_sec = 0.0
        for i, (rs, re_) in enumerate(regions):
            segs, detected = self._transcribe_span(model, wav, rs, re_, lang)
            all_cues.extend(segs)
            done_sec += (re_ - rs)
            if progress and speech_sec:
                progress(min(100, int(done_sec / speech_sec * 100)), done_sec,
                         time.time() - t0)

        out = self._dedupe(all_cues)
        elapsed = time.time() - t0
        realtime = (speech_sec / elapsed) if elapsed > 0 else 0
        self.on_status("转写完成 %d 条 / %.0fs 语音 / %.0fs 用时 (%.0fx)"
                       % (len(out), speech_sec, elapsed, realtime))
        return out, detected

    def _transcribe_cohere(self, wav, lang, progress, t0):
        """Cohere Transcribe 2.0 后端：直接整段喂，模型自带分段与时间戳。

        Cohere 2.0 与 whisper 不同 —— 它原生输出带时间戳的分段结果，
        不需要外部 VAD 预处理，也不像 whisper 那样对音乐段产生幻觉。
        """
        import torch

        model, processor = self._model, self._processor
        self.on_status("Cohere 转写中…")

        inputs = processor.apply_transcription_request(
            str(wav), language=None if lang == "auto" else lang)
        inputs = inputs.to(model.device, dtype=model.dtype)

        with torch.inference_mode():
            outputs = model.generate(**inputs, return_alignment_logits=True)

        try:
            decoded = processor.decode(outputs.sequences, skip_special_tokens=True,
                                       return_timestamps=True)
        except TypeError:
            decoded = processor.decode(outputs.sequences, skip_special_tokens=True)

        cues = []
        if isinstance(decoded, list):
            decoded = decoded[0]
        chunks = getattr(decoded, "chunks", None) or (decoded if isinstance(decoded, list) else None)
        if chunks:
            for ch in chunks:
                if isinstance(ch, dict):
                    ts = ch.get("timestamp") or (None, None)
                    text = (ch.get("text") or "").strip()
                    if text and ts[0] is not None:
                        cues.append((float(ts[0]), float(ts[1] or ts[0] + 2.0), text))
        else:
            # 没有分段信息时，退回整段一句话
            text = decoded if isinstance(decoded, str) else str(decoded)
            dur = self._wav_duration(wav)
            if text.strip():
                cues.append((0.0, dur, text.strip()))

        elapsed = time.time() - t0
        rate = (self._wav_duration(wav) / elapsed) if elapsed > 0 else 0
        self.on_status("Cohere 转写完成 %d 条 / %.0fs 用时 (%.0fx)"
                       % (len(cues), elapsed, rate))
        return cues, (lang if lang != "auto" else "ja")

    def _vad_regions(self, wav):
        """用 silero VAD 找出语音区间，并合并成不超过 max_span 的块。"""
        try:
            from faster_whisper.vad import VadOptions, get_speech_timestamps
            from faster_whisper.audio import decode_audio
            import numpy as np
        except Exception as e:
            self.on_status("VAD 不可用，退回整段识别: %s" % e)
            return None

        audio = decode_audio(str(wav), sampling_rate=16000)
        if len(audio) == 0:
            return []

        opts = VadOptions(
            threshold=float(self.cfg.get("vad_threshold", 0.5)),
            min_speech_duration_ms=int(self.cfg.get("vad_min_speech_ms", 250)),
            min_silence_duration_ms=int(self.cfg.get("vad_min_silence_ms", 500)),
        )
        stamps = get_speech_timestamps(audio, opts)
        if not stamps:
            return []

        # 转成秒，合并间隔很小的相邻段
        raw = [(t["start"] / 16000.0, t["end"] / 16000.0) for t in stamps]
        merge_gap = float(self.cfg.get("vad_merge_gap", 0.8))
        merged = []
        for s, e in raw:
            if merged and s - merged[-1][1] <= merge_gap:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))

        # 限制单块时长，避免跨太长导致截断；超长的按 max_span 均分
        max_span = float(self.cfg.get("vad_max_span", 60.0))
        pad = float(self.cfg.get("vad_pad", 0.25))
        spans = []
        for s, e in merged:
            s = max(0.0, s - pad)
            e = min(self._wav_duration(wav), e + pad)
            while e - s > max_span:
                spans.append((s, s + max_span))
                s += max_span
            if e - s > 0.2:
                spans.append((s, e))
        return spans

    def _transcribe_span(self, model, wav, start, end, lang):
        """识别单个语音区间，时间戳平移回全局。"""
        import tempfile

        clip = None
        src = str(wav)
        try:
            if start > 0.01 or end < self._wav_duration(wav) - 0.01:
                ffmpeg = find_ffmpeg(self.cfg)
                fd, clip = tempfile.mkstemp(suffix=".wav", prefix="ss_")
                os.close(fd)
                # 必须重编码，不能用 -c copy：WAV 按字节 copy 会切在采样点
                # 中间，导致音频错位甚至时长读错，进而让 whisper 少出字幕。
                r = subprocess.run(
                    [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                     "-ss", "%.3f" % start, "-t", "%.3f" % (end - start),
                     "-i", str(wav),
                     "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", clip],
                    capture_output=True, text=True, encoding="utf-8", errors="replace")
                if r.returncode != 0:
                    raise RuntimeError("切段失败: %s" % (r.stderr or "")[-300:])
                src = clip

            segs, info = model.transcribe(
                src,
                language=None if lang == "auto" else lang,
                beam_size=self.cfg["beam_size"],
                vad_filter=False,
                condition_on_previous_text=False,
                no_speech_threshold=self.cfg.get("no_speech_threshold", 0.9),
            )
            out = []
            for s in segs:
                text = (s.text or "").strip()
                if not text or not re.search(r"\w", text):
                    continue
                gs = start + float(s.start)
                ge = min(end, start + float(s.end))
                if ge - gs < 0.15:
                    continue
                out.append((gs, ge, text))
            return out, getattr(info, "language", lang)
        finally:
            if clip and os.path.exists(clip):
                try:
                    os.remove(clip)
                except OSError:
                    pass
        elapsed = time.time() - t0
        rate = (duration / elapsed) if elapsed > 0 else 0
        self.on_status("转写完成 %d 条 / %.0fs 音频 / %.0fs 用时 (%.0fx)"
                       % (len(out), duration, elapsed, rate))
        return out, getattr(info, "language", lang)

    def _run(self, model, wav, lang, offset, progress, clip_len, ffmpeg):
        """保留给需要分段处理的场景（当前主流程不用）。"""
        segs, info = model.transcribe(
            str(wav), language=None if lang == "auto" else lang,
            beam_size=self.cfg["beam_size"], vad_filter=self.cfg["vad_filter"],
            condition_on_previous_text=False)
        out = []
        for s in segs:
            text = (s.text or "").strip()
            if text and re.search(r"\w", text):
                out.append((float(s.start), float(s.end), text))
        return out, getattr(info, "language", lang)

    @staticmethod
    def _wav_duration(wav):
        """读 WAV 头算时长（16kHz/16bit/单声道）。"""
        try:
            size = Path(wav).stat().st_size
            return max(0.0, (size - 44) / (16000 * 2))
        except OSError:
            return 0.0

    @staticmethod
    def _dedupe(cues):
        """只做去重，不做合并。

        早期版本会把「间隔小于 0.4 秒」的相邻条目合并成一整句，结果把
        VAD 辛辛苦苦切好的短句又粘回十几秒的长条 —— 因为相邻语音块之间
        本来就是无缝衔接（间隔 0.1 秒左右），一合并就全粘一起了。
        现在只去掉完全重复的条目，保留 whisper 自己给的句子边界。
        """
        if not cues:
            return cues
        out = [list(cues[0])]
        for start, end, text in cues[1:]:
            prev = out[-1]
            # 完全重复（同文本且时间几乎相同）才丢
            if text == prev[2] and abs(start - prev[0]) < 1.0:
                # 保留更长的那条
                if (end - start) > (prev[1] - prev[0]):
                    prev[0], prev[1] = start, end
                continue
            # 前置重叠（前一条吞掉了后一条的开头）就跳过
            if start < prev[1] - 0.05 and text in prev[2]:
                continue
            out.append([start, end, text])
        out.sort(key=lambda x: x[0])
        return [(c[0], c[1], c[2]) for c in out]


# ---------------------------------------------------------------- 翻译

class Translator:
    """本地 Hy-MT3（OpenAI 兼容接口）。批式翻译，失败自动逐条回退。"""

    def __init__(self, cfg, on_status=None):
        self.cfg = cfg
        self.base = cfg["translate_endpoint"].rstrip("/")
        self.model = cfg["translate_model"]
        self.timeout = cfg["translate_timeout"]
        self.on_status = on_status or (lambda s: None)

    # -- 服务可用性
    def healthy(self, timeout=2.0):
        try:
            req = urllib.request.Request(self.base + "/v1/models")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def ensure_running(self, wait=90):
        if self.healthy():
            return True
        bat = Path(self.cfg["translate_start_bat"])
        if not bat.exists():
            self.on_status("翻译服务未运行，且找不到启动脚本 %s" % bat)
            return False
        self.on_status("翻译服务未运行，正在拉起…")
        subprocess.Popen(["cmd", "/c", "start", "", str(bat)],
                         cwd=str(bat.parent), shell=False,
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
        t0 = time.time()
        while time.time() - t0 < wait:
            time.sleep(2)
            if self.healthy():
                self.on_status("翻译服务就绪 (%.0fs)" % (time.time() - t0))
                return True
        self.on_status("翻译服务启动超时")
        return False

    # -- 单次请求
    def _chat(self, prompt, max_tokens=512):
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "top_p": 0.8,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.base + "/v1/chat/completions", data=data,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            body = json.loads(r.read().decode("utf-8"))
        return (body["choices"][0]["message"]["content"] or "").strip()

    # -- 单条
    def translate_one(self, text, src_lang="ja", dst_lang="zh"):
        src_name = LANG_NAMES.get(src_lang, ("日语", "Japanese"))[1]
        prompt = (
            "Translate the following subtitle line from %s into Simplified Chinese. "
            "Output only the translation, no explanation, no quotes, no numbering.\n\n%s"
            % (src_name, text)
        )
        return self._clean(self._chat(prompt, max_tokens=256))

    # -- 批量（带编号，失败回退）
    def translate_batch(self, lines, src_lang="ja", dst_lang="zh"):
        src_name = LANG_NAMES.get(src_lang, ("日语", "Japanese"))[1]
        numbered = "\n".join("%d. %s" % (i + 1, t) for i, t in enumerate(lines))
        prompt = (
            "Translate each numbered subtitle line from %s into Simplified Chinese. "
            "Keep the same numbering and order. Output only lines in the form "
            "'N. translation', no extra commentary.\n\n%s" % (src_name, numbered)
        )
        raw = self._chat(prompt, max_tokens=min(2048, 96 * len(lines) + 128))
        got = {}
        for line in raw.splitlines():
            m = re.match(r"^\s*(\d+)\s*[.、)]\s*(.+?)\s*$", line)
            if m:
                idx = int(m.group(1)) - 1
                if 0 <= idx < len(lines):
                    got[idx] = self._clean(m.group(2))
        if len(got) == len(lines) and all(v for v in got.values()):
            return [got[i] for i in range(len(lines))]
        # 回退：逐条
        self.on_status("批量对齐失败，逐条重译 %d 条" % len(lines))
        return [self.translate_one(t, src_lang, dst_lang) for t in lines]

    @staticmethod
    def _clean(s):
        s = s.strip()
        s = re.sub(r"^\d+\s*[.、)]\s*", "", s)      # 去掉残留编号
        s = s.strip().strip('"').strip("“”").strip()
        return s

    def translate_all(self, texts, src_lang="ja", dst_lang="zh", progress=None):
        """并发批式翻译，保持顺序。"""
        from concurrent.futures import ThreadPoolExecutor

        n = len(texts)
        if n == 0:
            return []
        bs = max(1, int(self.cfg["batch_size"]))
        chunks = [texts[i:i + bs] for i in range(0, n, bs)]
        results = [None] * n
        done = {"c": 0}
        lock = threading.Lock()

        def work(start_idx, chunk):
            local = self.translate_batch(chunk, src_lang, dst_lang)
            for j, tr in enumerate(local):
                results[start_idx + j] = tr
            with lock:
                done["c"] += len(chunk)
                if progress:
                    progress(done["c"], n)

        workers = max(1, min(int(self.cfg["concurrency"]), len(chunks)))
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = []
            idx = 0
            for ch in chunks:
                futures.append(ex.submit(work, idx, ch))
                idx += len(ch)
            for f in futures:
                f.result()
        return [(r or "") for r in results]


# ---------------------------------------------------------------- SRT 读写

def write_srt(path, cues):
    """cues: [(start, end, text)] 或 [(start, end, text, translated)]"""
    path = Path(path)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i, cue in enumerate(cues, 1):
            start, end, text = cue[0], cue[1], cue[2]
            extra = cue[3] if len(cue) > 3 and cue[3] else None
            body = text if not extra else (text + "\n" + extra)
            f.write("%d\n%s --> %s\n%s\n\n" % (i, srt_ts(start), srt_ts(end), body))
    return path


def read_srt(path):
    """返回 [(start, end, text)]，多行文本用换行拼接。"""
    raw = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\n\s*\n", raw.strip())
    cues = []
    for b in blocks:
        lines = [l for l in b.splitlines() if l.strip()]
        if not lines:
            continue
        # 找到含时间轴的行
        ts_idx = None
        for i, l in enumerate(lines):
            if "-->" in l:
                ts_idx = i
                break
        if ts_idx is None:
            continue
        m = re.match(r"\s*(\d+:\d\d:\d\d[,.]\d{1,3})\s*-->\s*(\d+:\d\d:\d\d[,.]\d{1,3})", lines[ts_idx])
        if not m:
            continue
        start = parse_ts(SRT_TS_RE.search(m.group(1)))
        end = parse_ts(SRT_TS_RE.search(m.group(2)))
        text = " ".join(lines[ts_idx + 1:]).strip()
        if text:
            cues.append((start, end, text))
    return cues


# ---------------------------------------------------------------- 主流程

def process_video(cfg, video, option, transcriber, translator, logf=log):
    video = Path(video).resolve()
    if not video.exists():
        logf("[skip] 文件不存在: %s" % video)
        return False

    stem = video.stem
    out_dir = video.parent
    ja_srt = out_dir / (stem + ".ja.srt")
    zh_srt = out_dir / (stem + ".zh.srt")
    bi_srt = out_dir / (stem + ".bi.srt")

    logf("\n=== %s" % video.name)

    # 1) 得到原文条目
    if option.from_srt:
        src_srt = Path(option.from_srt) if Path(option.from_srt).is_absolute() else video.parent / option.from_srt
        if not src_srt.exists():
            logf("[error] 找不到源字幕 %s" % src_srt)
            return False
        cues = read_srt(src_srt)
        logf("[srt] 读入 %d 条 <- %s" % (len(cues), src_srt.name))
        detected = option.lang if option.lang != "auto" else "ja"
    else:
        if ja_srt.exists() and not option.overwrite:
            cues = read_srt(ja_srt)
            logf("[srt] 复用已存在 %s（%d 条），用 --overwrite 可重转" % (ja_srt.name, len(cues)))
            detected = option.lang if option.lang != "auto" else "ja"
        else:
            wav, duration = extract_audio(cfg, video, Path(cfg["work_dir"]))
            logf("[asr] 开始转写（%s）" % LANG_NAMES.get(option.lang, (option.lang,))[0])

            def prog(pct, sec, el):
                logf("[asr] %3d%%  %.0fs 音频 / %.0fs 用时" % (pct, sec, el))

            cues, detected = transcriber.transcribe(wav, option.lang, prog)
            if not cues:
                logf("[error] 没有识别到字幕内容")
                return False
            write_srt(ja_srt, cues)
            logf("[out] 原文 -> %s (%d 条)" % (ja_srt.name, len(cues)))

    if not option.translate or option.no_translate:
        if option.bilingual:
            logf("[skip] 未启用翻译，双语文件跳过")
        return True

    # 2) 翻译
    if zh_srt.exists() and not option.overwrite:
        logf("[srt] 复用已存在 %s，跳过翻译（--overwrite 可重译）" % zh_srt.name)
        if option.bilingual:
            existing = read_srt(zh_srt)
            if len(existing) == len(cues):
                write_srt(bi_srt, [(c[0], c[1], c[2], existing[i][2]) for i, c in enumerate(cues)])
                logf("[out] 双语 -> %s" % bi_srt.name)
        return True

    if not translator.ensure_running():
        # 原文已经落盘，这是部分成功，不能算整单失败
        logf("[warn] 翻译服务不可用，原文已保存：%s" % ja_srt.name)
        logf("[warn] 稍后启动翻译服务后可只跑翻译（--from-srt）")
        return True

    src_lang = detected if detected and detected != "auto" else "ja"
    texts = [c[2] for c in cues]
    logf("[mt] 翻译 %d 条（%s → 中文）" % (len(texts), LANG_NAMES.get(src_lang, (src_lang,))[0]))
    t0 = time.time()

    def mt_prog(done, total):
        if done % 20 == 0 or done == total:
            logf("[mt] %d/%d" % (done, total))

    translated = translator.translate_all(texts, src_lang, "zh", mt_prog)
    logf("[mt] 完成 %.1fs" % (time.time() - t0))

    # 3) 落盘
    write_srt(zh_srt, [(cues[i][0], cues[i][1], translated[i]) for i in range(len(cues))])
    logf("[out] 译文 -> %s" % zh_srt.name)

    if option.bilingual:
        write_srt(bi_srt, [(cues[i][0], cues[i][1], cues[i][2], translated[i])
                           for i in range(len(cues))])
        logf("[out] 双语 -> %s" % bi_srt.name)
    return True


def main_cli(args, cfg):
    videos = list(args.files)
    if not videos:
        log("[error] 没有输入文件")
        return 2

    transcriber = Transcriber(cfg, on_status=log)
    translator = Translator(cfg, on_status=log)

    ok = 0
    for v in videos:
        try:
            if process_video(cfg, v, args, transcriber, translator):
                ok += 1
        except Exception as e:
            log("[error] %s: %s" % (Path(v).name, e))
    log("\n完成 %d/%d" % (ok, len(videos)))
    return 0 if ok == len(videos) else 1


# ---------------------------------------------------------------- GUI

def main_gui(cfg):
    import tkinter as tk
    from tkinter import filedialog, ttk

    root = tk.Tk()
    root.title("字幕工作室 — 转写 + 翻译")
    root.geometry("820x560")
    root.configure(bg="#1e1e1e")

    state = {"running": False, "files": [], "stop": False}
    style = ttk.Style()
    style.theme_use("clam")

    tk.Label(root, text="视频字幕制作 + 翻译", font=("Microsoft YaHei UI", 15, "bold"),
             bg="#1e1e1e", fg="#e0e0e0").pack(pady=(14, 2))
    tk.Label(root, text="拖放或选择视频 → 自动转写 → 自动翻译 → 同目录输出 SRT",
             font=("Microsoft YaHei UI", 9), bg="#1e1e1e", fg="#888").pack(pady=(0, 10))

    opts = tk.Frame(root, bg="#1e1e1e")
    opts.pack(fill="x", padx=18)

    lang_var = tk.StringVar(value="ja")
    tk.Label(opts, text="语种", bg="#1e1e1e", fg="#ccc",
             font=("Microsoft YaHei UI", 9)).grid(row=0, column=0, padx=(0, 6))
    ttk.Combobox(opts, textvariable=lang_var, width=10, state="readonly",
                 values=["ja", "en", "zh", "ko", "auto"]).grid(row=0, column=1, padx=(0, 18))

    trans_var = tk.BooleanVar(value=True)
    bi_var = tk.BooleanVar(value=False)
    ow_var = tk.BooleanVar(value=False)
    tk.Checkbutton(opts, text="翻译成中文", variable=trans_var, bg="#1e1e1e", fg="#ccc",
                   selectcolor="#2d2d2d", activebackground="#1e1e1e",
                   activeforeground="#fff").grid(row=0, column=2, padx=(0, 12))
    tk.Checkbutton(opts, text="同时输出双语", variable=bi_var, bg="#1e1e1e", fg="#ccc",
                   selectcolor="#2d2d2d", activebackground="#1e1e1e",
                   activeforeground="#fff").grid(row=0, column=3, padx=(0, 12))
    tk.Checkbutton(opts, text="覆盖已有", variable=ow_var, bg="#1e1e1e", fg="#ccc",
                   selectcolor="#2d2d2d", activebackground="#1e1e1e",
                   activeforeground="#fff").grid(row=0, column=4)

    listbox = tk.Listbox(root, bg="#252526", fg="#ddd", height=7,
                         selectbackground="#094771", relief="flat",
                         font=("Consolas", 9))
    listbox.pack(fill="x", padx=18, pady=10)

    btns = tk.Frame(root, bg="#1e1e1e")
    btns.pack(fill="x", padx=18)

    def add_files():
        paths = filedialog.askopenfilenames(
            title="选择视频",
            filetypes=[("视频", "*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.ts *.m2ts *.webm *.rmvb"),
                       ("全部", "*.*")])
        for p in paths:
            if p not in state["files"]:
                state["files"].append(p)
                listbox.insert("end", "  " + Path(p).name)

    def clear_list():
        state["files"].clear()
        listbox.delete(0, "end")

    def add_btn(txt, cmd, color):
        b = tk.Button(btns, text=txt, command=cmd, bg=color, fg="#fff",
                      relief="flat", padx=16, pady=6,
                      font=("Microsoft YaHei UI", 9), cursor="hand2")
        b.pack(side="left", padx=(0, 8))
        return b

    add_btn("添加视频", add_files, "#3a3d41")
    add_btn("清空", clear_list, "#3a3d41")

    progress = ttk.Progressbar(root, mode="determinate")
    progress.pack(fill="x", padx=18, pady=(14, 6))

    logbox = tk.Text(root, bg="#111", fg="#9cdcfe", height=13, relief="flat",
                     font=("Consolas", 9), state="disabled")
    logbox.pack(fill="both", expand=True, padx=18, pady=(0, 14))

    def ui_log(msg):
        def _do():
            logbox.configure(state="normal")
            logbox.insert("end", msg + "\n")
            logbox.see("end")
            logbox.configure(state="disabled")
        root.after(0, _do)

    def start():
        if state["running"]:
            return
        if not state["files"]:
            ui_log("[!] 请先添加视频文件")
            return
        state["running"] = True
        state["stop"] = False
        start_btn.configure(state="disabled", text="处理中…")
        progress["value"] = 0

        opts_obj = argparse.Namespace(
            files=list(state["files"]), lang=lang_var.get(),
            translate=trans_var.get(), no_translate=not trans_var.get(),
            bilingual=bi_var.get(), overwrite=ow_var.get(),
            from_srt=None,
        )

        def worker():
            transcriber = Transcriber(cfg, on_status=ui_log)
            translator = Translator(cfg, on_status=ui_log)
            if opts_obj.translate:
                translator.ensure_running()
            total = len(opts_obj.files)
            for i, v in enumerate(opts_obj.files):
                if state["stop"]:
                    break
                ui_log("\n──────── [%d/%d] %s ────────" % (i + 1, total, Path(v).name))
                try:
                    process_video(cfg, v, opts_obj, transcriber, translator, logf=ui_log)
                except Exception as e:
                    ui_log("[error] %s" % e)
                progress["value"] = (i + 1) / total * 100
                root.update_idletasks()
            ui_log("\n全部完成。SRT 已输出到各自视频所在目录。")
            state["running"] = False
            root.after(0, lambda: start_btn.configure(state="normal", text="开始处理"))

        threading.Thread(target=worker, daemon=True).start()

    start_btn = add_btn("开始处理", start, "#0e639c")

    tk.Label(root, text="提示：输出 video.ja.srt（原文） / video.zh.srt（译文），LLPlayer 会自动加载同名字幕",
             bg="#1e1e1e", fg="#666", font=("Microsoft YaHei UI", 8)).pack(pady=(0, 8))

    root.mainloop()
    return 0


# ---------------------------------------------------------------- 入口

def build_parser():
    ap = argparse.ArgumentParser(
        description="视频字幕制作 + 翻译（离线整段转写，输出 SRT）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n  python subtitle_studio.py a.mp4\n  python subtitle_studio.py --gui\n"
               "  python subtitle_studio.py --from-srt a.ja.srt a.mp4")
    ap.add_argument("files", nargs="*", help="视频文件")
    ap.add_argument("--gui", action="store_true", help="打开图形界面")
    ap.add_argument("--lang", default="ja", choices=list(LANG_NAMES.keys()), help="源语种，默认 ja")
    ap.add_argument("--translate", action="store_true", default=True, help="翻译成中文（默认开）")
    ap.add_argument("--no-translate", action="store_true", help="只转写不翻译")
    ap.add_argument("--bilingual", action="store_true", help="额外输出双语 SRT")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有 SRT")
    ap.add_argument("--from-srt", default=None, help="已有原文 SRT，只做翻译")
    ap.add_argument("--backend", default=None, choices=["kotoba", "cohere"],
                    help="ASR 后端：kotoba（快）/ cohere（更准，带时间戳）")
    ap.add_argument("--check", action="store_true", help="检查环境")
    return ap


def self_check(cfg):
    print("=== 环境检查 ===")
    try:
        print("ffmpeg :", find_ffmpeg(cfg))
    except Exception as e:
        print("ffmpeg : 缺失 -", e)
    mp = Path(cfg["model_dir"])
    print("模型   :", mp, "存在" if mp.exists() else "缺失")
    try:
        import faster_whisper
        print("faster-whisper:", faster_whisper.__version__)
    except Exception as e:
        print("faster-whisper: 缺失 -", e)
    try:
        import torch
        print("torch  :", torch.__version__, "cuda", torch.cuda.is_available())
    except Exception as e:
        print("torch  : 缺失 -", e)
    t = Translator(cfg)
    print("翻译服务:", "在线" if t.healthy() else "离线（处理时会自动拉起）")
    return 0


def main():
    ap = build_parser()
    args = ap.parse_args()
    cfg = load_config()

    if args.check:
        return self_check(cfg)
    if getattr(args, "backend", None):
        cfg["asr_backend"] = args.backend
    if args.gui or not args.files:
        return main_gui(cfg)
    return main_cli(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
