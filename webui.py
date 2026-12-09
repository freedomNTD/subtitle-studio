#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Subtitle Studio — 本地 Web UI 服务

用标准库 http.server 起一个本地服务，浏览器打开就是界面。
零第三方依赖（tkinter 都不需要），样式完全可控。

启动：python webui.py [--port 8899] [--open]
"""

import argparse
import json
import mimetypes
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = ROOT.parent

sys.path.insert(0, str(ROOT))
import subtitle_studio as S  # noqa: E402

# ---------------------------------------------------------------- 任务状态

class Job:
    def __init__(self, jid, video, opts):
        self.id = jid
        self.video = Path(video)
        self.opts = opts
        self.status = "queued"      # queued | running | done | error | skipped
        self.stage = ""             # 提取音频 / 转写 / 翻译 / 写文件
        self.percent = 0.0
        self.detail = ""
        self.message = ""
        self.outputs = []
        self.started = None
        self.finished = None


class JobStore:
    def __init__(self):
        self.lock = threading.Lock()
        self.jobs = {}
        self.order = []
        self.seq = 0
        self.running = False
        self.cancelled = threading.Event()

    def create(self, video, opts):
        with self.lock:
            self.seq += 1
            jid = "j%d" % self.seq
            job = Job(jid, video, opts)
            self.jobs[jid] = job
            self.order.append(jid)
            return job

    def get(self, jid):
        with self.lock:
            return self.jobs.get(jid)

    def all(self):
        with self.lock:
            return [self.jobs[i] for i in self.order]

    def clear_finished(self):
        with self.lock:
            keep = []
            for i in self.order:
                j = self.jobs[i]
                if j.status in ("done", "error", "skipped"):
                    del self.jobs[i]
                else:
                    keep.append(i)
            self.order = keep


STORE = JobStore()


# ---------------------------------------------------------------- 处理线程

def _fmt_size(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return "%.1f %s" % (n, unit)
        n /= 1024.0
    return "%.1f TB" % n


def run_job(job, cfg):
    """在后台线程里处理单个视频，实时更新 job 状态。"""
    try:
        job.status = "running"
        job.started = time.time()

        video = job.video
        option = argparse.Namespace(
            lang=job.opts.get("lang", "ja"),
            translate=job.opts.get("translate", True),
            no_translate=not job.opts.get("translate", True),
            bilingual=job.opts.get("bilingual", False),
            overwrite=job.opts.get("overwrite", False),
            from_srt=None,
        )

        def logf(msg):
            job.message = msg
            # 从消息里推断阶段与百分比
            if "提取音频" in msg:
                job.stage, job.percent = "提取音频", 3
            elif "开始转写" in msg:
                job.stage, job.percent = "转写中", 8
            elif msg.startswith("[asr]") and "%" in msg:
                m = re.search(r"(\d+)%", msg)
                if m:
                    job.stage = "转写中"
                    job.percent = 8 + float(m.group(1)) * 0.62
            elif "VAD 检出" in msg:
                job.stage = "语音检测"
                job.detail = msg
            elif "翻译" in msg and "条" in msg:
                job.stage, job.percent = "翻译中", 72
            elif msg.startswith("[mt]") and "/" in msg:
                m = re.search(r"(\d+)/(\d+)", msg)
                if m:
                    job.stage = "翻译中"
                    job.percent = 72 + float(m.group(1)) / max(1, float(m.group(2))) * 26
            elif "原文 ->" in msg or "译文 ->" in msg or "双语 ->" in msg:
                job.stage, job.percent = "保存文件", 98
            elif "完成" in msg:
                job.stage, job.percent = "已完成", 100

        transcriber = S.Transcriber(cfg, on_status=logf)
        translator = S.Translator(cfg, on_status=logf)

        ok = S.process_video(cfg, video, option, transcriber, translator, logf=logf)

        if ok:
            job.status = "done"
            job.percent = 100
            job.stage = "已完成"
            stem = video.stem
            for suffix in (".ja.srt", ".zh.srt", ".bi.srt"):
                p = video.parent / (stem + suffix)
                if p.exists():
                    job.outputs.append({
                        "name": p.name,
                        "path": str(p),
                        "size": _fmt_size(p.stat().st_size),
                        "cues": _count_cues(p),
                    })
        else:
            job.status = "skipped"
            job.stage = "跳过"
    except Exception as e:
        job.status = "error"
        job.stage = "出错"
        job.message = "%s: %s" % (type(e).__name__, e)
        job.detail = traceback.format_exc()[-1500:]
    finally:
        job.finished = time.time()


def _count_cues(path):
    try:
        return len(S.read_srt(path))
    except Exception:
        return 0


def worker_loop(cfg):
    while True:
        pending = [j for j in STORE.all() if j.status == "queued"]
        if not pending:
            STORE.running = False
            time.sleep(0.4)
            continue
        STORE.running = True
        job = pending[0]
        run_job(job, cfg)


# ---------------------------------------------------------------- HTTP 服务

class Handler(BaseHTTPRequestHandler):
    server_version = "SubtitleStudio/1.0"

    def log_message(self, fmt, *args):
        pass  # 静音访问日志

    # ---- 工具
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    # ---- 路由
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        path = u.path
        qs = urllib.parse.parse_qs(u.query)

        if path in ("/", "/index.html"):
            return self._serve_file(ROOT / "webui.html", "text/html; charset=utf-8")

        if path == "/api/state":
            return self._json(self._state())

        if path == "/api/file":
            # 下载/预览 SRT
            p = qs.get("path", [""])[0]
            fp = Path(p)
            if fp.exists() and fp.suffix.lower() in (".srt", ".txt"):
                return self._serve_file(fp, "text/plain; charset=utf-8")
            return self._json({"error": "not found"}, 404)

        if path == "/api/browse":
            # 简单目录浏览，用于选择视频
            d = qs.get("dir", [""])[0] or str(Path.home())
            try:
                dp = Path(d)
                if not dp.is_dir():
                    return self._json({"error": "not a directory"}, 400)
                dirs, files = [], []
                for it in sorted(dp.iterdir(), key=lambda x: x.name.lower()):
                    try:
                        if it.is_dir():
                            if not it.name.startswith("."):
                                dirs.append({"name": it.name, "path": str(it)})
                        elif it.suffix.lower() in (
                                ".mp4", ".mkv", ".avi", ".mov", ".wmv",
                                ".flv", ".ts", ".m2ts", ".webm", ".rmvb", ".mpg"):
                            files.append({
                                "name": it.name, "path": str(it),
                                "size": _fmt_size(it.stat().st_size),
                            })
                    except OSError:
                        continue
                return self._json({
                    "dir": str(dp),
                    "parent": str(dp.parent) if dp.parent != dp else None,
                    "dirs": dirs, "files": files,
                })
            except Exception as e:
                return self._json({"error": str(e)}, 400)

        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        path = u.path
        try:
            if path == "/api/add":
                data = self._read_json()
                files = data.get("files") or []
                if isinstance(files, str):
                    files = [files]
                opts = {k: data.get(k) for k in ("lang", "translate", "bilingual", "overwrite")}
                added = 0
                for f in files:
                    fp = Path(f.strip().strip('"'))
                    if fp.exists():
                        STORE.create(str(fp), opts)
                        added += 1
                return self._json({"added": added})

            if path == "/api/pick":
                # 调系统原生文件选择框（tkinter），返回用户选的绝对路径。
                # 浏览器拿不到拖放的完整路径，这是最可靠的选文件方式。
                return self._json(_native_pick())

            if path == "/api/start":
                return self._json({"ok": True, "running": STORE.running})

            if path == "/api/clear":
                STORE.clear_finished()
                return self._json({"ok": True})

            if path == "/api/openfolder":
                data = self._read_json()
                p = Path(data.get("path", ""))
                if p.exists():
                    d = p if p.is_dir() else p.parent
                    if sys.platform == "win32":
                        os.startfile(str(d))
                    return self._json({"ok": True})
                return self._json({"error": "not found"}, 404)

            if path == "/api/transservice":
                # 检查/启动翻译服务
                cfg = S.load_config()
                t = S.Translator(cfg, on_status=lambda s: None)
                if t.healthy():
                    return self._json({"ok": True, "status": "online"})
                ok = t.ensure_running(wait=60)
                return self._json({"ok": ok, "status": "online" if ok else "offline"})

        except Exception as e:
            return self._json({"error": str(e)}, 500)

        return self._json({"error": "not found"}, 404)

    # ---- 状态汇总
    def _state(self):
        cfg = S.load_config()
        ccfg = cfg.get("cohere_dir", "")
        jobs = []
        for j in STORE.all():
            jobs.append({
                "id": j.id,
                "name": j.video.name,
                "path": str(j.video),
                "status": j.status,
                "stage": j.stage,
                "percent": round(j.percent, 1),
                "message": j.message[-400:] if j.message else "",
                "detail": j.detail[-800:] if j.detail else "",
                "outputs": j.outputs,
                "elapsed": (round((j.finished or time.time()) - j.started, 1)
                            if j.started else 0),
            })
        return {
            "jobs": jobs,
            "running": STORE.running,
            "backend": "Cohere 2.0" if cfg.get("asr_backend") == "cohere" else "kotoba-whisper",
            "cohere_ready": bool(ccfg and Path(ccfg, "model.safetensors").exists()),
            "default_dir": str(Path.home()),
        }

    # ---- 静态文件
    def _serve_file(self, fp, ctype):
        try:
            data = Path(fp).read_bytes()
        except OSError:
            return self._json({"error": "not found"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


PICK_LOCK = threading.Lock()


def _native_pick():
    """弹系统原生打开文件对话框，返回选中路径列表。

    tkinter 的 filedialog 会阻塞，且要在拥有 Tk 的线程里跑。
    HTTP 请求跑在子线程，所以这里现建一个隐藏的 Tk 根窗口。
    """
    if not PICK_LOCK.acquire(blocking=False):
        return {"files": [], "error": "已有选择窗口打开"}

    root = None
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()

        paths = filedialog.askopenfilenames(
            parent=root,
            title="选择视频文件（可多选）",
            filetypes=[
                ("视频文件", "*.mp4 *.mkv *.avi *.mov *.wmv *.flv *.ts *.m2ts *.webm *.rmvb *.mpg *.mpeg"),
                ("所有文件", "*.*"),
            ],
        )
        out = [str(Path(p)) for p in (paths or [])]
        return {"files": out}
    except Exception as e:
        return {"files": [], "error": "%s: %s" % (type(e).__name__, e)}
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass
        PICK_LOCK.release()


def find_port(start=8899, tries=30):
    for p in range(start, start + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError("找不到可用端口")


def main():
    ap = argparse.ArgumentParser(description="Subtitle Studio Web UI")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = ap.parse_args()

    cfg = S.load_config()
    threading.Thread(target=worker_loop, args=(cfg,), daemon=True).start()

    port = args.port or find_port()
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = "http://127.0.0.1:%d/" % port
    print("=" * 54)
    print("  字幕工作室 已启动")
    print("  打开浏览器访问:  %s" % url)
    print("  按 Ctrl+C 停止")
    print("=" * 54)

    if args.open:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
