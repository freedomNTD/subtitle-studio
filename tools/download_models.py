#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
下载 Subtitle Studio 需要的模型。

  models/kotoba-ja/   kotoba-whisper v2.0 日语微调（faster-whisper CT2 格式）
  models/translate/   Hy-MT3-1.8B GGUF（翻译，可选）

支持：
  * 国内镜像 HF_ENDPOINT=https://hf-mirror.com（默认尝试直连，失败自动换镜像）
  * 断点续传（huggingface_hub 自带）
  * 代理：设置 HTTPS_PROXY 环境变量
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

# kotoba-whisper v2.0 日语微调，CT2 格式（faster-whisper 可直接加载）
KOTOBA_REPO = "kotoba-tech/kotoba-whisper-v2.0-faster"
KOTOBA_FILES = [
    "model.bin",
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
]

HYMT3_REPO = "tencent/Hy-MT3-1.8B-GGUF"
HYMT3_FILE = "Hy-MT3-1.8B-Q8_0.gguf"
HYMT3_MODELSCOPE = (
    "https://modelscope.cn/api/v1/models/Tencent-Hunyuan/Hy-MT3-1.8B-GGUF"
    "/repo?Revision=master&FilePath=" + HYMT3_FILE
)


def log(msg):
    print(msg, flush=True)


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return "%.1f %s" % (n, u)
        n /= 1024.0
    return "%.1f TB" % n


def try_hf(repo, filenames, dest, endpoint=None):
    """用 huggingface_hub 下载一组文件到 dest。返回 True/False。"""
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        log("[warn] huggingface_hub 未安装，跳过")
        return False

    dest.mkdir(parents=True, exist_ok=True)
    ok = 0
    for name in filenames:
        target = dest / name
        if target.exists() and target.stat().st_size > 1024:
            log("      %s 已存在 (%s)" % (name, human(target.stat().st_size)))
            ok += 1
            continue
        for attempt in range(3):
            try:
                log("      下载 %s ..." % name)
                p = hf_hub_download(repo_id=repo, filename=name,
                                    local_dir=str(dest))
                log("      %s -> %s" % (name, human(Path(p).stat().st_size)))
                ok += 1
                break
            except Exception as e:
                msg = str(e)[:160]
                log("      失败(%d/3): %s" % (attempt + 1, msg))
                if attempt == 2:
                    return False
                time.sleep(3)
    return ok == len(filenames)


def download_kotoba():
    dest = MODELS / "kotoba-ja"
    if (dest / "model.bin").exists() and (dest / "model.bin").stat().st_size > 1e9:
        log("[5/6] kotoba-ja 已存在，跳过")
        return True

    log("      kotoba-whisper v2.0 (日语微调, ~1.5 GB)")
    # 先直连
    if try_hf(KOTOBA_REPO, KOTOBA_FILES, dest):
        return True
    log("      直连失败，改用 hf-mirror.com ...")
    return try_hf(KOTOBA_REPO, KOTOBA_FILES, dest, endpoint="https://hf-mirror.com")


def download_hymt3():
    dest = MODELS / "translate"
    target = dest / HYMT3_FILE
    if target.exists() and target.stat().st_size > 1e9:
        log("[5/6] Hy-MT3 已存在，跳过")
        return True

    dest.mkdir(parents=True, exist_ok=True)
    log("      Hy-MT3-1.8B GGUF (翻译模型, ~1.9 GB)")

    # 优先 ModelScope（国内快）
    try:
        import urllib.request
        log("      从 ModelScope 下载 ...")
        tmp = target.with_suffix(".part")
        last = -1
        with urllib.request.urlopen(HYMT3_MODELSCOPE, timeout=60) as r:
            total = int(r.headers.get("Content-Length") or 0)
            got = 0
            with open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    pct = int(got * 100 / total) if total else 0
                    if pct != last and pct % 10 == 0:
                        last = pct
                        log("        %d%%  %s" % (pct, human(got)))
        tmp.replace(target)
        log("      完成: %s" % human(target.stat().st_size))
        return True
    except Exception as e:
        log("      ModelScope 失败: %s" % str(e)[:120])

    # 退回 HuggingFace
    log("      改从 HuggingFace 下载 ...")
    if try_hf(HYMT3_REPO, [HYMT3_FILE], dest):
        return True
    return try_hf(HYMT3_REPO, [HYMT3_FILE], dest, endpoint="https://hf-mirror.com")


def main():
    log("[5/6] 模型准备中 ...")
    MODELS.mkdir(parents=True, exist_ok=True)

    ok1 = download_kotoba()
    if not ok1:
        log("[ERROR] kotoba-ja 下载失败。这是转写必需的模型。")
        return 1

    ok2 = download_hymt3()
    if not ok2:
        log("[warn] Hy-MT3 下载失败 —— 转写仍可用，只是没有中文翻译。")
        log("       后续可单独重跑：python tools/download_models.py")

    log("[5/6] 模型就绪")
    return 0


if __name__ == "__main__":
    sys.exit(main())
