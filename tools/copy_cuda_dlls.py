#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
把 ctranslate2 需要的 CUDA 运行库复制到位。

背景：ctranslate2 的 wheel 只自带 cudnn64_9 和 libiomp5md，不含 cublas。
不补的话 GPU 推理会报：
    RuntimeError: Library cublas64_12.dll is not found or cannot be loaded

从已安装的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 包里把 dll 拷到
ctranslate2 目录，使它自包含。
"""

import shutil
import site
import sys
from pathlib import Path


def find_site_packages():
    for p in site.getsitepackages():
        cand = Path(p)
        if (cand / "ctranslate2").is_dir():
            return cand
    # venv 下的兜底
    cand = Path(sys.prefix) / "Lib" / "site-packages"
    if (cand / "ctranslate2").is_dir():
        return cand
    return None


def main():
    sp = find_site_packages()
    if sp is None:
        print("[warn] 找不到 ctranslate2 安装目录，跳过")
        return 1

    ct2 = sp / "ctranslate2"
    nvidia = sp / "nvidia"
    if not nvidia.is_dir():
        print("[warn] 未安装 nvidia-* 包，跳过 CUDA 库复制")
        return 1

    targets = [
        ("cublas/bin", ["cublas64_12.dll", "cublasLt64_12.dll"]),
        ("cudnn/bin", ["cudnn64_9.dll"]),
    ]

    copied = []
    for sub, names in targets:
        src_dir = nvidia.joinpath(*sub.split("/"))
        if not src_dir.is_dir():
            continue
        for name in names:
            src = src_dir / name
            if not src.exists():
                continue
            dst = ct2 / name
            # 已存在且是 ctranslate2 自带的（同尺寸）就不覆盖
            if dst.exists() and dst.stat().st_size == src.stat().st_size:
                continue
            try:
                shutil.copy2(src, dst)
                copied.append(name)
            except OSError as e:
                print("[warn] 复制 %s 失败: %s" % (name, e))

    if copied:
        print("[4/6] CUDA runtime copied: %s" % ", ".join(copied))
    else:
        print("[4/6] CUDA runtime already in place")
    return 0


if __name__ == "__main__":
    sys.exit(main())
