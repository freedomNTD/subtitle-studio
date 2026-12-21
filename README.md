
# Subtitle Studio

视频 → 字幕 → 翻译，全离线，一键出 SRT。

给日语/英语视频自动生成时间轴准确的字幕，并用本地大模型翻译成中文。
输出标准 SRT，播放器（mpv / LLPlayer / PotPlayer）会自动加载同名文件。

```
视频 → 提取音频 → silero VAD 找语音段 → whisper 转写 → 本地 LLM 翻译 → SRT
```

## 特点

- **全离线**：转写用 kotoba-whisper（日语微调），翻译用 Hy-MT3-1.8B，不联网、不花钱、不限量
- **时间轴准**：先用 VAD 切出真实语音段再识别，避开 whisper 对静音/音乐段产生幻觉的老毛病
- **现代 Web UI**：浏览器界面，实时进度条，调用系统原生文件对话框
- **可移植**：所有路径相对项目根，整个文件夹可搬到任意盘符 / U 盘

## 快速开始

```bat
install.cmd      :: 一次性：建 venv、装依赖、下模型（约 3.5 GB）
start.cmd        :: 启动，浏览器自动打开
```

`install.cmd` 需要 Python 3.11+，其余全自动。

## 输出

字幕写到**视频同目录**：

| 文件 | 内容 |
|---|---|
| `video.ja.srt` | 原文 |
| `video.zh.srt` | 中文译文 |
| `video.bi.srt` | 双语对照（勾选「同时输出双语」） |

## 命令行用法

```bash
runtime\Scripts\python subtitle_studio.py video.mp4              # 转写 + 翻译
runtime\Scripts\python subtitle_studio.py --bilingual video.mp4  # 额外输出双语
runtime\Scripts\python subtitle_studio.py --lang en video.mp4    # 指定语种
runtime\Scripts\python subtitle_studio.py --no-translate a.mp4   # 只转写
runtime\Scripts\python subtitle_studio.py --from-srt a.ja.srt    # 已有字幕，只翻译
runtime\Scripts\python subtitle_studio.py --check                # 环境自检
```

## 依赖

| 组件 | 用途 | 来源 |
|---|---|---|
| Python 3.11+ | 运行环境 | 系统安装 |
| PyTorch (CUDA 12.8) | 推理后端 | install.cmd 自动装 |
| faster-whisper | whisper 推理 | 同上 |
| kotoba-whisper v2.0 | 日语 ASR 模型（1.5 GB） | install.cmd 自动下 |
| Hy-MT3-1.8B Q8 | 翻译模型（1.9 GB） | install.cmd 自动下 |
| ffmpeg | 音频提取 | **需自备**，放 `bin\ffmpeg.exe` |
| llama-server | 跑翻译模型 | **需自备**，见下 |

### 关于 ffmpeg

从 [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) 或
[BtbN](https://github.com/BtbN/FFmpeg-Builds/releases) 下载，
把 `ffmpeg.exe` 放进 `bin\` 即可。

### 关于翻译服务（可选）

翻译走 llama.cpp 的 `llama-server`，OpenAI 兼容接口。仓库不包含它的二进制，
因为不同显卡要不同的 CUDA 构建：

1. 从 [llama.cpp releases](https://github.com/ggerganov/llama.cpp/releases) 下载 Windows CUDA 版
2. 解压，把 `llama-server.exe` **及其全部依赖 DLL** 放进 `bin\llama\`
3. 运行 `start-translate.cmd`，或让 Web UI 自动拉起

> 缺 DLL 时 llama-server 会**静默退出**，没有任何报错。如果启动后端口不通，
> 先检查 `bin\llama\` 里是否有 `ggml-rpc.dll`、`mtmd.dll` 这些文件。

不装翻译服务也能用——转写会正常输出原文 SRT。

## 核心设计：为什么必须先做 VAD

踩了很久才定位的一条经验。

**把整段长音频直接丢给 whisper，会得到大量幻觉。**

实测某片 10 分钟音频：

| 方式 | 结果 |
|---|---|
| 整段喂 | 53 条，大量是「ごめん」这类词，**每 30 秒重复一次** |
| 固定 30 秒切 | 38 条，长句被截断 |
| **VAD 语音检测切** | **12 条，全部真实对白，一字不差** |

原因是那片**前 7 分钟根本没有人声**，只有背景音乐。whisper 对纯音乐段
会产生幻觉，硬凑出内容。silero VAD 一检测就清楚了：600 秒音频里只有
56 秒是真语音，全在 418 秒之后。

所以流程是：

1. silero VAD 找出所有语音区间
2. 合并间隔小于 0.8 秒的相邻段
3. 单块超过 20 秒就切分（避免跨句截断）
4. 只对这些块做识别，时间戳平移回全局

详细的三次调优记录（长段不分句、小声漏识别、cublas 缺失）见
[调优记录.md](调优记录.md)。

## 参数调整

`config.json`：

```jsonc
{
  "asr_backend": "kotoba",    // kotoba（默认）| cohere
  "vad_threshold": 0.35,      // 越低越灵敏，小音量能抓到，但噪声也会进来
  "vad_min_speech_ms": 150,   // 短于此算噪声（150 可保住「えっ」这类语气词）
  "vad_min_silence_ms": 300,  // 静音超过此值才断开
  "vad_merge_gap": 0.8,       // 相邻语音段间隔小于此值合并
  "vad_max_span": 20.0,       // 单块时长上限
  "vad_pad": 0.25,            // 每块前后留白
  "beam_size": 5,
  "batch_size": 8,            // 翻译批大小
  "concurrency": 3            // 翻译并发
}
```

- **素材人声很小、漏句多** → 降 `vad_threshold` 到 0.25、`vad_min_speech_ms` 到 100
- **字幕太碎、一句话被切成好几条** → 升 `vad_min_silence_ms` 到 500

## 实测数据

RTX 3080 10GB，1 小时 55 分日语片：

| 指标 | 数值 |
|---|---|
| 转写耗时 | 91 秒（约 76x 实时） |
| 翻译耗时 | 约 10 秒（316 条） |
| 字幕条数 | 316 |
| 平均时长 | 2.6 秒 |
| 最长单条 | 7.0 秒 |

## 已知限制

- **`word_timestamps=True` 会段错误**：kotoba 模型 + faster-whisper 的组合上
  开字级时间戳会崩（Segmentation fault），不要开。要字级时间戳得换引擎。
- **Cohere Transcribe 2.0 在 Windows 上跑不了**：它的优化 kernel 只有 Linux
  构建，Windows 上禁用 kernel 走 PyTorch 回退后 encoder 输出退化，生成结果
  变成重复乱码。等上游支持。
- **中文断句偏碎**：whisper 系对中文的句子边界不如日语准。
- **纯音乐素材**：VAD 会正确判定「无人声」并跳过，这是期望行为，不是故障。

## 目录结构

```
subtitle-studio/
├── install.cmd            一键安装
├── start.cmd              启动 Web UI
├── start-translate.cmd    单独启动翻译服务
├── webui.py               Web 服务后端
├── webui.html             界面
├── subtitle_studio.py     核心流程
├── config.json            配置
├── tools/
│   ├── download_models.py 模型下载
│   └── copy_cuda_dlls.py  CUDA 运行库补齐
├── models/                模型（install 后生成）
│   ├── kotoba-ja/
│   └── translate/
├── bin/                   ffmpeg / llama-server（需自备）
├── runtime/               Python venv（install 后生成）
└── work/                  音频缓存（可随时删）
```

## 许可

代码以 [MITNC-1.0（MIT + NO CLAUDE 许可）](LICENSE) 发布：对所有人保持完整 MIT 权利（含商用），惟 Anthropic 及其关联方（含 Claude）被排除在外。模型各自遵循其原始协议：

- kotoba-whisper v2.0：Apache-2.0
- Hy-MT3-1.8B：Apache-2.0

## 致谢

- [kotoba-tech/kotoba-whisper](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0-faster) — 日语 ASR 微调
- [Tencent Hunyuan Hy-MT3](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) — 翻译模型
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
- [llama.cpp](https://github.com/ggerganov/llama.cpp)
- [silero-vad](https://github.com/snakers4/silero-vad)
