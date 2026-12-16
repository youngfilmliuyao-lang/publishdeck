# PublishDeck

**PublishDeck** 是一个面向 YouTube 多语言频道的本地/局域网自动化配音、人声分离、字幕重对齐、封面本地化与审片发布工作台（v0.3.0-beta.1）。

## 核心功能

- **AI 翻译与文案本地化**：支持 Google Gemini API、本地 Ollama 或自定义 OpenAI 兼容接口，批量翻译 `.srt` 字幕及 YouTube 标题 / 简介 / 标签。
- **BS-RoFormer 人声与背景分离**：集成 `python-audio-separator`（`model_bs_roformer_ep_317_sdr_12.9755.ckpt`），一键从母版视频拆出干净人声干声（`stem_vo.wav`）与背景音乐/音效轨（`stem_me.wav`）。
- **VoiceRTX 双引擎配音 + 音色管理**：整合 **Qwen3-TTS**（10 种原生语言）与 **OmniVoice**（多语种 + 原生调速），支持在 Web UI 直接上传/截取 1–60 秒干声添加克隆音色并试听管理。
- **MMS_FA 强制对齐字幕**：基于新配音音频重新生成精确时间轴的 `final_<lang>.srt` 与 `.vtt`，零 ASR 错别字。
- **FFmpeg 自动混音 & 无损封装**：Sidechain ducking 自动闪避背景音，`-14 LUFS` 响度标准化，`-c:v copy` 无损封装。
- **Gemini AI 封面换字（方案 B）+ 模板排版（方案 A）**：支持 `gemini-3.1-flash-image-preview` 直接替换原封面文字，或使用无字底图模板渲染。
- **达芬奇 Resolve 一键导出/回导 & 局域网审片看板**：支持局域网多设备访问、HTTP Range 拖拽播放、增量防重跑保护。

## 快速开始

### 方式一：下载 Windows 测试版安装包
1. 前往 [GitHub Releases](https://github.com/youngfilmliuyao-lang/publishdeck/releases) 下载 `PublishDeck-Setup-0.3.0-beta.1.exe`。
2. 安装向导中可**自定义 AI 模型与音色存储位置**（默认 `D:\PublishDeckModels`）。
3. 安装完成后运行桌面快捷方式 **PublishDeck** 启动工作台（`http://127.0.0.1:8788`）。

### 方式二：源码运行
```bash
uv sync
uv run publishdeck web-ui --host 0.0.0.0 --port 8788
```

一键下载/配置本地 AI 模型（Qwen3-TTS、OmniVoice、BS-RoFormer、MMS_FA）：
```bash
uv run publishdeck setup-models --models-root D:\PublishDeckModels
```
