# Mvoice — 本地实时 AI + DSP 变声器与游戏音效板

面向 Windows 桌面与游戏开黑场景设计的本地实时变声器，采用 **RVC v2 AI 音色转换 + 零显存纯 DSP 处理链** 的混合架构，兼顾自然声线与游戏帧率稳定性。

## 核心特性

- **双模式混合引擎**
  - **AI 音色模式（RVC v2）**：支持导入社区 `.pth` + `.index` 模型，基于 PyTorch CUDA FP16 + ContentVec + FCPE 低延迟音高提取 + SOLA 无缝滑窗拼接。
  - **纯 DSP 零显存模式**：基于 Spotify Pedalboard 变调/共振峰/混响，端到端延迟 ~30ms、0 显存占用，打大型 3A 时可一键热键切换并自动释放 GPU 显存。
- **游戏友好型减负优化**
  - **Silero VAD 静音门控**：未说话时直接跳过 AI 推理，平时 0 算力占用。
  - **实时频谱降噪 + 高通滤波**：过滤机械键盘敲击声与风扇底噪。
  - **Win32 原生 `RegisterHotKey` 全局快捷键**：不注入低层键盘钩子，兼容主流游戏反作弊。
- **虚拟麦克风 + 耳机监听**
  - 自动检测已签名的 **VB-Cable** 虚拟声卡（100% 过反作弊），支持双路独立输出（虚拟麦 + 耳机实时监听）与 60FPS 电平/延迟/显存监控。
- **Soundboard 游戏音效板**
  - 支持 WAV/MP3/FLAC/M4A 预加载到内存，点击或按热键直接混入虚拟麦克风。
- **离线音频转换**
  - 复用同一套 AI/DSP 管线，支持将本地录音/音频文件高质量转换导出。

## 快速开始

### 1. 环境准备（Windows + Python 3.11 + NVIDIA GPU）

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch torchaudio --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

### 2. 下载 AI 基础权重（仅使用 AI 模式时需要，支持国内镜像）

```powershell
.venv\Scripts\python.exe scripts\download_assets.py
```

（也可启动软件后在 **「路由与设置 -> AI 基础模型权重」** 中一键点击下载。）

### 3. 安装虚拟麦克风（可选但推荐，用于喂给游戏/Discord/QQ/微信）

1. 前往 [VB-Cable 官网](https://vb-audio.com/Cable/) 下载免费驱动并解压，右键以管理员身份运行 `VBCABLE_Setup_x64.exe`。
2. 在 Mvoice 的 **「路由与设置」** 中将「虚拟麦输出」选为 `CABLE Input`。
3. 在游戏或语聊软件中将麦克风输入设备选为 `CABLE Output`。

### 4. 启动 Mvoice

```powershell
.venv\Scripts\python.exe main.py
```

生成桌面一键无黑框快捷方式：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\create_shortcut.ps1
```

## 默认全局快捷键

| 快捷键 | 功能 |
| :--- | :--- |
| `Ctrl+Alt+V` | 开关变声 / 原声直通 |
| `Ctrl+Alt+D` | 一键切纯 DSP 零显存模式（自动释放显存） |
| `Ctrl+Alt+M` | 开关耳机实时监听 |
| `Ctrl+Alt+S` | 立即停止所有音效板声音 |
| `Ctrl+Alt+1~4` | 快速切换内置音色预设 |

## 二期路线图

- 通过 `BaseVoiceEngine` 插件化接口接入 **ONNX Runtime + DirectML**，支持在大型 3A 游戏吃满独显时将轻量模型分流到 Intel 核显运行。
- 扩展零样本参考音频引擎（如 Seed-VC）用于离线高质量配音。
