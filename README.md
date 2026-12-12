# 音箱频响优化工具 · Speaker Frequency Optimizer

[下载 Windows x64 版](https://github.com/JasonXie-Code/speaker-freq-optimizer/releases/download/v1.0.0/SpeakerFreqOptimizer-1.0.0-windows-x64.exe) · [版本与校验文件](https://github.com/JasonXie-Code/speaker-freq-optimizer/releases/tag/v1.0.0) · [English](#english)

用听音位置录制的粉红噪声估计频响，生成 15 段和 31 段 EQ，播放自己的音乐对比效果。分析服务和试听在本机运行，无需注册、云端处理或专用硬件。

## Windows 快速开始

1. 下载 Release 中的 `SpeakerFreqOptimizer-1.0.0-windows-x64.exe`。单文件便携版已包含 Python、音频解码库和网页。可在 PowerShell 中运行 `Get-FileHash .\SpeakerFreqOptimizer-1.0.0-windows-x64.exe`，与同版 `SHA256SUMS.txt` 核对。
2. 双击运行，保持启动窗口开启。首次启动需要解包，默认浏览器随后会打开。若未自动打开，复制窗口中的本机地址到 Chrome 或 Edge。默认使用 `http://127.0.0.1:8088/`，端口被占用时自动选择可用端口。
3. 完成后关闭启动窗口或按 Ctrl+C。关闭浏览器标签页不会停止本地服务。

## 怎样测量

- 用待测音箱播放粉红噪声，尽量关闭系统音效、自动增益和降噪。在听音位置录制至少 1 秒，建议 10 秒以上，优先用 48 kHz 无损 WAV 或 FLAC。
- 每次选择 1–10 个文件，请求总大小不超过 200 MB，支持 44.1–384 kHz。声道会合并为单声道。静音、明显削波、声道严重相消和过短文件会跳过并列出原因。MP3 等有损录音可能有高频损失。检测到明显高频截断时，整批仅使用共同有效频带。
- 点击“开始分析”，查看原始偏差、两套预测曲线、相对 1 kHz 的 −6 dB 范围和五频段诊断。结果同时受音箱、房间和麦克风影响。诊断是提示，校正效果需要复测。
- 选择平滑或精确算法，设置目标范围后点击“重新优化 EQ”。范围外的中心频段设为 0 dB，相邻滤波器仍会有自然延伸。可拖动滑块或双击数值修改，重置恢复最近一次成功优化的建议。
- 选择试听音频，在原声、15 段、31 段间切换。试听只作用于本页播放的文件，不能直接监听麦克风或修改系统音效。导出的 CSV 包含频点和增益，不含试听音量、预衰减和限幅。请核对外部设备的频点、Q 值和增益余量。

## 处理方法

在各文件原始采样率上使用 Welch 功率谱估计，周期 Hann 窗、50% 重叠。48 kHz 长录音使用 65536 点窗口，随后按倍频程平滑并对齐到统一频率轴。使用粉红噪声的 1/f 功率参考，各录音以 1 kHz 对齐后平均偏差。

15 段（Q 2.15）和 31 段（Q 4.31）独立拟合串联峰值滤波器，增益限制 ±12 dB。平滑模式对 400 Hz 以上的邻段变化附加约束。算法、图表和试听使用同一播放采样率。三条音频路径交叉淡化，按加权频响估计相对响度，整条滤波器链的峰值用于动态预衰减。支持 AudioWorklet 时还会监测输出采样峰值并对瞬态限幅。响度匹配为估计值。

## 源码运行和测试

已验证 Python 3.10 x64。以下为 Windows PowerShell 命令。

```powershell
git clone https://github.com/JasonXie-Code/speaker-freq-optimizer.git
cd speaker-freq-optimizer
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

macOS 或 Linux 可用 `python3 -m venv .venv` 和 `.venv/bin/python`。可选参数 `--no-browser` 和 `--port 0` 分别用于关闭自动打开网页和自动分配端口。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
# 浏览器测试需要 Node.js、Chrome，也可以设置 $env:BROWSER_CHANNEL='msedge'
npm install --no-save --no-package-lock playwright-core@1.56.1
.\.venv\Scripts\python.exe tests/browser_check.py
.\.venv\Scripts\python.exe build_windows.py
.\.venv\Scripts\python.exe tests/browser_check.py dist/SpeakerFreqOptimizer-1.0.0-windows-x64.exe
```

## API

- `POST /api/analyze` 接收 multipart 表单。重复使用 `audio_files` 字段上传录音。结果包含 `files_processed`、`warnings`、`chart_data`、`speaker_issues`、`eq_suggestions` 和 `frequency_limits`。
- `POST /api/reoptimize` 接收 JSON，使用上次返回的 `chart_data.frequencies` 和 `chart_data.measured_spectrum_diff` 作为顶层同名字段。两种接口均返回数值数组 `eq_15_settings`、`eq_31_settings` 及 `algorithm_used`。
- 两个接口都接受 `sample_rate`（播放采样率，默认 48000）、`enable_smoothing`（默认 true）、`target_low_freq`（默认 20）和 `target_high_freq`（默认 20000）。输入错误返回 HTTP 400，上传过大返回 413，响应含 `success: false` 和 `error`。

## English

[Download the Windows x64 executable](https://github.com/JasonXie-Code/speaker-freq-optimizer/releases/download/v1.0.0/SpeakerFreqOptimizer-1.0.0-windows-x64.exe) or run `python app.py` after installing `requirements.txt` in a virtual environment. Leave the console open while using the local web interface. Close it to stop the server.

Record pink noise at your listening position. Use 1–10 recordings, preferably lossless WAV or FLAC at 48 kHz for 10 seconds or longer. The minimum is one second at 44.1 kHz. The combined request limit is 200 MB. Check the warnings for skipped recordings and restricted bandwidth.

The tool estimates the combined speaker, room and microphone response, independently fits 15- and 31-band EQs, and displays predicted curves and five-band diagnostics. Select smooth or precise fitting and a frequency range. Outside band centers stay at 0 dB. Compare your own music with and without EQ in the browser, adjust gains, and export CSV. Playback gain and peak protection are local to the preview and are not exported. Measure again to verify the result.

[MIT License](LICENSE) · [Report an issue](https://github.com/JasonXie-Code/speaker-freq-optimizer/issues)
