# Badminton Match Auto-Cutter (羽毛球比赛视频自动剪辑系统)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-3480F4.svg)](https://github.com/ultralytics/ultralytics)
[![PySide6](https://img.shields.io/badge/GUI-PySide6-41CD52.svg)](https://www.qt.io/)

基于计算机视觉的自动化羽毛球比赛视频剪辑系统，用于处理固定支架录制的比赛视频。系统先用 TrackNetV3 追踪羽毛球轨迹、YOLOv8n 检测运动员位置，再通过视觉状态机自动识别回合（Rally），最终按用户勾选生成回合短视频、高光集锦或 KDEnLive 项目。

> 说明：早期版本中的 TrackNet V1 与击球声音（音频）判定子系统已被移除，当前仅保留基于 TrackNetV3 的视觉识别方案。

## ✨ 功能特性

*   **视觉回合识别**: 基于 TrackNetV3 羽毛球轨迹与 YOLOv8n 运动员位置的视觉状态机，精准定位比赛回合
*   **智能评分系统**: 基于回合时长、视觉质量、轨迹连贯度等多维度特征自动评分
*   **两步式 GUI 工作流**: 图形界面「分析 → 勾选 → 生成」，支持片段清单的增删、排序与试看
*   **多种产物**: 回合短视频、高光集锦视频（`highlights.mp4`）、KDEnLive 可编辑项目
*   **可调参数面板**: 「回合分析参数」「高级配置」两个可折叠分组，一键恢复默认，自动记忆上次设置
*   **双模运行**: 支持 GPU 加速 (CUDA) 高性能模式，也提供 CPU 兼容模式
*   **独立打包**: 通过 PyInstaller 打包为免安装的单目录程序（GPU 版、模型权重内嵌）
*   **调试友好**: 提供可视化预览视频、逐帧数据分析、关键帧截图等调试工具

## 🏗️ 系统架构

```
原始视频 ──> AI 分析引擎 ──> 回合决策 ──> 回合短视频 ──> 高光视频 / KDEnLive 项目
            YOLOv8n + TrackNetV3  视觉状态机
                   ▲
            PySide6 GUI 调度（分析 → 勾选 → 生成）
```

### 核心模块

| 模块 | 技术 | 功能 |
|------|------|------|
| **运动员检测** | YOLOv8-Nano | 实时检测场地上运动员位置和数量 |
| **羽毛球追踪** | TrackNet V3 | 追踪羽毛球飞行轨迹，输出球坐标和置信度 |
| **回合决策** | 视觉状态机 | 综合羽毛球轨迹与运动员位置特征，识别精彩回合 |
| **视频剪辑** | ffmpeg + MoviePy | 切割回合短视频、合成高光集锦 |
| **图形界面** | PySide6 | 参数配置、片段清单管理、进度与日志展示 |

## 🚀 快速开始

### 1. 环境准备

确保已安装 **Python 3.10+** 和 **ffmpeg**（推荐，若缺失将回退到 MoviePy）。

```bash
git clone https://github.com/ladder2sky/badminton_cutter.git
cd badminton_cutter
pip install -r requirements.txt
```

> GPU 用户请安装带 CUDA 的 PyTorch，例如 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`，再安装其余依赖。

### 2. 模型权重

模型权重已通过 Git LFS 包含在仓库中，克隆后会自动拉取，无需手动下载。

| 模型 | 文件路径 | 用途 |
|------|---------|------|
| YOLOv8-Nano | `yolov8n.pt` | 运动员检测 |
| TrackNet V3 | `weights/TrackNet_best.pt` | 羽毛球轨迹追踪 |
| InpaintNet | `weights/InpaintNet_best.pt` | TrackNetV3 内部修复网络 |

### 3. 图形界面运行（推荐）

```bash
python -m src.gui.app
```

打包后的程序直接双击 `dist\BadmintonCutter\BadmintonCutter.exe`。

### 4. 命令行运行（CLI）

```bash
# 仅分析视频，打印识别到的回合
python src/core/main.py <视频路径>

# GPU 加速并生成高光集锦视频
python src/core/main.py <视频路径> --gpu --generate-video

# CPU 模式快速测试（仅处理前 1000 帧）
python src/core/main.py <视频路径> --max-frames 1000
```

## 🖥️ GUI 使用说明

界面分为上下两部分：上半区为「输入与参数」，下半区为「片段清单与导出」。

### 工作流

```
第一步：填写参数 ──> 点击「生成回合视频」
                     └─ 分析视频，并把每个回合剪成独立短视频，自动填充到下方片段清单
第二步：在片段清单中勾选 / 排序 / 试看 ──> 勾选要生成的产物 ──> 点击「开始生成」
                     └─ 生成高光视频 和/或 KDEnLive 项目
```

### 第一步：输入与参数

| 输入项 | 说明 |
|--------|------|
| 视频文件 | 选择原始比赛视频；可点「浏览…」 |
| 输出目录 | 输出根目录，默认 `<输出根>/<视频名>`，可浏览修改 |
| 起始时间 / 结束时间 | 处理区间，支持秒或时间码，见下方格式说明 |
| 机位 | 摄像机机位（`center` / `left` / `right`） |
| 最大帧数 | 仅处理前 N 帧，留空表示全部（快速验证用） |
| 选项 | 启用 GPU、调试模式 |

**时间格式说明**（起始 / 结束时间均支持）：

| 格式 | 示例 | 含义 |
|------|------|------|
| 纯数字 | `42` | 42 秒 |
| `分:秒` | `15:19` | 15 分 19 秒 |
| `时:分:秒` | `1:02:13` | 1 小时 2 分 13 秒 |
| 小数帧 | `2:13;20` | 2 分 13 秒 20 帧 |

结束时间留空表示处理到视频结尾。

### 第二步：片段清单与导出

*   **清单来源**: 第一步完成后自动填充；也可用「批量添加」（选文件夹）/「添加单个」（选文件）手动追加，或直接从资源管理器**拖拽**视频文件进入清单
*   **排序**: 默认按文件名升序（等同回合顺序），可用「上移 / 下移」调整，或「按文件名排序」还原
*   **勾选**: 每行前的复选框决定是否纳入生成，支持「全选 / 全不选」
*   **清空**: 仅清空清单，不删除磁盘文件
*   **试看**: 选中行后点「▶ 试看」，调用系统默认播放器播放
*   **生成产物**: 勾选「生成高光视频」与/或「生成 kdenlive 项目」，点击「开始生成」
    *   **高光视频**: 把勾选片段按当前顺序拼接为 `highlights.mp4`（使用原始音频，不加 BGM）
    *   **kdenlive 项目**: 生成 CSV 与 `.kdenlive` 项目文件；需在 BGM 下拉框选择背景音乐

> 片段清单与参数会自动保存（开发环境存于仓库根的 `gui_params.json`，打包后存于 `%LOCALAPPDATA%\BadmintonCutter\`）。关闭程序后重新打开，第二步仍可继续，**不依赖第一步**。

### 可调参数

面板中的参数默认值来自 [config/settings.py](config/settings.py)，可在界面上直接调整并一键「恢复默认参数」。**回合切分效果与视频画质、拍摄场景强相关，建议针对不同素材微调「回合分析参数」。**

| 分组 | 参数 | 说明 |
|------|------|------|
| **回合分析参数** | 静止球员数量阈值 | 达到该数量的静止球员即视为已就位 |
| | 视觉质量阈值 | 回合内平均球置信度低于此值则丢弃 |
| | 视觉存在率阈值 | 回合内有效球帧占比低于此值则丢弃 |
| | 最小回合时长(秒) | 短于此时长的回合作废 |
| | 球员静止判定(秒) | 球员静止超过该时长视为就位 |
| | 死球观察期(秒) | 向后观察判断球是否丢失 |
| | 起球速度阈值 | 球速超过该值判定为起球，触发回合开始 |
| **高级配置** | 球检测置信度 | 单帧球检测门限，改动需谨慎 |
| | 球员检测置信度 | YOLO 球员检测门限 |
| | 模型输入宽度 / 高度 | TrackNetV3 输入尺寸，需与权重匹配 |
| | 输入帧数 / 输入通道数 / 输出维度 | TrackNetV3 网络维度参数 |

## ⚙️ 命令行参数（CLI）

### 基本参数

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `video_path` | 位置参数 | 输入视频文件路径 | (必填) |
| `--output` | 可选 | 输出目录 | `output` |
| `--gpu` | 标志 | 启用 GPU (CUDA) 加速 | 关闭 |
| `--generate-video` | 标志 | 分析完成后自动生成高光视频 | 关闭 |

### 模型与时间控制

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--start-time` | time | 开始处理时间（格式见上） | `0` |
| `--end-time` | time | 结束处理时间（不填则处理到视频末尾） | 视频末尾 |
| `--camera-pos` | str | 机位，可选 `left` / `center` / `right` | `center` |

### 调试参数

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--debug` | 标志 | 生成 `debug_frames.csv` 和 `debug_preview.mp4` | 关闭 |
| `--save-screenshots` | 标志 | 保存检测截图到 `debug_screenshots/` | 关闭 |
| `--max-frames` | int | 仅处理前 N 帧（快速测试/调试） | 全部帧 |
| `--skip-frames` | int | 跳过开头前 N 帧 | `0` |

### 视频输出选项

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--separate-clips` | 标志 | 为每个回合生成独立视频文件 | 关闭 |
| `--merge-clips` | 标志 | 将所有回合合并为一个高光视频 | 关闭 |

### 运行示例

```bash
# 标准流程：先分析检查
python src/core/main.py video.mp4

# GPU 加速 + 生成集锦
python src/core/main.py video.mp4 --gpu --generate-video

# 快速测试：仅处理前 1000 帧 + 保存调试截图
python src/core/main.py video.mp4 --max-frames 1000 --save-screenshots

# 指定时间范围：只处理第 60 秒到第 300 秒
python src/core/main.py video.mp4 --start-time 60 --end-time 300 --generate-video
```

## 📁 输出文件

以界面/参数指定的输出目录为根，结构如下：

```
<输出目录>/
├── rallies/              # 各回合短视频：rally_01.mp4, rally_02.mp4 …
├── csv/                  # <项目名>.csv（KDEnLive 剪辑清单）
├── scripts/              # <项目名>.kdenlive（KDEnLive 项目文件）
├── highlights.mp4        # 勾选回合合成的高光视频
├── debug_frames.csv      # （--debug）逐帧分析数据：球坐标、置信度等
├── debug_preview.mp4     # （--debug）带可视化标记的预览视频
└── debug_screenshots/    # （--save-screenshots）高置信度检测帧截图
```

分析完成后，控制台/日志会输出识别到的回合与评分：

```
[Result] Self-inspection (TrackNet V3):
Rally #1 | 123.45s - 130.78s | Score: 0.85
Rally #2 | 145.02s - 152.31s | Score: 0.79
[Engine] Analysis finished: 2 rally(ies) detected.
```

## 🗂️ 目录结构

```
badminton_cutter/
├── config/
│   ├── settings.py            # 统一配置中心（所有可调参数）
│   ├── paths.py               # 资源/可写目录解析（开发 vs 打包）
│   └── kdenlive_config.yaml   # KDEnLive 效果参数
├── src/
│   ├── ai_engine/             # 分析引擎
│   │   ├── player_detector.py     # YOLOv8n 运动员检测
│   │   └── tracknetv3.py          # TrackNetV3 羽毛球追踪
│   ├── input/                 # 视频输入与预处理
│   │   └── video_processor.py
│   ├── decision/              # 回合决策
│   │   └── rally_analyzer.py      # 回合分析与评分（视觉状态机）
│   ├── output/                # 视频输出
│   │   └── video_cutter.py        # 剪辑与合成（ffmpeg / MoviePy）
│   ├── kdenlive_generator/    # KDEnLive 生成工具
│   │   ├── generate_csv.py        # 生成 CSV 清单
│   │   └── kdenlive_generator.py  # 生成 .kdenlive 项目
│   ├── gui/                   # PySide6 图形界面
│   │   ├── app.py                 # GUI 入口
│   │   ├── main_window.py         # 主窗口
│   │   ├── worker.py              # 后台任务线程
│   │   └── widgets/               # 参数面板 / 片段清单 / 日志面板
│   ├── utils/                 # 工具函数
│   │   ├── process_utils.py       # 子进程调用（抑制 Windows 控制台窗口）
│   │   └── static_filter.py       # 静态物体过滤
│   └── core/
│       ├── main.py                # 引擎与 CLI 入口
│       └── engine_adapter.py      # GUI 与引擎的流水线适配层
├── tools/                     # 辅助分析工具
├── packaging/                 # 打包脚本（spec + build.ps1）
├── weights/                   # 模型权重（Git LFS）
├── output/                    # 默认输出目录（含 bgm/）
├── docs/                      # 设计文档
├── requirements.txt
└── README.md
```

## 📦 打包为独立程序

使用 PyInstaller 打包为免安装的单目录程序（`onedir`，GPU 版，模型权重内嵌）：

```powershell
# 在仓库根目录执行
powershell -ExecutionPolicy Bypass -File packaging/build.ps1
powershell -ExecutionPolicy Bypass -File packaging/build.ps1 -Clean   # 先清理 build/dist
```

产物：`dist\BadmintonCutter\BadmintonCutter.exe`。该目录整体拷贝即可运行。

## 🔧 辅助工具

### 1. ball_conf 分布分析工具 (`tools/analyze_ball_conf.py`)

对 `debug_frames.csv` 中的羽毛球检测置信度（`ball_conf`）列进行统计分析，帮助评估 TrackNet 模型在特定视频上的检测质量。

```bash
# 分析指定 CSV
python tools/analyze_ball_conf.py --csv output/my_video/debug_frames.csv
```

生成 `ball_conf` 直方图、核密度曲线、箱线图与累积分布图，并输出均值、标准差、分位数、各阈值概率等统计量。

### 2. KDEnLive 项目生成工具 (`src/kdenlive_generator/`)

将剪辑好的视频片段导出为 [KDEnLive](https://kdenlive.org/) 可编辑的项目文件。

GUI 的第二步已集成该能力；如需脱离 GUI 单独使用，可直接调用：

```bash
# 步骤 1：生成 CSV 清单
python src/kdenlive_generator/generate_csv.py --video <视频目录名> --bgm <BGM文件名> --output <CSV文件名>

# 步骤 2：由 CSV 生成 .kdenlive 项目
python src/kdenlive_generator/kdenlive_generator.py --csv <CSV路径> --output <kdenlive路径>
```

> KDEnLive 的效果参数（KenBurns 缩放比例、裁剪边距、转场时长、分辨率与帧率等）可在 `config/kdenlive_config.yaml` 中配置。

## 💻 硬件要求

| 组件 | CPU模式(最低) | GPU模式(推荐) |
|------|--------------|---------------|
| **CPU** | Intel i5 / Ryzen 5 | Intel i7 / Ryzen 7 |
| **GPU** | 无需独立显卡 | NVIDIA RTX 3060+ |
| **RAM** | 8 GB | 16 GB |
| **存储** | 500 MB (模型) | 500 MB (模型) |
