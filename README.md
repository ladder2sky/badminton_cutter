# Badminton Match Auto-Cutter (羽毛球比赛视频自动剪辑系统)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch 2.10](https://img.shields.io/badge/PyTorch-2.10-EE4C2C.svg)](https://pytorch.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-3480J4.svg)](https://github.com/ultralytics/ultralytics)

基于计算机视觉和音频分析的自动化视频剪辑系统，用于处理固定支架录制的羽毛球比赛视频。系统能够自动识别比赛中的精彩回合（Rally），并将其剪辑成连贯的高光时刻视频。

## ✨ 功能特性

*   **多模态回合识别**: 融合视觉（羽毛球/运动员追踪）和听觉（击球声/欢呼声）特征，精准定位比赛回合
*   **智能评分系统**: 基于回合时长、击球频率、音频能量等多维度特征自动评分
*   **自动化剪辑**: 生成 `clips.txt` 剪辑清单，并自动合成 `highlights.mp4` 高光集锦视频
*   **双模运行**: 支持 GPU 加速 (CUDA) 高性能模式，也提供 CPU 兼容模式
*   **鲁棒性设计**: 内置抗干扰机制，有效处理路人遮挡、背景干扰、球出界等复杂场景
*   **调试友好**: 提供可视化预览视频、逐帧数据分析、关键帧截图等调试工具
*   **自检报告**: 分析完成后自动生成自检报告，供用户手动确认后再进行视频合成

## 🏗️ 系统架构

```
视频输入 → AI分析引擎(YOLOv8n+TrackNetV2+Audio) → 剪辑决策 → 视频输出
```

### 核心模块

| 模块 | 技术 | 功能 |
|------|------|------|
| **运动员检测** | YOLOv8-Nano | 实时检测场地上运动员位置和数量 |
| **羽毛球追踪** | TrackNet V3 | 追踪羽毛球飞行轨迹，输出球坐标和置信度 |
| **音频分析** | Librosa + 自定义算法 | 检测击球声和欢呼声事件 |
| **回合决策** | 多特征融合算法 | 综合视觉和音频特征，识别精彩回合 |
| **视频剪辑** | MoviePy + OpenCV | 生成调试预览和高光集锦视频 |

## 🚀 快速开始

### 1. 环境准备

确保已安装 **Python 3.10+** 和 **ffmpeg**（推荐）。

```bash
git clone https://github.com/ladder2sky/badminton_cutter.git
cd badminton_cutter
pip install -r requirements.txt
```

### 2. 下载模型权重

```bash
python setup_models.py
```

| 模型 | 文件路径 | 用途 |
|------|---------|------|
| YOLOv8-Nano | `weights/yolov8n.pt` | 运动员检测 |
| TrackNet V1 | `weights/track.pt` | 羽毛球轨迹追踪 V1|
| TrackNet V3 | `weights/TrackNet_best.pt` | 羽毛球轨迹追踪 V3 |


### 3. 基本运行

```bash
# 第一步: 分析视频，生成自检报告
python src/core/main.py <视频路径>

# 第二步: 确认报告无误后，生成高光集锦视频
python src/core/main.py <视频路径> --gpu --generate-video

# CPU 模式快速测试（仅处理前1000帧）
python src/core/main.py <视频路径> --max-frames 1000 --save-screenshots
```

## ⚙️ 运行参数

### 基本参数

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `video_path` | 位置参数 | 输入视频文件路径 | (必填) |
| `--output` | 可选 | 输出目录名称（实际保存至 `output/{output_dir}/`） | `output` |
| `--gpu` | 标志 | 启用 GPU (CUDA) 加速 | 关闭 |
| `--generate-video` | 标志 | 分析完成后自动生成高光视频 | 关闭 |

### 模型与时间控制

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--model-version` | int | TrackNet 模型版本：`1`（音频辅助）或 `3`（纯视觉状态机） | `1` |
| `--start-time` | time | 开始处理时间（支持多种格式，见下方说明） | `0` |
| `--end-time` | time | 结束处理时间（不填则处理到视频末尾） | 视频末尾 |

**时间格式说明**：`--start-time` 和 `--end-time` 支持以下格式：

| 格式 | 示例 | 含义 | 等效秒数 |
|------|------|------|----------|
| `H:MM:SS` | `3:20:25` | 3小时20分25秒 | 12025 |
| `MM:SS` | `19:20` | 19分20秒 | 1160 |
| 纯数字 | `45` | 45秒 | 45 |
| 纯数字 | `90` | 90秒（即1分30秒） | 90 |

### 调试参数

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--debug` | 标志 | 启用调试模式：生成 `debug_frames.csv` 和 `debug_preview.mp4` | 关闭 |
| `--save-screenshots` | 标志 | 保存检测截图到 `debug_screenshots/` 目录 | 关闭 |
| `--max-frames` | int | 仅处理前 N 帧（用于快速测试/调试） | 全部帧 |
| `--skip-frames` | int | 跳过开头前 N 帧 | `0` |

### 视频输出选项

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--separate-clips` | 标志 | 为每个回合生成独立的视频文件（需配合 `--generate-video`） | 关闭 |
| `--merge-clips` | 标志 | 将所有回合合并为一个高光视频（需配合 `--generate-video`） | 关闭 |

> **注意**: `--separate-clips` 和 `--merge-clips` 二选一使用，或都不使用（此时仅分析不生成视频）。

## 📋 运行示例

```bash
# 标准流程: 先分析检查
python src/core/main.py video.mp4

# 确认无误后: GPU加速 + 生成集锦
python src/core/main.py video.mp4 --gpu --generate-video

# 快速测试: 仅处理前1000帧 + 保存调试截图
python src/core/main.py video.mp4 --max-frames 1000 --save-screenshots

# 分段处理: 从第60秒开始
python src/core/main.py video.mp4 --start-time 60 --generate-video

# 指定时间范围: 只处理第60秒到第300秒（1分钟到5分钟之间）的内容
python src/core/main.py video.mp4 --start-time 60 --end-time 300 --generate-video

# 使用 TrackNet V3 模型
python src/core/main.py video.mp4 --model-version 3 --gpu --generate-video

# 完整功能: GPU + 自定义输出 + 截图调试 + 生成视频
python src/core/main.py match.mp4 --gpu --generate-video --output my_result --save-screenshots
```

## 📁 输出文件

| 文件 | 说明 |
|------|------|
| `highlights.mp4` | 精彩集锦视频 (需 `--generate-video`) |
| `debug_preview.mp4` | 带可视化标记的预览视频（红点追踪球、检测框） |
| `clips.txt` | 剪辑时间段及评分列表 |
| `debug_frames.csv` | 逐帧分析数据（球坐标、置信度等） |
| `debug_screenshots/` | 高置信度检测帧截图 (需 `--save-screenshots`) |

### 自检报告说明

分析完成后，控制台将输出自检报告：

```
SELF-INSPECTION REPORT
--------------------------------------------------
Rally #1
  Start: 123.45s
  End:   130.78s
  Duration: 7.33s
  Score: 0.85
  Avg Players (First 1s): 4.20
  Ball Density: 0.65
--------------------------------------------------
```

| 指标 | 说明 | 正常范围 |
|------|------|----------|
| `Duration` | 回合持续时间 | 2s ~ 30s |
| `Score` | 精彩评分 | 越高越精彩 |
| `Avg Players` | 开头1秒平均在场人数 | 4~6人（双打） |
| `Ball Density` | 羽毛球检测密度 | >0.3 表示检测良好 |

## 📂 目录结构

```
badminton_cutter/
├── src/
│   ├── ai_engine/         # AI 分析引擎
│   │   ├── player_detector.py   # YOLOv8n 运动员检测
│   │   ├── tracknet.py          # TrackNetV2 羽毛球追踪
│   │   └── audio_analyzer.py    # 音频分析 (击球声/欢呼声)
│   ├── decision/          # 剪辑决策模块
│   │   └── rally_analyzer.py    # 回合分析与评分
│   ├── input/             # 视频输入与预处理
│   │   └── video_processor.py   # 视频帧读取与处理
│   ├── output/            # 视频输出与渲染
│   │   └── video_cutter.py      # 视频剪辑与合成
│   ├── utils/             # 工具函数
│   │   └── static_filter.py     # 静态物体过滤
│   ├── kdenlive_generator/  # KDEnLive CSV 生成工具
│   │   ├── generate_csv.py      # 生成 KDEnLive 使用的 CSV 文件
│   │   └── kdenlive_generator.py # KDEnLive 项目生成器
│   └── core/
│       └── main.py            # 主程序入口
├── docs/                  # 设计文档
│   ├── design_scheme.md   # 系统设计方案
│   └── troubleshooting_tracknet.md
├── input/                 # 输入视频目录
├── weights/               # 模型权重目录
├── requirements.txt       # Python 依赖
├── setup_models.py        # 模型下载脚本
└── README.md
```

## 🔧 辅助工具

主流程之外，项目还提供了一些辅助工具，用于数据分析和视频后期编辑。

### 1. ball_conf 分布分析工具 (`tools/analyze_ball_conf.py`)

**用途**：对主程序分析生成的 `debug_frames.csv` 中的羽毛球检测置信度（`ball_conf`）列进行统计分析，帮助评估 TrackNet 模型在特定视频上的检测质量。

**功能**：
- 生成 `ball_conf` 直方图、核密度估计曲线、箱线图、累积分布函数图
- 输出描述性统计（均值、标准差、中位数等）、分位数、各阈值概率
- 可视化图表自动保存，统计报告打印到控制台

**使用方法**：
```bash
# 分析默认路径 output/debug_frames.csv
python tools/analyze_ball_conf.py

# 指定 CSV 文件路径
python tools/analyze_ball_conf.py --csv output/my_video/debug_frames.csv
```

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--csv` | 可选 | debug_frames.csv 文件路径 | `output/debug_frames.csv` |

---

### 2. KDEnLive 项目生成工具 (`src/kdenlive_generator/`)

**用途**：将主程序剪辑好的视频片段导出为 [KDEnLive](https://kdenlive.org/) 可编辑的项目文件。KDEnLive 是一款免费开源的非线性视频编辑器，通过该项目生成工具，你可以将自动剪辑的结果导入 KDEnLive 进行精细的后期编辑（调整片段顺序、添加字幕/水印、精细调色等）。

**工作流程**：
```
output/{视频目录}/ 下的 .mp4 片段  →  generate_csv.py  →  CSV 清单文件  →  kdenlive_generator.py  →  .kdenlive 项目文件  →  KDEnLive 打开编辑
```

#### 步骤 1：生成 CSV 清单 (`generate_csv.py`)

扫描指定视频目录下的所有 `.mp4` 片段，结合指定的 BGM 音频文件，生成 KDEnLive 所需的 CSV 清单。

```bash
python src/kdenlive_generator/generate_csv.py --video <视频目录名> --bgm <BGM文件名> --output <输出的CSV文件名>
```

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--video` | 必填 | `output/` 下视频子目录的名称（例如：`asia_2026_final_shi_ayush`） | (必填) |
| `--bgm` | 必填 | `output/bgm/` 下的 MP3 文件名（例如：`Delirium.mp3`） | (必填) |
| `--output` | 必填 | 生成的 CSV 文件名（保存到 `kdenlive_scripts/` 目录） | (必填) |

**示例**：
```bash
python src/kdenlive_generator/generate_csv.py --video asia_2026_final_shi_ayush --bgm Delirium.mp3 --output asia_2026_final.csv
```

#### 步骤 2：生成 KDEnLive 项目文件 (`kdenlive_generator.py`)

读取 CSV 清单，自动计算视频/音频时长，基于 XML 模板生成包含 KenBurns 缩放平移效果、裁剪、Wipe 转场和音频淡出效果的完整 `.kdenlive` 项目文件。

```bash
python src/kdenlive_generator/kdenlive_generator.py --csv <CSV文件路径> --output <输出的.kdenlive文件路径>
```

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `--csv` | 可选 | 输入的 CSV 清单文件路径 | `kdenlive_scripts/test_input.csv` |
| `--output` | 可选 | 输出的 `.kdenlive` 项目文件路径 | `kdenlive_scripts/auto_project.kdenlive` |

**示例**：
```bash
# 使用默认路径
python src/kdenlive_generator/kdenlive_generator.py

# 指定输入输出
python src/kdenlive_generator/kdenlive_generator.py --csv kdenlive_scripts/asia_2026_final.csv --output kdenlive_scripts/asia_2026_final.kdenlive
```

> **注意**：KDEnLive 的效果参数（KenBurns 缩放比例、裁剪边距、转场时长等）可在 `config/kdenlive_config.yaml` 中配置。项目分辨率和帧率也在该文件中设置。

## 💻 硬件要求

| 组件 | CPU模式(最低) | GPU模式(推荐) |
|------|--------------|---------------|
| **CPU** | Intel i5 / Ryzen 5 | Intel i7 / Ryzen 7 |
| **GPU** | 无需独立显卡 | NVIDIA RTX 3060+ |
| **RAM** | 8 GB | 16 GB |
| **存储** | 500 MB (模型) | 500 MB (模型) |