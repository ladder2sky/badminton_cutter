# 羽毛球比赛视频自动剪辑系统设计说明书

> **版本**: v2.0  
> **最后更新**: 2026-05-06  
> **适用代码版本**: git commit `99d4618` 及之后

---

## 1. 项目概述

本系统用于自动剪辑羽毛球比赛录像，从长达数小时的比赛中提取出有价值的回合（Rally）片段。系统核心依赖 **TrackNet V3** 模型进行球/人检测，结合音频分析（击球声、欢呼声）和视觉状态机算法实现精准的回合边界判定。

### 1.1 核心能力
- **TrackNet V3 视觉追踪**: 使用专用的 TrackNet V3 模型实时检测羽毛球和球员位置
- **视觉状态机回合检测**: 基于球员静止 -> 发球 -> 回合活跃 -> 死球的三态状态机
- **球置信度质量评估**: 利用 TrackNet V3 输出的球检测置信度，过滤低质量回合
- **音频辅助边界优化**: 击球声延长回合结束时间（处理杀球导致球出画的情况）
- **分层输出**: 支持按质量评分输出 S/A/B/C 分级片段

---

## 2. 系统架构

### 2.1 目录结构

```
badminton_cutter/
├── src/
│   ├── core/
│   │   ├── main.py              # 主入口： orchestrator，协调所有模块
│   │   └── config.py            # 全局配置管理 (ConfigManager)
│   ├── ai_engine/
│   │   └── tracknetv3.py        # TrackNet V3 模型封装
│   ├── decision/
│   │   └── rally_analyzer.py    # 回合分析器（视觉状态机）
│   ├── input/
│   │   ├── audio_detect.py      # 音频检测（击球声、欢呼声）
│   │   └── video_meta.py        # 视频元数据读取（FPS、时长等）
│   └── utils/
│       └── cutter.py            # 视频剪辑工具（基于 ffmpeg）
├── input/                       # 输入视频目录
├── docs/
│   └── design_scheme.md         # 本文件
├── requirements.txt
├── setup_models.py              # 模型下载/安装脚本
└── tools/
    └── analyze_ball_conf.py     # 球置信度分析工具（调试用）
```

### 2.2 数据流

```
[输入视频] 
    │
    ▼
[ConfigManager] 读取配置 (JSON)
    │
    ▼
[VideoMetaReader] 获取 FPS、时长、分辨率
    │
    ▼
[AudioDetector] 提取击球声时间点 + 欢呼声区间
    │
    ▼
[TrackNetV3] 逐帧推理 ──→ {ball_pos, ball_conf, player_count, ball_speed, ...}
    │
    ▼
[RallyAnalyzer.analyze_v3()] 视觉状态机处理
    │
    ▼
[ClipSegment 列表] (start, end, score)
    │
    ▼
[ Cutter ] 按评分分级调用 ffmpeg 剪辑 → 输出 S/A/B/C 目录
```

---

## 3. 核心模块详解

### 3.1 配置管理 (`src/core/config.py`)

`ConfigManager` 类负责从 JSON 配置文件加载所有参数，支持默认值覆盖。

**关键配置项：**

| 配置键 | 说明 | 默认值 |
|--------|------|--------|
| `model.tracknet_path` | TrackNet V3 模型文件路径 | `src/ai_engine/tracknet.pt` |
| `model.ball_conf_threshold` | 球检测置信度阈值 | `0.25` |
| `model.device` | 推理设备 | `auto` (自动检测 CUDA) |
| `model.half` | 是否使用半精度推理 | `True` (CUDA) / `False` (CPU) |
| `cut.min_rally_duration` | 最小回合时长（秒） | `4.0` |
| `cut.quality_threshold` | 视觉质量平均阈值 | `0.75` |
| `cut.presence_threshold` | 视觉存在率阈值 | `0.35` |
| `output.directory` | 输出根目录 | `{input_dir}/cuts/{filename}/` |

**配置加载优先级**: 配置文件 > 代码默认值

---

### 3.2 TrackNet V3 引擎 (`src/ai_engine/tracknetv3.py`)

TrackNet V3 是系统的核心视觉引擎，基于 Ultralytics YOLO 框架实现。

#### 3.2.1 模型类

```python
class TrackNetV3:
    def __init__(self, model_path, device="auto", half=True, conf_threshold=0.25):
        # 基于 YOLO 的 TrackNet 专用模型
        # 输出: ball (position + confidence), player_count, ball_speed
```

#### 3.2.2 逐帧推理

`process_video()` 方法逐帧处理视频，返回每帧的事件字典：

```python
{
    "frame_id": int,        # 帧序号
    "time": float,          # 时间戳（秒）
    "ball_pos": (x, y),     # 球中心坐标，未检测到时为 None
    "ball_conf": float,     # 球检测置信度 (0.0 ~ 1.0)
    "player_count": int,    # 检测到的球员数量
    "ball_speed": float,    # 球速度（像素/帧）
}
```

#### 3.2.3 球速度计算

系统维护一个球位置历史队列，通过计算当前帧与历史帧的欧氏距离来得出球的速度。该速度值对状态机的发球检测至关重要。

#### 3.2.4 设备与精度

- **CUDA 自动检测**: 若 GPU 可用且显存 >= 2GB，自动使用 GPU
- **半精度推理**: GPU 模式下默认启用 FP16，加速推理
- **IO 优化**: 使用 `cv2.imdecode` + 字节缓存读取帧，避免 `vid.read()` 的解码开销

---

### 3.3 回合分析器 (`src/decision/rally_analyzer.py`)

这是系统的决策核心，实现了一个**专为 TrackNet V3 设计的三态视觉状态机**。

#### 3.3.1 状态定义

| 状态 | 名称 | 说明 |
|------|------|------|
| `IDLE` | 空闲/寻找发球 | 系统在此状态下寻找球员静止的发球准备阶段 |
| `LOCKED` | 已锁定 | 已满足"双人静止 2 秒"条件，等待球被击出 |
| `ACTIVE` | 回合进行中 | 球已被击出，正在记录回合 |

#### 3.3.2 状态转换逻辑

```
[IDLE] ── 球员数≥4 持续 2秒 ──→ [LOCKED]
                              │
                              ├─ 球速度 > 15 ──→ [ACTIVE]
                              │
                              └─ 静止帧清零 ──→ [IDLE]

[LOCKED] ── 球速度 > 15 且检测到球 ──→ [ACTIVE]
         ── 静止帧清零 ──→ [IDLE]

[ACTIVE] ── 球丢失或速度<2 且未来2秒球出现率<10% ──→ [IDLE]
```

#### 3.3.3 关键参数（基于 FPS 动态计算）

```python
still_threshold_frames = int(2.0 * fps)     # 2秒静止判定
grace_threshold_frames = int(0.33 * fps)    # ~0.33秒人员丢失容错
look_ahead_frames = int(2 * fps)            # 2秒死球观察期
```

#### 3.3.4 回合质量评估

当状态机从 `ACTIVE` 转换回 `IDLE` 时，对回合进行质量评估：

**条件 1 - 时长过滤**: 回合时长必须 > 4 秒

**条件 2 - 视觉质量均值**:
```python
positive_confs = [c for c in temp_ball_confs if c > 0]
visual_quality_avg = sum(positive_confs) / len(positive_confs)
# 阈值: ≥ 0.75
```

**条件 3 - 视觉存在率**:
```python
visual_presence_rate = len(positive_confs) / len(temp_ball_confs)
# 阈值: ≥ 0.35
```

只有同时满足三个条件的回合才会被保留。被拒绝的回合会打印调试信息：
```
Rally Rejected: Duration 5.2s, Quality 0.62, Presence 0.28
```

#### 3.3.5 `analyze()` 方法（传统模式）

除了专为 V3 设计的 `analyze_v3()`，分析器还保留了 `analyze()` 方法，使用基于球轨迹片段提取 + 合并的算法。该方法：
1. 提取连续球检测片段
2. 合并间隔 ≤ 1.0 秒的片段
3. 验证时长 (≥1.5s)、运动幅度 (bbox ≥ 30px)、球员在场
4. 音频辅助延长结束时间

#### 3.3.6 调试 CSV 输出

分析器支持逐帧写入调试 CSV 文件，包含以下列：
```
frame_id, time, ball_x, ball_y, ball_conf, player_count, is_hit, ball_speed, state, still_frames
```

---

### 3.4 音频检测 (`src/input/audio_detect.py`)

#### 3.4.1 击球声检测

使用能量检测 + 阈值方法识别羽毛球击球的短促声音特征，返回击球时间点列表 `List[float]`。

#### 3.4.2 欢呼声检测

检测观众欢呼/安静区间，用于辅助识别高分回合。返回区间列表 `List[Tuple[float, float]]`。

---

### 3.5 视频剪辑 (`src/utils/cutter.py`)

基于 `ffmpeg` 的视频剪辑工具，支持：
- 按时间区间切割
- 输出到分级目录 (S/A/B/C)
- 批量处理

---

## 4. 主流程 (`src/core/main.py`)

### 4.1 执行流程

```python
# 1. 初始化配置
config = ConfigManager(config_path)

# 2. 读取视频元数据
meta = VideoMetaReader(video_path).read()
fps = meta.fps

# 3. 音频检测
hit_events = audio_detector.detect_hits()
cheer_events = audio_detector.detect_cheers()

# 4. TrackNet V3 逐帧推理 + 状态机处理
model = TrackNetV3(...)
analyzer = RallyAnalyzer(config)

for frame in video:
    event = model.predict(frame)
    
    # 可选：写入调试 CSV
    analyzer.write_debug_frame(event)
    
    # 累积视频事件
    video_events.append(event)

# 5. 状态机分析
rallies = analyzer.analyze_v3(video_events, fps=fps)

# 6. 按评分分级
s_clips = [r for r in rallies if r.score >= 0.9]
a_clips = [r for r in rallies if 0.75 <= r.score < 0.9]
b_clips = [r for r in rallies if 0.6 <= r.score < 0.75]
c_clips = [r for r in rallies if r.score < 0.6]

# 7. 调用 ffmpeg 剪辑输出
cutter.cut(rallies, output_dir)
```

### 4.2 调试模式

当配置中启用调试模式时，系统会生成 `debug_frames.csv` 文件，记录每一帧的状态机状态、球位置、置信度等关键信息，便于调参和问题排查。

---

## 5. 配置示例

```json
{
  "model": {
    "tracknet_path": "src/ai_engine/tracknet.pt",
    "ball_conf_threshold": 0.25,
    "device": "auto",
    "half": true
  },
  "cut": {
    "min_rally_duration": 4.0,
    "quality_threshold": 0.75,
    "presence_threshold": 0.35
  },
  "output": {
    "directory": "output/cuts",
    "format": "mp4",
    "codec": "libx264"
  },
  "debug": {
    "enable_csv": false,
    "csv_path": "debug_frames.csv"
  }
}
```

---

## 6. 关键设计决策

### 6.1 为什么使用三态状态机

传统的基于阈值的方法（如"球连续出现 N 帧即为回合"）在羽毛球场景中表现不佳，原因：
- **高远球**会导致球飞出画面数秒
- **暗光环境**下球置信度波动大
- **杀球落地**瞬间球可能消失

三态状态机通过引入 "LOCKED" 状态，先确认球员进入发球准备，再等待球被击出，显著减少了误检。

### 6.2 为什么使用置信度质量评估

不是所有检测到的回合都有观赏价值。通过 TrackNet V3 的球检测置信度：
- **视觉质量均值 ≥ 0.75**: 确保球被清晰追踪
- **视觉存在率 ≥ 0.35**: 允许高远球等暂时出画的情况

这两个阈值配合，有效过滤了暗光下的低置信度噪点回合。

### 6.3 FPS 自适应

所有时间阈值都基于实际 FPS 动态计算，支持不同帧率（24/30/60fps）的输入视频。

---

## 7. 调参指南

### 7.1 回合检测过于敏感（误检多）
- 提高 `quality_threshold` (默认 0.75 → 0.85)
- 提高 `presence_threshold` (默认 0.35 → 0.50)
- 增加 `min_rally_duration` (默认 4.0 → 6.0)

### 7.2 回合检测不够敏感（漏检多）
- 降低 `quality_threshold` (默认 0.75 → 0.60)
- 降低 `presence_threshold` (默认 0.35 → 0.20)
- 检查 `ball_conf_threshold` 是否过高

### 7.3 状态机调试
启用 `debug_csv` 后，查看 CSV 中的 `state` 列：
- 如果很少进入 `LOCKED` 状态：检查 `player_count` 检测是否正常
- 如果经常从 `LOCKED` 退回 `IDLE`：发球检测阈值可能过高
- 如果 `ACTIVE` 状态结束过早：增加 `look_ahead_frames` 的倍数

---

## 8. 依赖与运行环境

### 8.1 Python 依赖
见 `requirements.txt`，核心依赖：
- `ultralytics`: YOLO 推理框架
- `opencv-python`: 视频帧读取
- `torch`: PyTorch 推理引擎

### 8.2 系统依赖
- **ffmpeg**: 视频剪辑必需
- **CUDA** (可选): GPU 加速推理

### 8.3 模型准备
运行 `setup_models.py` 自动下载 TrackNet V3 模型到指定路径。

---

## 9. 术语表

| 术语 | 说明 |
|------|------|
| Rally / 回合 | 从发球开始到死球结束的一段完整对抗 |
| TrackNet V3 | 基于 YOLO 的羽毛球专用检测模型（V3 版本） |
| ball_conf | 球检测置信度，0.0~1.0，值越高检测越可靠 |
| visual_quality_avg | 回合内所有正置信度帧的平均值 |
| visual_presence_rate | 回合内有球检测的帧数占比 |
| State Machine / 状态机 | IDLE → LOCKED → ACTIVE 三态自动机 |
| Hit Event / 击球事件 | 通过音频检测到的击球声音时间点 |

---

*文档结束*