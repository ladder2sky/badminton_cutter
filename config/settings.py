"""
===============================================================================
羽毛球视频分析系统 - 统一配置中心
===============================================================================
所有散落在代码各处的硬编码参数统一在此定义。
每个参数都标注了用途说明，便于理解和维护。

修改参数时请注意：
- 阈值类参数（如置信度、视觉质量）需要根据实际视频素材调优
- 分辨率参数会影响性能和精度的平衡
===============================================================================
"""

from config.paths import resource_path

# ==================== 模型权重 ====================
# 随程序打包的只读资源；引用位置: src/core/main.py
TRACKNET_V3_WEIGHTS_PATH = resource_path("weights", "TrackNet_best.pt")


# ==================== 模型推理配置 ====================
# TrackNetV3 球检测模型的输入尺寸与网络维度
# 引用位置: src/ai_engine/tracknetv3.py, src/core/main.py

MODEL_INPUT_WIDTH = 512                 # 模型输入宽度(像素)
MODEL_INPUT_HEIGHT = 288                # 模型输入高度(像素)
TRACKNETV3_INPUT_FRAMES = 9             # 滑动窗口帧数
TRACKNETV3_IN_DIM = 27                  # 输入通道数(9帧×3通道=27)
TRACKNETV3_OUT_DIM = 8                  # 输出特征维度


# ==================== 球员检测配置 ====================
# 引用位置: src/ai_engine/player_detector.py

PLAYER_DETECTION_CONFIDENCE_THRESHOLD = 0.3  # YOLO 球员(person)检测最低置信度


# ==================== 回合分析配置 ====================
# TrackNet V3 状态机、球置信度门限与回合过审判定阈值
# 引用位置: src/ai_engine/tracknetv3.py, src/decision/rally_analyzer.py

BALL_SPEED_THRESHOLD = 15.0             # 球速度阈值(像素/帧)，高于此值判定为"起球"，触发回合开始
V3_LOOK_AHEAD_SECONDS = 2.0             # 死球观察期(秒)，向后观察判断球是否丢失
V3_STILL_THRESHOLD_SECONDS = 1.0        # 球员静止判定时长(秒)，超过此时长视为已就位
V3_PLAYER_COUNT_THRESHOLD = 2           # 静止球员数量阈值，达到此数量视为就位（重要参数）
V3_MIN_RALLY_DURATION = 4.0             # 最小回合时长(秒)，短于此时间的回合作废

# 球置信度的两级门限：单帧层先过滤，回合层再统计，故相邻排列便于对照上下游
DETECTION_CONFIDENCE_THRESHOLD = 0.6    # 单帧门限：热力图峰值低于此值，该帧判定为"无球"
V3_VISUAL_QUALITY_THRESHOLD = 0.65      # 回合门限：回合内非零置信度均值低于此值则丢弃（重要参数）
V3_VISUAL_PRESENCE_THRESHOLD = 0.40     # 回合门限：非零置信度帧占比低于此值则丢弃（重要参数）


# ==================== 为兼容类风格访问提供的 Settings 包装器 ====================
# 部分模块使用 Settings.PARAM_NAME 方式访问配置，此类提供统一入口
class Settings:
    """统一配置类，支持 Settings.PARAM_NAME 风格访问"""

    # 模型权重
    TRACKNET_V3_WEIGHTS_PATH = TRACKNET_V3_WEIGHTS_PATH

    # 模型推理配置
    MODEL_INPUT_WIDTH = MODEL_INPUT_WIDTH
    MODEL_INPUT_HEIGHT = MODEL_INPUT_HEIGHT
    TRACKNETV3_INPUT_FRAMES = TRACKNETV3_INPUT_FRAMES
    TRACKNETV3_IN_DIM = TRACKNETV3_IN_DIM
    TRACKNETV3_OUT_DIM = TRACKNETV3_OUT_DIM

    # 球员检测
    PLAYER_DETECTION_CONFIDENCE_THRESHOLD = PLAYER_DETECTION_CONFIDENCE_THRESHOLD

    # 回合分析
    BALL_SPEED_THRESHOLD = BALL_SPEED_THRESHOLD
    V3_LOOK_AHEAD_SECONDS = V3_LOOK_AHEAD_SECONDS
    V3_STILL_THRESHOLD_SECONDS = V3_STILL_THRESHOLD_SECONDS
    V3_PLAYER_COUNT_THRESHOLD = V3_PLAYER_COUNT_THRESHOLD
    V3_MIN_RALLY_DURATION = V3_MIN_RALLY_DURATION
    DETECTION_CONFIDENCE_THRESHOLD = DETECTION_CONFIDENCE_THRESHOLD
    V3_VISUAL_QUALITY_THRESHOLD = V3_VISUAL_QUALITY_THRESHOLD
    V3_VISUAL_PRESENCE_THRESHOLD = V3_VISUAL_PRESENCE_THRESHOLD
