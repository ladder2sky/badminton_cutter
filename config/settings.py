"""
===============================================================================
羽毛球视频分析系统 - 统一配置中心
===============================================================================
所有散落在代码各处的硬编码参数统一在此定义。
每个参数都标注了用途说明和引用位置，便于理解和维护。

修改参数时请注意：
- 阈值类参数（如置信度、相似度）需要根据实际视频素材调优
- 分辨率参数会影响性能和精度的平衡
- 权重参数影响精彩片段评分算法的倾向性
===============================================================================
"""

# ==================== 路径配置 ====================
# 控制输入输出目录
# 引用位置: src/core/main.py
INPUT_DIR = "input/"                    # 视频输入文件夹
OUTPUT_DIR = "output/"                  # 结果输出文件夹

# 模型权重文件路径
# 引用位置: src/core/main.py
TRACKNET_V1_WEIGHTS_PATH = "models/tracknet.pth"      # TrackNet V1 模型权重文件
TRACKNET_V3_WEIGHTS_PATH = "weights/TrackNet_best.pt"    # TrackNet V3 模型权重文件


# ==================== 模型推理配置 ====================
# TrackNet 模型相关参数，影响球检测精度和推理性能
# 引用位置: src/ai_engine/tracknet_model.py, src/ai_engine/tracknetv3.py

TRACKNET_INPUT_SIZE = (512, 288)        # TrackNet 模型输入分辨率 (width, height)
TRACKNET_WINDOW_FRAMES = 9              # 滑动窗口帧数，输入通道数 = 帧数 × 3
TRACKNET_IN_DIM = 27                    # 模型输入通道数 (9帧×3通道=27)
TRACKNET_OUT_DIM = 8                    # 空间金字塔池化输出维度
TRACKNET_DEVICE = "cuda"                # 推理设备 ("cuda" 或 "cpu")
TRACKNET_BACKGROUND_SAMPLES = 100       # 背景平均图采样帧数，用于生成背景参考图


# ==================== 检测阈值配置 ====================
# 控制球检测的灵敏度和抗干扰能力
# 引用位置: src/ai_engine/tracknet_model.py, src/ai_engine/tracknetv3.py, src/utils/static_filter.py

DETECTION_CONFIDENCE_THRESHOLD = 0.6    # 有效检球的最低置信度，低于此值的检测结果被丢弃
STATIC_FILTER_HISTORY_SIZE = 30         # 静态干扰过滤历史窗口，用于判断位置是否长期不变
STATIC_FILTER_DIST_THRESHOLD = 5.0      # 判定静止的最大位移(像素)，小于此值认为球未移动
STATIC_FILTER_MIN_FRAMES = 10           # 触发静止检测的最小历史长度，历史帧数不足时不启用过滤

# 模型输入尺寸 (TrackNet V1 和 TrackNetV3 通用)
# 引用位置: src/ai_engine/tracknet.py, src/ai_engine/tracknetv3.py
MODEL_INPUT_WIDTH = 512                 # TrackNet 模型输入宽度 (像素)
MODEL_INPUT_HEIGHT = 288                # TrackNet 模型输入高度 (像素)

# 球检测置信度阈值
# 引用位置: src/ai_engine/tracknet.py, src/ai_engine/tracknetv3.py
BALL_CONFIDENCE_THRESHOLD = DETECTION_CONFIDENCE_THRESHOLD  # 有效检球的最低置信度 (0.0~1.0)

# TrackNet V1 专用置信度阈值 (V1模型置信度分布与V3不同,需要更低的门槛)
# 引用位置: src/ai_engine/tracknet.py
TRACKNET_V1_CONFIDENCE_THRESHOLD = 0.2


# ==================== 音频分析配置 ====================
# 控制击球声检测的灵敏度和准确性
# 引用位置: src/ai_engine/audio_analyzer.py

AUDIO_SAMPLE_RATE = 16000               # 音频重采样目标(Hz)，统一音频采样率
AUDIO_BLOCK_SIZE = 512                  # 短时傅里叶变换窗口样本数，影响频率分辨率
AUDIO_HOP_LENGTH = 160                  # 滑动步长样本数，影响时间分辨率
AUDIO_HIT_ENERGY_THRESHOLD = 0.4        # 击球声最小能量阈值，低于此值认为是背景噪音
AUDIO_HIGH_FREQ_RATIO_THRESHOLD = 0.2   # 高频能量占比阈值，击球声通常高频成分较多
AUDIO_HIT_MIN_INTERVAL = 0.15           # 击球最小间隔(秒)，防止同一击球被重复检测


# ==================== 回合分析配置 ====================
# 控制回合分段和场景切换检测
# 引用位置: src/decision/rally_analyzer.py, src/core/main.py

RALLY_TIMEOUT_THRESHOLD = 3.0           # 球丢失后判定回合结束的时间(秒)，超过此时间无球则结束回合
SCENE_CHANGE_SIMILARITY = 0.85          # 镜头切换MSSIM相似度阈值，低于此值认为场景发生变化
SCENE_CHANGE_CONSECUTIVE = 5            # 连续低于阈值才判定切换的帧数，防止误判

# 回合分析阈值参数
# 引用位置: src/core/main.py (RallyAnalyzer 初始化)
BALL_SPEED_THRESHOLD = 15.0             # 球速度阈值(像素/帧)，低于此值认为球静止
PLAYER_COUNT_THRESHOLD = 3              # 球员数量阈值，少于此值认为场上球员不足
MAX_RALLY_DURATION = 30.0              # 最大回合时长(秒)，超过此时间的回合作废
MIN_RALLY_DURATION = 4.0               # 最小回合时长(秒)，短于此时间的回合作废
RALLY_GAP_THRESHOLD = 1.0              # 回合间隙阈值(秒)，短于此时间的两个回合合并

# TrackNet V3 专用回合分析参数
# 引用位置: src/decision/rally_analyzer.py (analyze_v3 方法)
V3_LOOK_AHEAD_SECONDS = 2.0             # 死球观察期时长(秒)，向后观察的帧数用于判断球是否丢失
V3_STILL_THRESHOLD_SECONDS = 2.0        # 球员静止判定时长(秒)，超过此时长认为球员已就位
V3_MIN_RALLY_DURATION = 4.0             # V3模式最小回合时长(秒)，短于此时间的回合作废
V3_PLAYER_COUNT_THRESHOLD = 3           # V3模式静止球员数量阈值，达到此数量认为球员就位， 非常重要的参数
V3_VISUAL_QUALITY_THRESHOLD = 0.80     # V3视觉质量平均阈值，低于此值认为视觉质量不足， 非常重要的参数
V3_VISUAL_PRESENCE_THRESHOLD = 0.40     # V3视觉存在率阈值，低于此值认为轨迹不连贯, 非常重要的参数


# ==================== 视频处理配置 ====================
# 控制视频处理流程和通用检测参数
# 引用位置: src/core/main.py

INFERENCE_SIZE = (640, 640)             # 通用检测推理分辨率，用于非TrackNet的检测推理
FRAME_SKIP_INTERVAL = 1                 # 帧跳过间隔，1表示不跳过
SHUTTLECOCK_LOSS_TIMEOUT = 3.0          # 羽毛球丢失超时时间(秒)
MIN_CLIP_DURATION = 2.0                 # 最小片段时长(秒)，低于此值的片段被丢弃


# ==================== 评分算法配置 ====================
# 控制精彩片段评分公式的权重和归一化参数
# 引用位置: src/core/main.py

SCORE_HIT_WEIGHT = 0.4                  # 击球数权重(w1)，击球越多分数越高
SCORE_DURATION_WEIGHT = 0.4             # 时长权重(w2)，回合越长分数越高
SCORE_AUDIO_WEIGHT = 0.2                # 音频峰值权重(w3)，击球声越响亮分数越高
SCORE_HIT_NORMALIZER = 10.0             # 击球数归一化参考值，用于将击球数映射到0-1范围
SCORE_DURATION_NORMALIZER = 20.0        # 时长归一化参考值(秒)，用于将时长映射到0-1范围
SCORE_THRESHOLD = 0.6                   # 精彩片段最低评分阈值，低于此值的片段不输出


# ==================== 为兼容类风格访问提供的 Settings 包装器 ====================
# 某些模块使用 Settings.PARAM_NAME 方式访问配置，此类提供统一入口
class Settings:
    """统一配置类，支持 Settings.PARAM_NAME 风格访问"""
    
    # 路径配置
    INPUT_DIR = "input/"
    OUTPUT_DIR = "output/"
    TRACKNET_V1_WEIGHTS_PATH = TRACKNET_V1_WEIGHTS_PATH
    TRACKNET_V3_WEIGHTS_PATH = TRACKNET_V3_WEIGHTS_PATH
    
    # 模型输入尺寸 (TrackNet V1 和 TrackNetV3 通用)
    MODEL_INPUT_WIDTH = 512
    MODEL_INPUT_HEIGHT = 288
    
    # 球检测置信度阈值
    DETECTION_CONFIDENCE_THRESHOLD = DETECTION_CONFIDENCE_THRESHOLD
    BALL_CONFIDENCE_THRESHOLD = DETECTION_CONFIDENCE_THRESHOLD
    
    # TrackNet V1 专用置信度阈值
    TRACKNET_V1_CONFIDENCE_THRESHOLD = TRACKNET_V1_CONFIDENCE_THRESHOLD
    
    # YOLO 球员检测置信度阈值
    PLAYER_DETECTION_CONFIDENCE_THRESHOLD = 0.3
    
    # TrackNetV3 专用
    TRACKNETV3_INPUT_FRAMES = TRACKNET_WINDOW_FRAMES  # 9帧
    TRACKNETV3_IN_DIM = TRACKNET_IN_DIM               # 27通道
    TRACKNETV3_OUT_DIM = TRACKNET_OUT_DIM             # 8维度
    
    # 其他配置直接引用上方常量
    TRACKNET_DEVICE = TRACKNET_DEVICE
    TRACKNET_BACKGROUND_SAMPLES = TRACKNET_BACKGROUND_SAMPLES
    STATIC_FILTER_HISTORY_SIZE = STATIC_FILTER_HISTORY_SIZE
    STATIC_FILTER_DIST_THRESHOLD = STATIC_FILTER_DIST_THRESHOLD
    STATIC_FILTER_MIN_FRAMES = STATIC_FILTER_MIN_FRAMES
    AUDIO_SAMPLE_RATE = AUDIO_SAMPLE_RATE
    AUDIO_BLOCK_SIZE = AUDIO_BLOCK_SIZE
    AUDIO_HOP_LENGTH = AUDIO_HOP_LENGTH
    AUDIO_HIT_ENERGY_THRESHOLD = AUDIO_HIT_ENERGY_THRESHOLD
    AUDIO_HIGH_FREQ_RATIO_THRESHOLD = AUDIO_HIGH_FREQ_RATIO_THRESHOLD
    AUDIO_HIT_MIN_INTERVAL = AUDIO_HIT_MIN_INTERVAL
    RALLY_TIMEOUT_THRESHOLD = RALLY_TIMEOUT_THRESHOLD
    SCENE_CHANGE_SIMILARITY = SCENE_CHANGE_SIMILARITY
    SCENE_CHANGE_CONSECUTIVE = SCENE_CHANGE_CONSECUTIVE
    
    # 回合分析阈值参数
    BALL_SPEED_THRESHOLD = BALL_SPEED_THRESHOLD
    PLAYER_COUNT_THRESHOLD = PLAYER_COUNT_THRESHOLD
    MAX_RALLY_DURATION = MAX_RALLY_DURATION
    MIN_RALLY_DURATION = MIN_RALLY_DURATION
    RALLY_GAP_THRESHOLD = RALLY_GAP_THRESHOLD
    
    # TrackNet V3 专用回合分析参数
    V3_LOOK_AHEAD_SECONDS = V3_LOOK_AHEAD_SECONDS
    V3_STILL_THRESHOLD_SECONDS = V3_STILL_THRESHOLD_SECONDS
    V3_MIN_RALLY_DURATION = V3_MIN_RALLY_DURATION
    V3_PLAYER_COUNT_THRESHOLD = V3_PLAYER_COUNT_THRESHOLD
    V3_VISUAL_QUALITY_THRESHOLD = V3_VISUAL_QUALITY_THRESHOLD
    V3_VISUAL_PRESENCE_THRESHOLD = V3_VISUAL_PRESENCE_THRESHOLD
    
    INFERENCE_SIZE = INFERENCE_SIZE
    FRAME_SKIP_INTERVAL = FRAME_SKIP_INTERVAL
    SHUTTLECOCK_LOSS_TIMEOUT = SHUTTLECOCK_LOSS_TIMEOUT
    MIN_CLIP_DURATION = MIN_CLIP_DURATION
    SCORE_HIT_WEIGHT = SCORE_HIT_WEIGHT
    SCORE_DURATION_WEIGHT = SCORE_DURATION_WEIGHT
    SCORE_AUDIO_WEIGHT = SCORE_AUDIO_WEIGHT
    SCORE_HIT_NORMALIZER = SCORE_HIT_NORMALIZER
    SCORE_DURATION_NORMALIZER = SCORE_DURATION_NORMALIZER
    SCORE_THRESHOLD = SCORE_THRESHOLD
