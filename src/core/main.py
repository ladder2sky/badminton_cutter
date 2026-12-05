import sys
import os

# 添加项目根目录到 python path (须在导入 config/src 之前)
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config.paths import writable_dir

# Ultralytics 配置目录指向可写位置，避免打包后写入只读安装目录或权限报错
local_config_dir = writable_dir('.ultralytics_config')
os.environ['ULTRALYTICS_CONFIG_DIR'] = local_config_dir
os.environ['YOLO_CONFIG_DIR'] = local_config_dir
os.environ['ULTRALYTICS_NO_AUTOINSTALL'] = '1'  # 禁止自动安装依赖

import cv2
import time
from typing import List, Optional, Callable, Tuple

from src.ai_engine.player_detector import PlayerDetector
from src.ai_engine.tracknetv3 import ShuttlecockTrackerV3 # 导入 V3 类
from src.decision.rally_analyzer import RallyAnalyzer
from src.input.video_processor import VideoProcessor
from src.output.video_cutter import VideoCutter
import argparse
import re
from config.settings import Settings


def parse_time(time_str):
    """
    解析多种时间格式为秒数（浮点数）。
    
    支持的格式：
    - "42" 或 42 -> 42秒
    - "15:19" -> 15分19秒 = 919秒
    - "2:13;20" -> 2分13秒20(百分之一秒) = 133.20秒
    - "1:02:13;20" -> 1小时2分13秒20 = 3733.20秒
    - "1:02:13.20" -> 1小时2分13.20秒 (使用点号作为小数分隔)
    
    Args:
        time_str: 时间字符串或数字
        
    Returns:
        float: 秒数
    """
    if time_str is None:
        return None
    
    # 如果是数字直接返回
    if isinstance(time_str, (int, float)):
        return float(time_str)
    
    time_str = str(time_str).strip()
    if not time_str:
        return 0.0
    
    # 尝试匹配各种格式
    # 格式1: H:MM:SS[;ms] 或 H:MM:SS.ms (有时长)
    match = re.match(r'^(\d+):(\d+):(\d+)(?:[;\.](\d+))?$', time_str)
    if match:
        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = int(match.group(3))
        ms = int(match.group(4)) if match.group(4) else 0
        # 假设 ; 后面的数字是百分之一秒
        ms_fraction = ms / 100.0 if len(match.group(4) or '') <= 2 else ms / (10 ** len(match.group(4)))
        return hours * 3600 + minutes * 60 + seconds + ms_fraction
    
    # 格式2: MM:SS[;ms] 或 MM:SS.ms (分:秒)
    match = re.match(r'^(\d+):(\d+)(?:[;\.](\d+))?$', time_str)
    if match:
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        ms = int(match.group(3)) if match.group(3) else 0
        ms_fraction = ms / 100.0 if len(match.group(3) or '') <= 2 else ms / (10 ** len(match.group(3)))
        return minutes * 60 + seconds + ms_fraction
    
    # 格式3: 纯数字 (秒)
    try:
        return float(time_str)
    except ValueError:
        raise ValueError(f"无法解析时间格式: '{time_str}'。支持的格式: '42', '15:19', '2:13;20', '1:02:13;20'")


class BadmintonCutterEngine:
    def __init__(self, video_path, output_dir, use_gpu=False, max_frames=None, start_time=0, end_time=None,
                   camera_pos='center', skip_frames=0, generate_video=False, save_screenshots=False,
                   debug=False, merge_rallies=False, separate_clips=False, merge_clips=False,
                   log_callback: Optional[Callable[[str], None]] = None,
                   progress_callback: Optional[Callable[[int, int], None]] = None,
                   stage_callback: Optional[Callable[[str], None]] = None):
        # 回调接口：供 CLI(默认空) 与 GUI 使用；CLI 下均为 None，仅打印到控制台
        self.log_callback = log_callback
        self.progress_callback = progress_callback
        self.stage_callback = stage_callback

        self.video_path = video_path
        self.output_dir = output_dir
        self.use_gpu = use_gpu
        self.max_frames = max_frames
        self.start_time = start_time
        self.end_time = end_time
        self.camera_pos = camera_pos
        self.skip_frames = skip_frames
        self.generate_video = generate_video
        self.save_screenshots = save_screenshots
        self.debug = debug
        self.merge_rallies = merge_rallies
        self.separate_clips = separate_clips
        self.merge_clips = merge_clips
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        if self.save_screenshots:
            self.screenshot_dir = os.path.join(output_dir, "debug_screenshots")
            if not os.path.exists(self.screenshot_dir):
                os.makedirs(self.screenshot_dir)

        # 配置参数
        self.inference_size = (Settings.MODEL_INPUT_WIDTH, Settings.MODEL_INPUT_HEIGHT) # 推理分辨率
        
        # 0. 初始化模块
        device_str = 'cuda' if use_gpu else 'cpu'
        self._log(f"[Engine] Initializing modules on {device_str} using TrackNet V3...")
        self.processor = VideoProcessor(video_path, resize_dim=self.inference_size, 
                                        start_time=self.start_time, end_time=self.end_time)
        self.detector = PlayerDetector(device=device_str)
        
        # 加载 TrackNet V3 权重
        tracknet_weights = Settings.TRACKNET_V3_WEIGHTS_PATH
        self.tracker = ShuttlecockTrackerV3(model_path=tracknet_weights, video_path=video_path, device=device_str)
        self._log(f"[Engine] TrackNetV3 loaded with weights: {tracknet_weights}")

        # 决策分析器
        self.rally_analyzer = RallyAnalyzer(config={
            'ball_conf_threshold': Settings.DETECTION_CONFIDENCE_THRESHOLD,
            'speed_threshold': Settings.BALL_SPEED_THRESHOLD,
            'player_count_threshold': Settings.PLAYER_COUNT_THRESHOLD,
            'max_rally_duration': Settings.MAX_RALLY_DURATION,
            'min_rally_duration': Settings.MIN_RALLY_DURATION,
            'rally_gap_threshold': Settings.RALLY_GAP_THRESHOLD,
            'merge_rallies': merge_rallies
        })

    # ---------------- 回调辅助 ----------------
    def _log(self, message: str):
        """统一日志输出：打印到控制台，并回调给调用方(GUI)。"""
        print(message)
        if self.log_callback:
            self.log_callback(message)

    def _progress(self, current: int, total: int):
        """汇报处理进度 (已处理帧数 / 总帧数)。"""
        if self.progress_callback:
            self.progress_callback(current, total)

    def _stage(self, name: str):
        """切换阶段：分析视频 / 生成视频。"""
        self._log(f"[Stage] {name}")
        if self.stage_callback:
            self.stage_callback(name)

    # ---------------- 阶段一：分析 ----------------
    def analyze(self) -> List:
        """
        逐帧推理并基于 TrackNet V3 逻辑分段，返回回合(ClipSegment)列表。
        只做分析、不生成视频，便于 GUI 先展示回合列表、再由用户决定裁剪哪些。
        """
        self._stage("分析视频")

        # 1. 调试写入器初始化
        if self.debug:
            self.rally_analyzer.initialize_debug_writer(os.path.join(self.output_dir, "debug_frames.csv"))

        # 2. 视频分析 (使用已有的 frame_gen 逻辑)
        frame_gen = self.processor.get_frame_generator()
        fps = self.processor.fps

        # 总帧数用于进度回调 (依据处理区间；若限制了 max_frames 则取两者较小值)
        total_frames = max(0, int((self.processor.end_time - self.processor.start_time) * fps))
        if self.max_frames:
            total_frames = min(total_frames, self.max_frames) if total_frames else self.max_frames

        # 初始化预览视频写入
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_path = os.path.join(self.output_dir, "debug_preview.mp4")
        out_writer = cv2.VideoWriter(out_path, fourcc, fps, self.inference_size) if self.debug else None

        video_events = []
        processed_count = 0

        self._log("[Engine] Starting video processing...")
        try:
            # 这里的 frame_gen 已经处理了跳帧和起始时间
            for original_frame, small_frame, frame_id in frame_gen:
                if self.max_frames and processed_count >= self.max_frames:
                    break

                # --- 核心推理逻辑 ---
                ball_pos, ball_conf, ball_speed = self.tracker.predict(small_frame)

                # 球员检测
                raw_detections = self.detector.detect(small_frame)
                player_count = len(raw_detections)

                # 构造数据
                event_data = {
                    "frame_id": frame_id,
                    "time": frame_id / fps,
                    "ball_pos": ball_pos,
                    "ball_conf": ball_conf,
                    "ball_speed": ball_speed,
                    "player_count": player_count
                }
                video_events.append(event_data)

                # 将这一帧的数据实时写入 CSV，并绘制预览图 (仅 debug 模式)
                if self.debug:
                    self.rally_analyzer.write_debug_frame(event_data)
                    debug_frame = self.detector.draw_detections(small_frame, raw_detections)
                    if ball_pos:
                        cv2.circle(debug_frame, ball_pos, 5, (0, 0, 255), -1)
                    out_writer.write(debug_frame)

                processed_count += 1
                if total_frames:
                    self._progress(processed_count, total_frames)
                if processed_count % 100 == 0:
                    self._log(f"Processed {processed_count} frames...")

        except Exception as e:
            self._log(f"Error during processing: {e}")

        # --- 释放资源 ---
        if self.debug:
            out_writer.release()
            self.rally_analyzer.close_debug_writer()
        self.processor.release()

        # 3. 综合决策
        self._log("[Engine] Analyzing rallies using V3 logic...")
        rallies = self.rally_analyzer.analyze_v3(video_events, fps=fps)

        self._log("[Result] Self-inspection (TrackNet V3):")
        for i, rally in enumerate(rallies):
            self._log(f"Rally #{i+1} | {rally.start_time:.2f}s - {rally.end_time:.2f}s | Score: {rally.score:.2f}")
        self._log(f"[Engine] Analysis finished: {len(rallies)} rally(ies) detected.")

        return rallies

    # ---------------- 阶段二：生成 ----------------
    def generate(self, segments: List[Tuple[float, float]], separate_clips: Optional[bool] = None,
                 merge_clips: Optional[bool] = None):
        """
        根据给定的片段列表([(start, end), ...])剪辑生成视频。
        :param segments: 片段列表；可来自 analyze() 的全部回合，也可来自用户在 GUI 中勾选的子集
        :param separate_clips: 是否为每个片段生成独立文件；None 表示沿用实例参数
        :param merge_clips: 是否合并为高光视频；None 表示沿用实例参数
        """
        separate_clips = self.separate_clips if separate_clips is None else separate_clips
        merge_clips = self.merge_clips if merge_clips is None else merge_clips

        if not segments:
            self._log("[Engine] No segments to generate.")
            return

        self._stage("生成视频")
        cutter = VideoCutter(self.video_path, self.output_dir)

        # 为每个回合生成独立的视频文件
        if separate_clips:
            self._log("[Engine] Generating separate clip files for each rally...")
            cutter.cut_separate_clips(segments, output_prefix="rally")
            self._log(f"  Generated {len(segments)} separate clip files.")

        # 合并为高光视频 (显式要求合并，或未指定分离时的默认行为)
        if merge_clips:
            self._log("[Engine] Merging all rallies into highlights video...")
            cutter.cut_and_merge(segments, "highlights.mp4")
        elif not separate_clips:
            self._log("[Engine] Generating highlights video...")
            cutter.cut_and_merge(segments, "highlights.mp4")

    # ---------------- 完整流水线 ----------------
    def run(self):
        """完整流水线：分析 + 生成，供 CLI 使用。"""
        start_time_total = time.time()
        rallies = self.analyze()
        segments = [(r.start_time, r.end_time) for r in rallies]
        if self.generate_video and segments:
            self.generate(segments)
        self._log(f"Complete. Time: {time.time() - start_time_total:.2f}s.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Badminton Video Auto-Cutter")
    parser.add_argument("video_path", type=str, help="Path to the input video file")
    parser.add_argument("--output", type=str, default="output", help="Directory to save outputs")
    parser.add_argument("--gpu", action="store_true", help="Enable GPU acceleration")
    parser.add_argument("--preview", action="store_true", default=True, help="Generate debug preview video")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to process")
    parser.add_argument("--skip-frames", type=int, default=0, help="Skip frames at start")
    parser.add_argument("--start-time", type=parse_time, default=0.0, 
                        help="Start time. Supports: seconds (42), min:sec (15:19), min:sec;cs (2:13;20), h:mm:ss;cs (1:02:13;20)")
    parser.add_argument("--end-time", type=parse_time, default=None, 
                        help="End time. Supports: seconds (42), min:sec (15:19), min:sec;cs (2:13;20), h:mm:ss;cs (1:02:13;20). Default is video end.")
    parser.add_argument("--camera-pos", type=str, default="center", choices=["left", "center", "right"])
    parser.add_argument("--generate-video", action="store_true", help="Generate final highlights video")
    parser.add_argument("--save-screenshots", action="store_true", help="Save debug screenshots")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (outputs debug_frames.csv and debug_preview.mp4)")
    parser.add_argument("--separate-clips", action="store_true", help="Generate separate video files for each rally (requires --generate-video)")
    parser.add_argument("--merge-clips", action="store_true", help="Merge all rallies into one highlights video (requires --generate-video)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}")
    else:
        # 输出目录: 开发环境为 <项目根>/output/<名称>，打包后为可写数据目录
        output_dir = writable_dir("output", args.output)
        engine = BadmintonCutterEngine(
            args.video_path, 
            output_dir=output_dir, 
            use_gpu=args.gpu, 
            max_frames=args.max_frames, 
            start_time=args.start_time,
            end_time=args.end_time,
            camera_pos=args.camera_pos,
            skip_frames=args.skip_frames,
            generate_video=args.generate_video,
            save_screenshots=args.save_screenshots,
            debug=args.debug,
            separate_clips=args.separate_clips,
            merge_clips=args.merge_clips
        )
        engine.run()
