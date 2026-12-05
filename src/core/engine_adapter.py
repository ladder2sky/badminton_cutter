"""
===============================================================================
GUI 适配层
===============================================================================
在「底层引擎 (BadmintonCutterEngine)」与「GUI」之间提供稳定、面向流程的接口：

- 分阶段调用：analyze() 只分析并返回回合列表；generate() 针对选定片段生成视频，
  天然支持「先分析 → 用户勾选若干回合 → 生成」的两步工作流。
- 回调透传：日志 / 进度 / 阶段回调，供 GUI 更新界面。
- 路径解析：输出目录统一经 config.paths 解析，兼容开发环境与 PyInstaller 打包环境。

GUI 只依赖本模块，不直接 import 引擎实现，便于后续替换与单元测试。
===============================================================================
"""
import os
from typing import Callable, List, Optional, Tuple

from config.paths import writable_dir
from src.core.main import BadmintonCutterEngine


class BadmintonPipeline:
    """GUI 面向的两阶段流水线：analyze() → 勾选回合 → generate()。"""

    def __init__(self, video_path: str, output_name: str, *, use_gpu: bool = False,
                 start_time: float = 0.0, end_time: Optional[float] = None,
                 camera_pos: str = "center", max_frames: Optional[int] = None,
                 debug: bool = False,
                 log_callback: Optional[Callable[[str], None]] = None,
                 progress_callback: Optional[Callable[[int, int], None]] = None,
                 stage_callback: Optional[Callable[[str], None]] = None):
        """
        :param video_path: 原始视频路径
        :param output_name: 输出子目录名，最终输出位于 <output 根>/<output_name>
        :param use_gpu: 是否启用 GPU
        :param start_time/end_time: 处理区间(秒)
        :param camera_pos: 机位 ('left'/'center'/'right')
        :param max_frames: 最大处理帧数(调试用)
        :param debug: 是否输出调试文件
        :param log_callback/progress_callback/stage_callback: 界面回调
        """
        self.video_path = video_path
        self.output_dir = writable_dir("output", output_name)
        self.log_callback = log_callback
        self.stage_callback = stage_callback

        self._engine_kwargs = dict(
            video_path=video_path,
            output_dir=self.output_dir,
            use_gpu=use_gpu,
            max_frames=max_frames,
            start_time=start_time,
            end_time=end_time,
            camera_pos=camera_pos,
            debug=debug,
            log_callback=log_callback,
            progress_callback=progress_callback,
            stage_callback=stage_callback,
        )

        self._engine: Optional[BadmintonCutterEngine] = None
        self.rallies: List = []  # 最近一次 analyze() 得到的回合列表

    def _engine_instance(self) -> BadmintonCutterEngine:
        """惰性创建引擎(避免在主线程中过早加载模型权重)。"""
        if self._engine is None:
            self._engine = BadmintonCutterEngine(**self._engine_kwargs)
        return self._engine

    def analyze(self) -> List:
        """阶段一：分析视频，返回回合(ClipSegment)列表并缓存到 self.rallies。"""
        self.rallies = self._engine_instance().analyze()
        return self.rallies

    def generate(self, segments: List[Tuple[float, float]], *,
                 separate_clips: Optional[bool] = None,
                 merge_clips: Optional[bool] = None):
        """
        阶段二：针对给定片段生成视频。
        :param segments: [(start, end), ...]，可来自 self.rallies 的全部或用户勾选的子集
        :param separate_clips: 是否为每个片段生成独立文件
        :param merge_clips: 是否合并为高光视频
        """
        self._engine_instance().generate(segments, separate_clips=separate_clips, merge_clips=merge_clips)

    # ---------------- 阶段二：面向“勾选结果”的导出 ----------------
    def generate_highlights(self, segments: List[Tuple[float, float]],
                            output_filename: str = "highlights.mp4") -> str:
        """
        将勾选片段合并为高光视频(使用源视频音频)，返回输出文件路径。
        :param segments: [(start, end), ...]
        :param output_filename: 输出文件名
        """
        from src.output.video_cutter import VideoCutter

        if not segments:
            raise ValueError("没有可生成的片段")

        self._stage("生成高光视频")
        self._log(f"[Pipeline] 合并 {len(segments)} 个片段 -> {output_filename}")
        cutter = VideoCutter(self.video_path, self.output_dir)
        cutter.cut_and_merge(segments, output_filename)

        out_path = os.path.join(self.output_dir, output_filename)
        self._log(f"[Pipeline] 高光视频已生成: {out_path}")
        return out_path

    def generate_kdenlive_project(self, segments: List[Tuple[float, float]],
                                  bgm_path: str, project_name: str) -> str:
        """
        针对勾选的回合生成 KDEnLive 项目：
        先为每个片段生成独立视频(供项目引用) -> 写 CSV -> 基于模板生成 .kdenlive。
        :param segments: 勾选的 [(start, end), ...]
        :param bgm_path: BGM 音频文件路径
        :param project_name: 项目名(同时作为 CSV/.kdenlive 文件名)
        :return: 生成的 .kdenlive 文件路径
        """
        from src.output.video_cutter import VideoCutter
        from src.kdenlive_generator.generate_csv import generate_csv
        from src.kdenlive_generator.kdenlive_generator import generate_project

        if not segments:
            raise ValueError("没有可生成的片段")
        if not bgm_path or not os.path.isfile(bgm_path):
            raise FileNotFoundError(f"BGM 文件不存在: {bgm_path}")

        self._stage("生成 kdenlive 项目")
        self._log(f"[Pipeline] 为 {len(segments)} 个回合生成独立片段…")
        cutter = VideoCutter(self.video_path, self.output_dir)
        clip_paths = cutter.cut_separate_clips(segments, output_prefix="rally")
        if not clip_paths:
            raise RuntimeError("片段生成失败，无法继续生成 kdenlive 项目")

        scripts_dir = writable_dir("kdenlive_scripts")
        csv_path = os.path.join(scripts_dir, f"{project_name}.csv")
        kdenlive_path = os.path.join(scripts_dir, f"{project_name}.kdenlive")

        generate_csv(clip_paths, bgm_path, csv_path)
        self._log(f"[Pipeline] CSV 已生成: {csv_path}")
        generate_project(csv_path, kdenlive_path)
        self._log(f"[Pipeline] kdenlive 项目已生成: {kdenlive_path}")
        return kdenlive_path

    # ---------------- 回调辅助 ----------------
    def _log(self, message: str):
        print(message)
        if self.log_callback:
            self.log_callback(message)

    def _stage(self, name: str):
        self._log(f"[Stage] {name}")
        if self.stage_callback:
            self.stage_callback(name)
