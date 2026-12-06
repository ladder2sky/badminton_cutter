"""
===============================================================================
GUI 适配层
===============================================================================
在「底层引擎 (BadmintonCutterEngine)」与「GUI」之间提供稳定、面向流程的接口：

- 分阶段调用：analyze() 分析视频并把每个回合剪成独立短视频(rallies/)；
  用户在 GUI 中勾选若干回合后，generate_highlights() / generate_kdenlive_project()
  再基于这些短视频合成高光视频或生成 kdenlive 项目。
- 回调透传：日志 / 进度 / 阶段回调，供 GUI 更新界面。
- 路径解析：输出目录统一经 config.paths 解析，兼容开发环境与 PyInstaller 打包环境。

输出目录结构(以 GUI 中填写的输出目录为根)：
    <output>/rallies/          每个回合的独立短视频 rally_NN.mp4
    <output>/csv/              中间清单 <项目名>.csv
    <output>/scripts/          最终项目文件 <项目名>.kdenlive
    <output>/highlights.mp4    勾选回合合成的高光视频

GUI 只依赖本模块，不直接 import 引擎实现，便于后续替换与单元测试。
===============================================================================
"""
import os
from typing import Callable, List, Optional

from config.paths import writable_dir
from src.core.main import BadmintonCutterEngine


def _resolve_output_dir(video_path: str, output_dir: str) -> str:
    """把输出目录规范为绝对路径并确保存在。

    绝对路径直接采用；相对路径或空值回退到 <output 根>/<名称>，
    名称缺省时取视频文件名(不含扩展名)。
    """
    output_dir = (output_dir or "").strip()
    if not output_dir:
        output_dir = os.path.splitext(os.path.basename(video_path))[0]
    if not os.path.isabs(output_dir):
        output_dir = writable_dir("output", output_dir)
    # 统一为 Windows 原生分隔符(反斜杠)，避免正/反斜杠混用
    output_dir = os.path.normpath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


class BadmintonPipeline:
    """GUI 面向的两阶段流水线：analyze() → 勾选回合 → 合成高光 / 生成 kdenlive。"""

    SUBDIR_RALLIES = "rallies"
    SUBDIR_CSV = "csv"
    SUBDIR_SCRIPTS = "scripts"

    def __init__(self, video_path: str, output_dir: str = "", *, use_gpu: bool = False,
                 start_time: float = 0.0, end_time: Optional[float] = None,
                 camera_pos: str = "center", max_frames: Optional[int] = None,
                 debug: bool = False,
                 log_callback: Optional[Callable[[str], None]] = None,
                 progress_callback: Optional[Callable[[int, int], None]] = None,
                 stage_callback: Optional[Callable[[str], None]] = None):
        """
        :param video_path: 原始视频路径
        :param output_dir: 输出目录。绝对路径则直接使用；相对路径/留空则回退到
                           <output 根>/<output_dir 或视频文件名>
        :param use_gpu: 是否启用 GPU
        :param start_time/end_time: 处理区间(秒)
        :param camera_pos: 机位 ('left'/'center'/'right')
        :param max_frames: 最大处理帧数(调试用)
        :param debug: 是否输出调试文件
        :param log_callback/progress_callback/stage_callback: 界面回调
        """
        self.video_path = video_path
        self.output_dir = _resolve_output_dir(video_path, output_dir)
        self.rallies_dir = os.path.join(self.output_dir, self.SUBDIR_RALLIES)
        self.csv_dir = os.path.join(self.output_dir, self.SUBDIR_CSV)
        self.scripts_dir = os.path.join(self.output_dir, self.SUBDIR_SCRIPTS)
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
        self.rallies: List = []   # 最近一次 analyze() 得到的回合列表
        self.clip_paths: List[str] = []  # 与 rallies 一一对应的短视频路径(失败项为空串)

    def _engine_instance(self) -> BadmintonCutterEngine:
        """惰性创建引擎(避免在主线程中过早加载模型权重)。"""
        if self._engine is None:
            self._engine = BadmintonCutterEngine(**self._engine_kwargs)
        return self._engine

    def analyze(self) -> List:
        """阶段一：分析视频，并把每个回合剪成独立短视频存入 rallies/ 目录。

        返回回合(ClipSegment)列表；短视频路径见 self.clip_paths(与返回列表顺序一致)。
        """
        self.rallies = self._engine_instance().analyze()

        self.clip_paths = []
        if self.rallies:
            from src.output.video_cutter import VideoCutter

            self._stage("生成回合短视频")
            os.makedirs(self.rallies_dir, exist_ok=True)
            segments = [(r.start_time, r.end_time) for r in self.rallies]
            cutter = VideoCutter(self.video_path, self.rallies_dir)
            cutter.cut_separate_clips(segments, output_prefix="rally")

            # cut_separate_clips 只返回成功项；按预期文件名重建以保证与 rallies 索引对齐
            self.clip_paths = []
            for i in range(len(self.rallies)):
                expected = os.path.join(self.rallies_dir, f"rally_{i + 1:02d}.mp4")
                self.clip_paths.append(expected if os.path.isfile(expected) else "")
            self._log(f"[Pipeline] 已生成 {len(self.rallies)} 个回合短视频 -> {self.rallies_dir}")

        return self.rallies

    # ---------------- 阶段二：基于勾选的短视频导出 ----------------
    def generate_highlights(self, clip_paths: List[str],
                            output_filename: str = "highlights.mp4") -> str:
        """
        把勾选的回合短视频拼接为高光视频，返回输出文件路径。
        :param clip_paths: 勾选的短视频路径列表(按播放顺序)
        :param output_filename: 输出文件名
        """
        from src.output.video_cutter import VideoCutter

        if not clip_paths:
            raise ValueError("没有可生成的片段")

        self._stage("合成高光视频")
        self._log(f"[Pipeline] 拼接 {len(clip_paths)} 个片段 -> {output_filename}")
        cutter = VideoCutter(self.video_path, self.output_dir)
        out_path = cutter.merge_clips(clip_paths, output_filename)
        self._log(f"[Pipeline] 高光视频已生成: {out_path}")
        return out_path

    def generate_kdenlive_project(self, clip_paths: List[str],
                                  bgm_path: str, project_name: str) -> str:
        """
        针对勾选的回合生成 KDEnLive 项目：
        写 CSV 清单到 csv/ 目录 -> 基于模板生成 scripts/<项目名>.kdenlive。
        :param clip_paths: 勾选的回合短视频路径列表(按播放顺序)
        :param bgm_path: BGM 音频文件路径
        :param project_name: 项目名(同时作为 CSV/.kdenlive 文件名)
        :return: 生成的 .kdenlive 文件路径
        """
        from src.kdenlive_generator.generate_csv import generate_csv
        from src.kdenlive_generator.kdenlive_generator import generate_project

        if not clip_paths:
            raise ValueError("没有可生成的片段")
        if not bgm_path or not os.path.isfile(bgm_path):
            raise FileNotFoundError(f"BGM 文件不存在: {bgm_path}")

        self._stage("生成 kdenlive 项目")
        self._log(f"[Pipeline] 为 {len(clip_paths)} 个回合生成 CSV 与 kdenlive 项目…")
        os.makedirs(self.csv_dir, exist_ok=True)
        os.makedirs(self.scripts_dir, exist_ok=True)

        csv_path = os.path.join(self.csv_dir, f"{project_name}.csv")
        kdenlive_path = os.path.join(self.scripts_dir, f"{project_name}.kdenlive")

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
