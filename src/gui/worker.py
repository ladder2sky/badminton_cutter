"""
===============================================================================
后台任务线程
===============================================================================
GUI 不可在 UI 线程执行耗时操作，这里用 QThread 承载「视频分析」等任务，
通过信号把日志 / 进度 / 阶段 / 结果回传到界面。

重量级依赖(engine_adapter → torch/ultralytics)在子线程内按需导入，
避免启动窗口时就加载模型框架。
===============================================================================
"""
import traceback

from PySide6.QtCore import QThread, Signal


class AnalyzeWorker(QThread):
    """执行视频分析(阶段一)，完成后返回回合列表与其对应的短视频路径。"""

    log = Signal(str)            # 日志行
    progress = Signal(int, int)  # (已处理帧数, 总帧数)
    stage = Signal(str)          # 当前阶段名
    finished_ok = Signal(object) # 分析完成，携带 {"rallies": [...], "clip_paths": [...]}
    failed = Signal(str)         # 出错，携带错误信息

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self.params = params
        self.pipeline = None  # 保留引擎实例，供后续「生成」阶段复用

    def run(self):
        try:
            # 与引擎同源的时间解析；在此处(子线程)导入，避免拖慢窗口启动
            from src.core.main import parse_time
            from src.core.engine_adapter import BadmintonPipeline
            from config.settings import Settings

            p = self.params
            # 应用界面调参：在构造引擎前写回 Settings 类属性，全局覆盖本次运行
            for key, value in (p.get("analyze_params") or {}).items():
                setattr(Settings, key, value)

            start_time = parse_time(p["start_time"]) if p["start_time"] else 0.0
            end_time = parse_time(p["end_time"]) if p["end_time"] else None
            max_frames = int(p["max_frames"]) if p["max_frames"] else None

            self.pipeline = BadmintonPipeline(
                p["video_path"], p["output_dir"],
                use_gpu=p["use_gpu"],
                start_time=start_time,
                end_time=end_time,
                camera_pos=p["camera_pos"],
                max_frames=max_frames,
                debug=p["debug"],
                log_callback=self.log.emit,
                progress_callback=self.progress.emit,
                stage_callback=self.stage.emit,
            )
            rallies = self.pipeline.analyze()
            self.finished_ok.emit({"rallies": rallies, "clip_paths": list(self.pipeline.clip_paths)})
        except Exception as exc:  # 兜底：任何异常都回传，避免线程静默崩溃
            self.log.emit(traceback.format_exc())
            self.failed.emit(str(exc))


class GenerationWorker(QThread):
    """执行「生成」(阶段二)：高光视频 / kdenlive 项目。"""

    log = Signal(str)            # 日志行
    stage = Signal(str)          # 当前阶段名
    finished_ok = Signal(dict)   # 生成完成，{名称: 输出路径}
    failed = Signal(str)         # 出错，携带错误信息

    def __init__(self, params: dict, parent=None):
        super().__init__(parent)
        self.params = params

    def run(self):
        try:
            from src.core.engine_adapter import BadmintonPipeline

            p = self.params
            # 仅用于路径解析与导出，构造很轻(引擎惰性加载)，无需重新加载模型
            pipe = BadmintonPipeline(
                p["video_path"], p["output_dir"],
                log_callback=self.log.emit,
                stage_callback=self.stage.emit,
            )

            results = {}
            if p.get("do_highlights"):
                results["highlights"] = pipe.generate_highlights(p["clip_paths"])
            if p.get("do_kdenlive"):
                results["kdenlive"] = pipe.generate_kdenlive_project(
                    p["clip_paths"], p["bgm_path"], p["project_name"])
            self.finished_ok.emit(results)
        except Exception as exc:  # 兜底：任何异常都回传，避免线程静默崩溃
            self.log.emit(traceback.format_exc())
            self.failed.emit(str(exc))
