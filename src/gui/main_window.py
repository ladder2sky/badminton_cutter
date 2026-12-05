"""
===============================================================================
主窗口
===============================================================================
组装参数面板、回合列表、导出面板、日志与进度条，并把耗时的分析与生成放到
后台线程执行。
===============================================================================
"""
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QPushButton, QProgressBar, QLabel, QMessageBox,
                               QSplitter, QTableWidget, QTableWidgetItem)
from PySide6.QtWidgets import QAbstractItemView

from src.gui.widgets.param_panel import ParamPanel
from src.gui.widgets.log_panel import LogPanel
from src.gui.widgets.export_panel import ExportPanel
from src.gui.worker import AnalyzeWorker, GenerationWorker


class MainWindow(QMainWindow):
    """程序主窗口。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("羽毛球视频剪辑助手")
        self.resize(1100, 760)
        self._worker = None
        self._gen_worker = None
        self._rallies = []

        central = QWidget()
        root = QVBoxLayout(central)

        # 参数面板
        self.param_panel = ParamPanel()
        root.addWidget(self.param_panel)

        # 回合选择工具条
        sel_row = QHBoxLayout()
        sel_row.addWidget(QLabel("回合选择"))
        self.select_all_btn = QPushButton("全选")
        self.select_none_btn = QPushButton("全不选")
        self.select_all_btn.clicked.connect(lambda: self._set_all_checked(True))
        self.select_none_btn.clicked.connect(lambda: self._set_all_checked(False))
        sel_row.addWidget(self.select_all_btn)
        sel_row.addWidget(self.select_none_btn)
        sel_row.addStretch(1)
        root.addLayout(sel_row)

        # 回合列表(分析结果)，第2列为勾选框
        self.rally_table = QTableWidget(0, 5)
        self.rally_table.setHorizontalHeaderLabels(["#", "选择", "开始(s)", "结束(s)", "评分"])
        self.rally_table.horizontalHeader().setStretchLastSection(True)
        self.rally_table.verticalHeader().setVisible(False)
        self.rally_table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        # 日志
        self.log_panel = LogPanel()

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.rally_table)
        splitter.addWidget(self.log_panel)
        splitter.setSizes([520, 560])
        root.addWidget(splitter, 1)

        # 导出面板(BGM + 生成按钮)
        self.export_panel = ExportPanel()
        self.export_panel.highlights_btn.clicked.connect(lambda: self._on_generate(True, False))
        self.export_panel.kdenlive_btn.clicked.connect(lambda: self._on_generate(False, True))
        root.addWidget(self.export_panel)
        self._set_generate_enabled(False)

        # 底部：状态 + 进度 + 分析按钮
        bottom = QHBoxLayout()
        self.status_label = QLabel("就绪")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.analyze_btn = QPushButton("开始分析")
        self.analyze_btn.clicked.connect(self._on_analyze)
        bottom.addWidget(self.status_label)
        bottom.addWidget(self.progress_bar, 1)
        bottom.addWidget(self.analyze_btn)
        root.addLayout(bottom)

        self.setCentralWidget(central)
        self.statusBar().showMessage("就绪")

    # ---------------- 阶段一：分析 ----------------
    def _on_analyze(self):
        if self._worker and self._worker.isRunning():
            return

        params = self._collect_params()
        if params is None:
            return

        self.rally_table.setRowCount(0)
        self._rallies = []
        self._set_generate_enabled(False)
        self.log_panel.clear()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._set_running(True)

        self._worker = AnalyzeWorker(params)
        self._worker.log.connect(self.log_panel.append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.stage.connect(self._on_stage)
        self._worker.finished_ok.connect(self._on_analyze_done)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _collect_params(self):
        values = self.param_panel.get_values()

        if not values["video_path"]:
            QMessageBox.warning(self, "提示", "请先选择视频文件。")
            return None
        if not os.path.exists(values["video_path"]):
            QMessageBox.warning(self, "提示", "视频文件不存在。")
            return None
        if not values["output_name"]:
            values["output_name"] = os.path.splitext(os.path.basename(values["video_path"]))[0]

        return values

    def _on_progress(self, current: int, total: int):
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(current)

    def _on_stage(self, name: str):
        self.status_label.setText(name)
        self.statusBar().showMessage(f"阶段：{name}")

    def _on_analyze_done(self, rallies):
        self._rallies = list(rallies)
        self._set_running(False)
        self._fill_rally_table(rallies)
        self.status_label.setText(f"分析完成：{len(rallies)} 个回合")
        self.progress_bar.setValue(self.progress_bar.maximum())

    # ---------------- 阶段二：生成 ----------------
    def _on_generate(self, do_highlights: bool, do_kdenlive: bool):
        if self._gen_worker and self._gen_worker.isRunning():
            return

        segments = self._collect_selected_segments()
        if not segments:
            QMessageBox.warning(self, "提示", "请至少勾选一个回合。")
            return

        bgm_path = self.export_panel.bgm_path() if do_kdenlive else ""
        if do_kdenlive and not bgm_path:
            QMessageBox.warning(self, "提示", "生成 kdenlive 项目需要先选择 BGM。")
            return

        params = self.param_panel.get_values()
        output_name = params["output_name"] or os.path.splitext(os.path.basename(params["video_path"]))[0]

        self.log_panel.clear()
        self.progress_bar.setRange(0, 0)  # 忙碌指示
        self._set_running(True)
        self.status_label.setText("生成中…")

        gen_params = {
            "video_path": params["video_path"],
            "output_name": output_name,
            "segments": segments,
            "do_highlights": do_highlights,
            "do_kdenlive": do_kdenlive,
            "bgm_path": bgm_path,
            "project_name": output_name,
        }
        self._gen_worker = GenerationWorker(gen_params)
        self._gen_worker.log.connect(self.log_panel.append_log)
        self._gen_worker.stage.connect(self._on_stage)
        self._gen_worker.finished_ok.connect(self._on_generate_done)
        self._gen_worker.failed.connect(self._on_failed)
        self._gen_worker.start()

    def _collect_selected_segments(self):
        segments = []
        for i, rally in enumerate(self._rallies):
            item = self.rally_table.item(i, 1)
            if item is not None and item.checkState() == Qt.Checked:
                segments.append((rally.start_time, rally.end_time))
        return segments

    def _set_all_checked(self, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.rally_table.rowCount()):
            item = self.rally_table.item(i, 1)
            if item is not None:
                item.setCheckState(state)

    def _on_generate_done(self, results):
        self._set_running(False)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.status_label.setText("生成完成")
        lines = []
        if "highlights" in results:
            lines.append(f"高光视频：{results['highlights']}")
        if "kdenlive" in results:
            lines.append(f"kdenlive 项目：{results['kdenlive']}")
        QMessageBox.information(self, "完成", "生成完成：\n" + "\n".join(lines))

    # ---------------- 公共状态 ----------------
    def _on_failed(self, message: str):
        self._set_running(False)
        self.progress_bar.setRange(0, 100)
        self.status_label.setText("失败")
        QMessageBox.critical(self, "错误", message)

    def _set_running(self, running: bool):
        self.analyze_btn.setEnabled(not running)
        self.param_panel.setEnabled(not running)
        self.export_panel.setEnabled(not running)
        if not running:
            self._set_generate_enabled(bool(self._rallies))

    def _set_generate_enabled(self, enabled: bool):
        self.export_panel.highlights_btn.setEnabled(enabled)
        self.export_panel.kdenlive_btn.setEnabled(enabled)

    def _fill_rally_table(self, rallies):
        self.rally_table.setRowCount(len(rallies))
        for i, rally in enumerate(rallies):
            self.rally_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))

            check_item = QTableWidgetItem()
            check_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
            check_item.setCheckState(Qt.Checked)
            self.rally_table.setItem(i, 1, check_item)

            self.rally_table.setItem(i, 2, QTableWidgetItem(f"{rally.start_time:.2f}"))
            self.rally_table.setItem(i, 3, QTableWidgetItem(f"{rally.end_time:.2f}"))
            self.rally_table.setItem(i, 4, QTableWidgetItem(f"{rally.score:.2f}"))
