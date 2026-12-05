"""
===============================================================================
主窗口
===============================================================================
组装参数面板、回合列表、日志与进度条，并把耗时的视频分析放到后台线程执行。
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
from src.gui.worker import AnalyzeWorker


class MainWindow(QMainWindow):
    """程序主窗口。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("羽毛球视频剪辑助手")
        self.resize(1100, 720)
        self._worker = None

        central = QWidget()
        root = QVBoxLayout(central)

        # 参数面板
        self.param_panel = ParamPanel()
        root.addWidget(self.param_panel)

        # 回合列表(分析结果)
        self.rally_table = QTableWidget(0, 4)
        self.rally_table.setHorizontalHeaderLabels(["#", "开始(s)", "结束(s)", "评分"])
        self.rally_table.horizontalHeader().setStretchLastSection(True)
        self.rally_table.verticalHeader().setVisible(False)
        self.rally_table.setEditTriggers(QAbstractItemView.NoEditTriggers)

        # 日志
        self.log_panel = LogPanel()

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.rally_table)
        splitter.addWidget(self.log_panel)
        splitter.setSizes([480, 600])
        root.addWidget(splitter, 1)

        # 底部：状态 + 进度 + 操作按钮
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

    # ---------------- 事件处理 ----------------
    def _on_analyze(self):
        if self._worker and self._worker.isRunning():
            return

        params = self._collect_params()
        if params is None:
            return

        self.rally_table.setRowCount(0)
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
        self._set_running(False)
        self._fill_rally_table(rallies)
        self.status_label.setText(f"分析完成：{len(rallies)} 个回合")
        self.progress_bar.setValue(self.progress_bar.maximum())

    def _on_failed(self, message: str):
        self._set_running(False)
        self.status_label.setText("失败")
        QMessageBox.critical(self, "错误", message)

    def _set_running(self, running: bool):
        self.analyze_btn.setEnabled(not running)
        self.param_panel.setEnabled(not running)

    def _fill_rally_table(self, rallies):
        self.rally_table.setRowCount(len(rallies))
        for i, rally in enumerate(rallies):
            self.rally_table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.rally_table.setItem(i, 1, QTableWidgetItem(f"{rally.start_time:.2f}"))
            self.rally_table.setItem(i, 2, QTableWidgetItem(f"{rally.end_time:.2f}"))
            self.rally_table.setItem(i, 3, QTableWidgetItem(f"{rally.score:.2f}"))
