"""
===============================================================================
导出面板
===============================================================================
阶段二的导出操作：选择 BGM，并触发「生成高光视频」/「生成 kdenlive 项目」。
只负责界面与取值，实际生成由主窗口交给后台线程完成。
===============================================================================
"""
import os

from PySide6.QtWidgets import (QWidget, QHBoxLayout, QComboBox, QPushButton,
                               QFileDialog, QLabel)

from config.paths import resource_path, writable_dir

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".aac", ".flac")
AUDIO_FILTER = "音频文件 (*.mp3 *.wav *.m4a *.aac *.flac);;所有文件 (*.*)"


class ExportPanel(QWidget):
    """BGM 选择 + 生成按钮。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)

        row.addWidget(QLabel("BGM"))
        self.bgm_combo = QComboBox()
        self.bgm_combo.setMinimumWidth(220)
        row.addWidget(self.bgm_combo)

        browse_btn = QPushButton("浏览…")
        browse_btn.clicked.connect(self._browse_bgm)
        row.addWidget(browse_btn)

        row.addStretch(1)

        self.highlights_btn = QPushButton("生成高光视频")
        self.kdenlive_btn = QPushButton("生成 kdenlive 项目")
        row.addWidget(self.highlights_btn)
        row.addWidget(self.kdenlive_btn)

        self.refresh_bgm_list()

    def refresh_bgm_list(self):
        """加载可选 BGM(保留用户此前的手动选择)。

        同时扫描可写目录与只读资源目录：开发环境两者同为仓库 output/bgm，
        打包后前者为 %LOCALAPPDATA%\\BadmintonCutter\\output\\bgm、后者为程序内置 BGM。
        """
        search_dirs = [writable_dir("output", "bgm"), resource_path("output", "bgm")]
        current = self.bgm_combo.currentData()

        self.bgm_combo.clear()
        self.bgm_combo.addItem("（请选择或浏览 BGM）", "")
        seen = set()
        for bgm_dir in search_dirs:
            if not os.path.isdir(bgm_dir):
                continue
            for name in sorted(os.listdir(bgm_dir)):
                path = os.path.abspath(os.path.join(bgm_dir, name))
                if name.lower().endswith(AUDIO_EXTS) and path not in seen:
                    seen.add(path)
                    self.bgm_combo.addItem(name, path)

        if current:
            idx = self.bgm_combo.findData(current)
            if idx >= 0:
                self.bgm_combo.setCurrentIndex(idx)

    def _browse_bgm(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择 BGM 音频", "", AUDIO_FILTER)
        if path:
            idx = self.bgm_combo.findData(path)
            if idx < 0:
                self.bgm_combo.addItem(os.path.basename(path), path)
                idx = self.bgm_combo.count() - 1
            self.bgm_combo.setCurrentIndex(idx)

    def bgm_path(self) -> str:
        """返回当前选中的 BGM 绝对路径，未选择时为空串。"""
        return self.bgm_combo.currentData() or ""
