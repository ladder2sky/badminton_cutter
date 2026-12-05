"""
===============================================================================
日志面板
===============================================================================
只读文本区，滚动显示引擎日志。
===============================================================================
"""
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QPlainTextEdit


class LogPanel(QPlainTextEdit):
    """只读日志显示区。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(5000)  # 限制行数，避免长时间运行内存膨胀
        font = QFont("Consolas")
        font.setStyleHint(QFont.Monospace)
        self.setFont(font)

    def append_log(self, text: str):
        self.appendPlainText(text)
