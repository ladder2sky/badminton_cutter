"""
===============================================================================
参数面板
===============================================================================
收集视频分析所需的输入：视频文件、输出名称、处理区间、机位与运行选项。
只负责界面与取值，不含业务逻辑。
===============================================================================
"""
from PySide6.QtWidgets import (QWidget, QFormLayout, QLineEdit, QPushButton, QCheckBox,
                               QComboBox, QHBoxLayout, QFileDialog)


class ParamPanel(QWidget):
    """参数输入面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)

        # 视频文件
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("选择原始视频文件…")
        browse_btn = QPushButton("浏览…")
        browse_btn.clicked.connect(self._browse_video)
        video_row = QHBoxLayout()
        video_row.addWidget(self.video_edit)
        video_row.addWidget(browse_btn)
        form.addRow("视频文件", video_row)

        # 输出名称
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("输出子目录名，留空则取视频文件名")
        form.addRow("输出名称", self.output_edit)

        # 处理区间
        self.start_edit = QLineEdit("0")
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("留空表示到视频结尾")
        form.addRow("起始时间", self.start_edit)
        form.addRow("结束时间", self.end_edit)

        # 机位
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(["center", "left", "right"])
        form.addRow("机位", self.camera_combo)

        # 最大帧数（快速验证用）
        self.max_frames_edit = QLineEdit()
        self.max_frames_edit.setPlaceholderText("留空表示处理全部")
        form.addRow("最大帧数", self.max_frames_edit)

        # 运行选项
        self.gpu_check = QCheckBox("启用 GPU")
        self.gpu_check.setChecked(True)
        self.debug_check = QCheckBox("调试模式")
        opts_row = QHBoxLayout()
        opts_row.addWidget(self.gpu_check)
        opts_row.addWidget(self.debug_check)
        opts_row.addStretch(1)
        form.addRow("选项", opts_row)

    def _browse_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.mov *.mkv *.avi *.flv);;所有文件 (*.*)")
        if path:
            self.video_edit.setText(path)

    def get_values(self) -> dict:
        """返回原始取值(字符串/布尔)，类型转换与校验由上层负责。"""
        return {
            "video_path": self.video_edit.text().strip(),
            "output_name": self.output_edit.text().strip(),
            "start_time": self.start_edit.text().strip(),
            "end_time": self.end_edit.text().strip(),
            "camera_pos": self.camera_combo.currentText(),
            "max_frames": self.max_frames_edit.text().strip(),
            "use_gpu": self.gpu_check.isChecked(),
            "debug": self.debug_check.isChecked(),
        }
