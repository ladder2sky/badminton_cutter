"""
===============================================================================
参数面板
===============================================================================
收集视频分析所需的输入：视频文件、输出目录、处理区间、机位与运行选项，
并提供「回合分析参数」「高级配置」两个可折叠分组用于运行时调参。

- 参数默认值统一从 config.settings.Settings 读取，保证与配置文件单一来源；
- 「恢复默认参数」把这些值重置回 Settings 中的默认值；
- 面板状态(输入项 + 参数)可持久化到 gui_params.json，下次启动自动加载。

只负责界面与取值，不含业务逻辑。
===============================================================================
"""
import json
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget, QFormLayout, QVBoxLayout, QHBoxLayout, QLineEdit,
                               QPushButton, QCheckBox, QComboBox, QFileDialog, QToolButton,
                               QSpinBox, QDoubleSpinBox, QLabel)

from config.paths import writable_dir
from config.settings import Settings

VIDEO_FILTER = "视频文件 (*.mp4 *.mov *.mkv *.avi *.flv);;所有文件 (*.*)"
TIME_HINT = ("支持格式：42（秒）、15:19（分:秒）或 1:02:13（时:分:秒）。"
             "结束时间留空表示处理到视频结尾。")

# 面板状态持久化位置：开发环境=仓库根，打包后=%LOCALAPPDATA%/BadmintonCutter
PARAMS_FILE = os.path.join(writable_dir(), "gui_params.json")

# 可调参数定义：(Settings 属性名, 标签, 类型, 最小值, 最大值, 步长, 说明)
# 默认值统一从 Settings 读取，避免与 config/settings.py 脱节。
PARAM_GROUPS = [
    ("回合分析参数", False, [
        ("V3_PLAYER_COUNT_THRESHOLD", "静止球员数量阈值", "int", 0, 6, 1,
         "达到该数量的静止球员即视为已就位（重要参数）"),
        ("V3_VISUAL_QUALITY_THRESHOLD", "视觉质量阈值", "float", 0.0, 1.0, 0.01,
         "回合内平均球置信度低于此值则丢弃（重要参数）"),
        ("V3_VISUAL_PRESENCE_THRESHOLD", "视觉存在率阈值", "float", 0.0, 1.0, 0.01,
         "回合内有效球帧占比低于此值则丢弃（重要参数）"),
        ("V3_MIN_RALLY_DURATION", "最小回合时长(秒)", "float", 1.0, 30.0, 0.5,
         "短于此时长的回合作废"),
        ("V3_STILL_THRESHOLD_SECONDS", "球员静止判定(秒)", "float", 0.1, 5.0, 0.1,
         "球员静止超过该时长视为就位"),
        ("V3_LOOK_AHEAD_SECONDS", "死球观察期(秒)", "float", 0.5, 10.0, 0.5,
         "向后观察判断球是否丢失"),
        ("BALL_SPEED_THRESHOLD", "起球速度阈值", "float", 0.0, 100.0, 1.0,
         "球速超过该值判定为起球，触发回合开始"),
    ]),
    ("高级配置", True, [
        ("DETECTION_CONFIDENCE_THRESHOLD", "球检测置信度", "float", 0.0, 1.0, 0.01,
         "单帧球检测门限，改动需谨慎"),
        ("PLAYER_DETECTION_CONFIDENCE_THRESHOLD", "球员检测置信度", "float", 0.0, 1.0, 0.01,
         "YOLO 球员检测门限"),
        ("MODEL_INPUT_WIDTH", "模型输入宽度", "int", 64, 1920, 1,
         "TrackNetV3 输入宽度，需与权重匹配"),
        ("MODEL_INPUT_HEIGHT", "模型输入高度", "int", 64, 1080, 1,
         "TrackNetV3 输入高度，需与权重匹配"),
        ("TRACKNETV3_INPUT_FRAMES", "输入帧数", "int", 3, 15, 1, "滑动窗口帧数"),
        ("TRACKNETV3_IN_DIM", "输入通道数", "int", 9, 45, 1, "等于 输入帧数 × 3"),
        ("TRACKNETV3_OUT_DIM", "输出维度", "int", 1, 32, 1, "网络输出特征维度"),
    ]),
]


class CollapsibleGroup(QWidget):
    """可折叠分组：点击标题栏展开或收起内容。"""

    def __init__(self, title, collapsed=False, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(2)

        self.toggle = QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(not collapsed)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.RightArrow if collapsed else Qt.DownArrow)
        outer.addWidget(self.toggle)

        self.content = QWidget()
        self.body = QFormLayout(self.content)
        self.body.setContentsMargins(16, 0, 0, 0)
        self.content.setVisible(not collapsed)
        outer.addWidget(self.content)

        self.toggle.toggled.connect(self._on_toggle)

    def _on_toggle(self, checked):
        self.toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self.content.setVisible(checked)


class ParamPanel(QWidget):
    """参数输入 + 可调参数面板。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._output_auto = True   # 输出目录是否仍为「随视频自动生成」状态
        self._spins = {}           # Settings 属性名 -> QSpinBox/QDoubleSpinBox

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        form = QFormLayout()

        # 视频文件
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("选择原始视频文件…")
        video_btn = QPushButton("浏览…")
        video_btn.clicked.connect(self._browse_video)
        video_row = QHBoxLayout()
        video_row.addWidget(self.video_edit)
        video_row.addWidget(video_btn)
        form.addRow("视频文件", video_row)

        # 输出目录（默认填完整路径，可浏览修改）
        self.output_edit = QLineEdit()
        self.output_edit.setPlaceholderText("输出文件夹（默认：<输出根>/<视频名>）")
        self.output_edit.textEdited.connect(lambda _: self._mark_output_manual())
        output_btn = QPushButton("浏览…")
        output_btn.clicked.connect(self._browse_output)
        output_row = QHBoxLayout()
        output_row.addWidget(self.output_edit)
        output_row.addWidget(output_btn)
        form.addRow("输出目录", output_row)

        # 处理区间（给出格式提示）
        self.start_edit = QLineEdit("0")
        self.start_edit.setPlaceholderText("如 42 / 15:19 / 1:02:13")
        self.start_edit.setToolTip(TIME_HINT)
        self.end_edit = QLineEdit()
        self.end_edit.setPlaceholderText("留空表示到视频结尾")
        self.end_edit.setToolTip(TIME_HINT)
        form.addRow("起始时间", self.start_edit)
        form.addRow("结束时间", self.end_edit)
        time_hint = QLabel(TIME_HINT)
        time_hint.setWordWrap(True)
        form.addRow("", time_hint)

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

        root.addLayout(form)

        # 可调参数（折叠分组）
        for title, collapsed, specs in PARAM_GROUPS:
            box = CollapsibleGroup(title, collapsed=collapsed)
            for key, label, kind, lo, hi, step, tip in specs:
                spin = self._make_spin(kind, lo, hi, step)
                spin.setValue(getattr(Settings, key))
                spin.setToolTip(f"{tip}\n默认值：{getattr(Settings, key)}    可调范围：{lo} ~ {hi}")
                self._spins[key] = spin
                box.body.addRow(label, spin)
            root.addWidget(box)

        # 恢复默认参数
        reset_row = QHBoxLayout()
        reset_row.addStretch(1)
        self.reset_btn = QPushButton("恢复默认参数")
        self.reset_btn.setToolTip("把上方所有可调参数重置回 config/settings.py 中的默认值")
        self.reset_btn.clicked.connect(self.reset_defaults)
        reset_row.addWidget(self.reset_btn)
        root.addLayout(reset_row)

    @staticmethod
    def _make_spin(kind, lo, hi, step):
        if kind == "int":
            spin = QSpinBox()
            spin.setRange(int(lo), int(hi))
            spin.setSingleStep(int(step))
        else:
            spin = QDoubleSpinBox()
            spin.setRange(float(lo), float(hi))
            spin.setSingleStep(float(step))
            spin.setDecimals(2)
        return spin

    # ---------------- 输出目录联动 ----------------
    def _mark_output_manual(self):
        self._output_auto = False

    def _set_default_output(self, video_path):
        stem = os.path.splitext(os.path.basename(video_path))[0]
        self.output_edit.setText(os.path.join(writable_dir("output"), stem))
        self._output_auto = True

    def _browse_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频文件", "", VIDEO_FILTER)
        if path:
            self.video_edit.setText(path)
            if self._output_auto:
                self._set_default_output(path)

    def _browse_output(self):
        start_dir = self.output_edit.text().strip() or writable_dir("output")
        path = QFileDialog.getExistingDirectory(self, "选择输出文件夹", start_dir)
        if path:
            self.output_edit.setText(path)
            self._output_auto = False

    # ---------------- 参数默认值 ----------------
    def reset_defaults(self):
        """把可调参数重置回 config/settings.py 的默认值。"""
        for key, spin in self._spins.items():
            spin.setValue(getattr(Settings, key))

    # ---------------- 取值 ----------------
    def get_values(self) -> dict:
        """返回原始取值；类型转换与校验由上层负责。"""
        return {
            "video_path": self.video_edit.text().strip(),
            "output_dir": self.output_edit.text().strip(),
            "start_time": self.start_edit.text().strip(),
            "end_time": self.end_edit.text().strip(),
            "camera_pos": self.camera_combo.currentText(),
            "max_frames": self.max_frames_edit.text().strip(),
            "use_gpu": self.gpu_check.isChecked(),
            "debug": self.debug_check.isChecked(),
            "analyze_params": {key: spin.value() for key, spin in self._spins.items()},
        }

    # ---------------- 持久化 ----------------
    def to_state(self) -> dict:
        state = self.get_values()
        state["params"] = state.pop("analyze_params")
        return state

    def apply_state(self, state: dict):
        self.video_edit.setText(state.get("video_path", "") or "")
        output_dir = state.get("output_dir", "") or ""
        self.output_edit.setText(output_dir)
        self._output_auto = not output_dir
        self.start_edit.setText(state.get("start_time", "") or "0")
        self.end_edit.setText(state.get("end_time", "") or "")
        camera = state.get("camera_pos", "center")
        idx = self.camera_combo.findText(camera)
        self.camera_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.max_frames_edit.setText(state.get("max_frames", "") or "")
        self.gpu_check.setChecked(bool(state.get("use_gpu", True)))
        self.debug_check.setChecked(bool(state.get("debug", False)))

        for key, value in (state.get("params") or {}).items():
            spin = self._spins.get(key)
            if spin is None:
                continue
            try:
                spin.setValue(int(value) if isinstance(spin, QSpinBox) else float(value))
            except (TypeError, ValueError):
                continue

    def save_state(self):
        try:
            with open(PARAMS_FILE, "w", encoding="utf-8") as f:
                json.dump(self.to_state(), f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def load_state(self):
        if not os.path.isfile(PARAMS_FILE):
            return
        try:
            with open(PARAMS_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, ValueError):
            return
        if isinstance(state, dict):
            self.apply_state(state)
