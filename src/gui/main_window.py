"""
===============================================================================
主窗口
===============================================================================
组装参数面板、片段清单、生成控制、日志与进度条，并把耗时的分析与生成放到
后台线程执行。

工作流：
  第一步：填参数 -> 点「生成回合视频」-> 分析视频并把每个回合剪成短视频，
         自动填充到下方片段清单。
  第二步（可独立使用）：在片段清单中勾选/排序/试看 -> 勾选要生成的产物
         （高光视频 / kdenlive 项目）-> 点「开始生成」。
===============================================================================
"""
import json
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                               QPushButton, QProgressBar, QLabel, QMessageBox,
                               QCheckBox, QComboBox, QFileDialog)

from config.paths import writable_dir
from src.gui.widgets.param_panel import ParamPanel, PARAMS_FILE
from src.gui.widgets.log_panel import LogPanel
from src.gui.widgets.clip_list_panel import ClipListPanel
from src.gui.worker import AnalyzeWorker, GenerationWorker

AUDIO_EXTS = (".mp3", ".wav", ".m4a", ".aac", ".flac")
AUDIO_FILTER = "音频文件 (*.mp3 *.wav *.m4a *.aac *.flac);;所有文件 (*.*)"


class MainWindow(QMainWindow):
    """程序主窗口。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("羽毛球视频剪辑助手")
        self.resize(1100, 780)
        self._worker = None
        self._gen_worker = None
        self._rallies = []
        self._clip_paths = []

        central = QWidget()
        root = QVBoxLayout(central)

        # ---------- 第一步：参数面板 ----------
        self.param_panel = ParamPanel()
        root.addWidget(self.param_panel)

        # ---------- 第一步按钮：生成回合视频（位于参数区与清单区之间） ----------
        analyze_row = QHBoxLayout()
        analyze_row.addStretch(1)
        self.analyze_btn = QPushButton("生成回合视频")
        self.analyze_btn.setToolTip("分析视频并把每个回合剪成短视频，自动填充到下方清单")
        self.analyze_btn.clicked.connect(self._on_analyze)
        analyze_row.addWidget(self.analyze_btn)
        root.addLayout(analyze_row)

        # ---------- 第二步：片段清单 ----------
        self.clip_panel = ClipListPanel()
        root.addWidget(self.clip_panel, 3)

        # ---------- 生成控制行 ----------
        gen_row = QHBoxLayout()
        self.highlights_check = QCheckBox("生成高光视频")
        self.highlights_check.setToolTip("把勾选的片段按顺序拼接为 highlights.mp4（使用原始音频）")
        self.kdenlive_check = QCheckBox("生成 kdenlive 项目")
        self.kdenlive_check.setToolTip("为勾选片段生成 csv/ 与 scripts/<项目名>.kdenlive")
        self.kdenlive_check.toggled.connect(self._on_kdenlive_toggled)

        # BGM 选择（仅在勾选 kdenlive 时显示）：下拉框列出内置 BGM，省略号按钮浏览其他文件
        self.bgm_label = QLabel("BGM")
        self.bgm_combo = QComboBox()
        self.bgm_combo.setMinimumWidth(220)
        self.bgm_combo.addItem("（请选择或浏览 BGM）", "")
        bgm_btn = QPushButton("…")
        bgm_btn.setFixedWidth(30)
        bgm_btn.setToolTip("浏览其他 BGM 音频文件")
        bgm_btn.clicked.connect(self._browse_bgm)
        self.bgm_btn = bgm_btn

        self.start_gen_btn = QPushButton("开始生成")
        self.start_gen_btn.clicked.connect(self._on_generate)

        gen_row.addWidget(self.highlights_check)
        gen_row.addWidget(self.kdenlive_check)
        gen_row.addWidget(self.bgm_label)
        gen_row.addWidget(self.bgm_combo)
        gen_row.addWidget(bgm_btn)
        gen_row.addStretch(1)
        gen_row.addWidget(self.start_gen_btn)
        root.addLayout(gen_row)

        self._set_bgm_visible(False)
        # 勾选框始终可点；仅「开始生成」按钮依据是否有片段来启用
        self.highlights_check.setEnabled(True)
        self.kdenlive_check.setEnabled(True)
        self._update_start_btn_enabled()

        # ---------- 日志 ----------
        self.log_panel = LogPanel()
        root.addWidget(self.log_panel, 2)

        # ---------- 底部：状态 + 进度 ----------
        bottom = QHBoxLayout()
        self.status_label = QLabel("就绪")
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        bottom.addWidget(self.status_label)
        bottom.addWidget(self.progress_bar, 1)
        root.addLayout(bottom)

        self.setCentralWidget(central)
        self.statusBar().showMessage("就绪")

        # 恢复持久化状态（参数 + 片段清单）
        self._load_state()
        self._refresh_bgm_list()
        # 加载持久化片段后刷新生成按钮状态
        self._update_start_btn_enabled()

    # ---------------- 第一步：分析并生成回合短视频 ----------------
    def _on_analyze(self):
        if self._worker and self._worker.isRunning():
            return

        params = self._collect_params()
        if params is None:
            return

        self._rallies = []
        self._clip_paths = []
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
        if not values["output_dir"]:
            stem = os.path.splitext(os.path.basename(values["video_path"]))[0]
            values["output_dir"] = os.path.join(writable_dir("output"), stem)

        return values

    def _on_progress(self, current: int, total: int):
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(current)

    def _on_stage(self, name: str):
        self.status_label.setText(name)
        self.statusBar().showMessage(f"阶段：{name}")

    def _on_analyze_done(self, result):
        self._rallies = list(result.get("rallies", []))
        self._clip_paths = [p for p in result.get("clip_paths", []) if p]
        # 先清空再填充（用户确认的行为），再恢复界面（使生成按钮依据填充后的清单启用）
        if self._clip_paths:
            self.clip_panel.set_clips(self._clip_paths)
        self._set_running(False)
        self.status_label.setText(f"分析完成：{len(self._rallies)} 个回合")
        self.progress_bar.setValue(self.progress_bar.maximum())

    # ---------------- 第二步：生成高光 / kdenlive ----------------
    def _on_kdenlive_toggled(self, checked: bool):
        self._set_bgm_visible(checked)
        if checked:
            self._refresh_bgm_list()

    def _set_bgm_visible(self, visible: bool):
        self.bgm_label.setVisible(visible)
        self.bgm_combo.setVisible(visible)
        self.bgm_btn.setVisible(visible)

    def _refresh_bgm_list(self):
        """同时扫描可写目录与内置资源目录的 BGM。"""
        from config.paths import resource_path, writable_dir as _wd
        search_dirs = [_wd("output", "bgm"), resource_path("output", "bgm")]
        current = self.bgm_combo.currentData()
        self.bgm_combo.clear()
        self.bgm_combo.addItem("（请选择或浏览 BGM）", "")
        seen = set()
        for d in search_dirs:
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                path = os.path.abspath(os.path.join(d, name))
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

    def _bgm_path(self) -> str:
        return self.bgm_combo.currentData() or ""

    def _on_generate(self):
        if self._gen_worker and self._gen_worker.isRunning():
            return

        do_highlights = self.highlights_check.isChecked()
        do_kdenlive = self.kdenlive_check.isChecked()
        if not do_highlights and not do_kdenlive:
            QMessageBox.warning(self, "提示", "请至少勾选一个生成项（高光视频 / kdenlive 项目）。")
            return

        clip_paths = self.clip_panel.get_selected_clips()
        if not clip_paths:
            QMessageBox.warning(self, "提示", "请至少勾选一个片段。")
            return

        bgm_path = self._bgm_path() if do_kdenlive else ""
        if do_kdenlive and not bgm_path:
            QMessageBox.warning(self, "提示", "生成 kdenlive 项目需要先选择 BGM。")
            return

        params = self.param_panel.get_values()
        output_dir = params["output_dir"] or os.path.join(
            writable_dir("output"),
            os.path.splitext(os.path.basename(params["video_path"]))[0])
        project_name = os.path.basename(os.path.normpath(output_dir))

        self.log_panel.clear()
        self.progress_bar.setRange(0, 0)  # 忙碌指示
        self._set_running(True)
        self.status_label.setText("生成中…")

        gen_params = {
            "video_path": params["video_path"],
            "output_dir": output_dir,
            "clip_paths": clip_paths,
            "do_highlights": do_highlights,
            "do_kdenlive": do_kdenlive,
            "bgm_path": bgm_path,
            "project_name": project_name,
        }
        self._gen_worker = GenerationWorker(gen_params)
        self._gen_worker.log.connect(self.log_panel.append_log)
        self._gen_worker.stage.connect(self._on_stage)
        self._gen_worker.finished_ok.connect(self._on_generate_done)
        self._gen_worker.failed.connect(self._on_failed)
        self._gen_worker.start()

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
        self.clip_panel.setEnabled(not running)
        # 勾选框在运行期间也禁用，避免中途改动
        self.highlights_check.setEnabled(not running)
        self.kdenlive_check.setEnabled(not running)
        if not running:
            self._update_start_btn_enabled()
        else:
            self.start_gen_btn.setEnabled(False)

    def _update_start_btn_enabled(self):
        """开始生成按钮：清单非空时启用。"""
        self.start_gen_btn.setEnabled(self.clip_panel.clip_count() > 0)

    # ---------------- 持久化：参数 + 片段清单一起存 ----------------
    def _load_state(self):
        if not os.path.isfile(PARAMS_FILE):
            return
        try:
            with open(PARAMS_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
        except (OSError, ValueError):
            return
        if not isinstance(state, dict):
            return
        self.param_panel.apply_state(state)
        self.clip_panel.apply_state(state.get("clip_list", []))
        if state.get("do_highlights"):
            self.highlights_check.setChecked(True)
        if state.get("do_kdenlive"):
            self.kdenlive_check.setChecked(True)

    def _save_state(self):
        state = self.param_panel.to_state()
        state["clip_list"] = self.clip_panel.to_state()
        state["do_highlights"] = self.highlights_check.isChecked()
        state["do_kdenlive"] = self.kdenlive_check.isChecked()
        try:
            with open(PARAMS_FILE, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
        except OSError:
            pass

    def closeEvent(self, event):
        self._save_state()
        super().closeEvent(event)
