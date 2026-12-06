"""
===============================================================================
片段清单面板
===============================================================================
第二步的核心界面：管理用于生成高光视频 / kdenlive 项目的回合短视频清单。

功能：
- 批量添加（选文件夹，按文件名升序追加所有 mp4）
- 添加单个文件
- 清空（不删除磁盘文件）
- 全选
- 上移 / 下移（调整播放顺序）
- 按文件名排序（一键回到默认顺序）
- 试看（调用系统默认播放器）
- 拖拽：从资源管理器拖入 mp4 即追加
- 持久化：清单顺序与勾选状态可保存/恢复

列：勾选 | 序号 | 文件名 | 时长(s)

该面板不依赖第一步的分析结果，可以独立使用。
===============================================================================
"""
import os
import subprocess

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
                               QLabel, QTableWidget, QTableWidgetItem,
                               QAbstractItemView, QHeaderView, QFileDialog,
                               QMessageBox)

from src.utils.process_utils import run_hidden

VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi", ".flv", ".m4v")


def _probe_duration(path: str) -> float:
    """用 ffprobe 读取视频时长(秒)；失败返回 0.0。"""
    try:
        result = run_hidden(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
        return float(result.stdout.decode("utf-8", errors="ignore").strip() or "0")
    except (subprocess.SubprocessError, ValueError, OSError):
        return 0.0


class ClipListPanel(QWidget):
    """回合短视频清单：可增删、排序、试看、拖拽。"""

    COL_CHECK = 0
    COL_INDEX = 1
    COL_NAME = 2
    COL_DURATION = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self._clips: list[str] = []   # 与表格行一一对应的绝对路径

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        # 工具条
        toolbar = QHBoxLayout()
        self.add_folder_btn = QPushButton("批量添加")
        self.add_folder_btn.setToolTip("选择一个文件夹，把其中所有视频按文件名升序加入清单")
        self.add_folder_btn.clicked.connect(self._on_add_folder)

        self.add_file_btn = QPushButton("添加单个")
        self.add_file_btn.setToolTip("选择一个或多个视频文件加入清单")
        self.add_file_btn.clicked.connect(self._on_add_files)

        self.clear_btn = QPushButton("清空")
        self.clear_btn.setToolTip("清空清单（不删除磁盘文件）")
        self.clear_btn.clicked.connect(self._on_clear)

        self.select_all_btn = QPushButton("全选")
        self.select_all_btn.clicked.connect(lambda: self._set_all_checked(True))

        self.deselect_all_btn = QPushButton("全不选")
        self.deselect_all_btn.setToolTip("取消所有片段的勾选")
        self.deselect_all_btn.clicked.connect(lambda: self._set_all_checked(False))

        self.up_btn = QPushButton("上移")
        self.up_btn.setToolTip("把选中行上移")
        self.up_btn.clicked.connect(self._on_move_up)

        self.down_btn = QPushButton("下移")
        self.down_btn.setToolTip("把选中行下移")
        self.down_btn.clicked.connect(self._on_move_down)

        self.sort_btn = QPushButton("按文件名排序")
        self.sort_btn.setToolTip("按文件名升序排列（默认顺序）")
        self.sort_btn.clicked.connect(self._on_sort_by_name)

        self.preview_btn = QPushButton("▶ 试看")
        self.preview_btn.setToolTip("用系统默认播放器播放选中的视频")
        self.preview_btn.clicked.connect(self._on_preview)

        for b in (self.add_folder_btn, self.add_file_btn, self.clear_btn,
                  self.select_all_btn, self.deselect_all_btn,
                  self.up_btn, self.down_btn,
                  self.sort_btn, self.preview_btn):
            toolbar.addWidget(b)
        toolbar.addStretch(1)
        root.addLayout(toolbar)

        # 表格
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["选择", "序号", "文件名", "时长(s)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setSectionResizeMode(self.COL_NAME, QHeaderView.Stretch)
        self.table.setAcceptDrops(True)
        self.table.dragEnterEvent = self._drag_enter_event
        self.table.dropEvent = self._drop_event
        self.table.cellDoubleClicked.connect(lambda r, _c: self._preview_row(r))
        root.addWidget(self.table, 1)

    # ---------------- 公开接口 ----------------
    def set_clips(self, paths: list[str]):
        """清空后填入给定路径列表（用于第一步完成后自动填充）。"""
        self._clips = []
        self.table.setRowCount(0)
        self.add_clips(paths)

    def add_clips(self, paths: list[str]):
        """追加一组路径（自动去重：同路径不重复加入）。"""
        existing = set(os.path.abspath(p) for p in self._clips)
        for p in paths or []:
            if not p:
                continue
            ap = os.path.abspath(p)
            if ap in existing:
                continue
            existing.add(ap)
            self._append_row(ap)

    def get_selected_clips(self) -> list[str]:
        """按当前顺序返回已勾选且文件存在的路径列表。"""
        result = []
        for i in range(self.table.rowCount()):
            item = self.table.item(i, self.COL_CHECK)
            if item is not None and item.checkState() == Qt.Checked:
                if i < len(self._clips) and os.path.isfile(self._clips[i]):
                    result.append(self._clips[i])
        return result

    def clip_count(self) -> int:
        return len(self._clips)

    # ---------------- 工具条动作 ----------------
    def _on_add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择包含回合视频的文件夹")
        if not folder:
            return
        names = sorted(n for n in os.listdir(folder)
                       if n.lower().endswith(VIDEO_EXTS))
        if not names:
            QMessageBox.information(self, "提示", "该文件夹下没有找到视频文件。")
            return
        self.add_clips([os.path.join(folder, n) for n in names])

    def _on_add_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择视频文件", "",
            "视频文件 (*.mp4 *.mov *.mkv *.avi *.flv *.m4v);;所有文件 (*.*)")
        if files:
            self.add_clips(files)

    def _on_clear(self):
        if self._clips and QMessageBox.question(
                self, "确认", "确定清空清单？（不会删除磁盘上的文件）") != QMessageBox.Yes:
            return
        self._clips = []
        self.table.setRowCount(0)

    def _on_move_up(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows or rows[0] == 0:
            return
        for r in rows:
            self._swap_rows(r - 1, r)
        self.table.selectRow(rows[0] - 1)

    def _on_move_down(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows or rows[0] == self.table.rowCount() - 1:
            return
        for r in rows:
            self._swap_rows(r, r + 1)
        self.table.selectRow(rows[0] + 1)

    def _on_sort_by_name(self):
        if not self._clips:
            return
        pairs = sorted(enumerate(self._clips), key=lambda x: os.path.basename(x[1]).lower())
        self.set_clips([p for _, p in pairs])

    def _on_preview(self):
        rows = {i.row() for i in self.table.selectedIndexes()}
        if not rows:
            QMessageBox.information(self, "提示", "请先选中要试看的视频。")
            return
        self._preview_row(min(rows))

    def _preview_row(self, row: int):
        if 0 <= row < len(self._clips):
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._clips[row]))

    def _set_all_checked(self, checked: bool):
        state = Qt.Checked if checked else Qt.Unchecked
        for i in range(self.table.rowCount()):
            item = self.table.item(i, self.COL_CHECK)
            if item is not None:
                item.setCheckState(state)

    # ---------------- 内部：行操作 ----------------
    def _append_row(self, path: str):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._clips.append(path)
        self._fill_row(row, path)

    def _fill_row(self, row: int, path: str):
        check_item = QTableWidgetItem()
        check_item.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
        check_item.setCheckState(Qt.Checked)
        self.table.setItem(row, self.COL_CHECK, check_item)
        self.table.setItem(row, self.COL_INDEX, QTableWidgetItem(str(row + 1)))
        self.table.setItem(row, self.COL_NAME, QTableWidgetItem(os.path.basename(path)))
        dur = _probe_duration(path)
        self.table.setItem(row, self.COL_DURATION,
                           QTableWidgetItem(f"{dur:.1f}" if dur > 0 else "-"))

    def _swap_rows(self, r1: int, r2: int):
        """交换两行的全部数据（含勾选状态）。"""
        if r1 < 0 or r2 < 0 or r1 >= self.table.rowCount() or r2 >= self.table.rowCount():
            return
        self._clips[r1], self._clips[r2] = self._clips[r2], self._clips[r1]
        # 用 _clips 重新填充两行，保证文件名/时长/勾选都同步
        p1, p2 = self._clips[r1], self._clips[r2]
        c1 = self.table.item(r1, self.COL_CHECK).checkState()
        c2 = self.table.item(r2, self.COL_CHECK).checkState()
        self._fill_row(r1, p1)
        self._fill_row(r2, p2)
        self.table.item(r1, self.COL_CHECK).setCheckState(c1)
        self.table.item(r2, self.COL_CHECK).setCheckState(c2)

    # ---------------- 拖拽 ----------------
    def _drag_enter_event(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            if any(u.toLocalFile().lower().endswith(VIDEO_EXTS)
                   for u in event.mimeData().urls()):
                event.acceptProposedAction()
                return
        event.ignore()

    def _drop_event(self, event: QDropEvent):
        urls = event.mimeData().urls()
        paths = [u.toLocalFile() for u in urls if u.toLocalFile()]
        files = []
        for p in paths:
            if os.path.isdir(p):
                files.extend(os.path.join(p, n) for n in sorted(os.listdir(p))
                             if n.lower().endswith(VIDEO_EXTS))
            elif p.lower().endswith(VIDEO_EXTS):
                files.append(p)
        if files:
            self.add_clips(files)
            event.acceptProposedAction()
        else:
            event.ignore()

    # ---------------- 持久化 ----------------
    def to_state(self) -> list:
        """返回 [{"path":..., "checked":bool}, ...]，按当前顺序。"""
        state = []
        for i in range(self.table.rowCount()):
            item = self.table.item(i, self.COL_CHECK)
            checked = item is not None and item.checkState() == Qt.Checked
            if i < len(self._clips):
                state.append({"path": self._clips[i], "checked": checked})
        return state

    def apply_state(self, state: list):
        self._clips = []
        self.table.setRowCount(0)
        if not isinstance(state, list):
            return
        for entry in state:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            if not path:
                continue
            self._append_row(path)
            if entry.get("checked") is False:
                self.table.item(self.table.rowCount() - 1, self.COL_CHECK).setCheckState(Qt.Unchecked)
