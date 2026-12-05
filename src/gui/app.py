"""
===============================================================================
GUI 入口
===============================================================================
运行方式: python -m src.gui.app  或  python src/gui/app.py
===============================================================================
"""
import os
import sys


def _ensure_project_root_on_path():
    """使 `python src/gui/app.py` 也能正确导入 src 包。"""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if root not in sys.path:
        sys.path.insert(0, root)


def main():
    _ensure_project_root_on_path()

    from PySide6.QtWidgets import QApplication
    from src.gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Badminton Cutter")

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
