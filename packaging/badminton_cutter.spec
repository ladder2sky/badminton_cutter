# -*- mode: python ; coding: utf-8 -*-
"""
===============================================================================
PyInstaller 打包配置 (onedir / GPU 版 / 权重内嵌)
===============================================================================
用法(在仓库根目录执行):
    python -m PyInstaller --noconfirm --clean packaging/badminton_cutter.spec
或:
    powershell -File packaging/build.ps1

产物: dist/BadmintonCutter/BadmintonCutter.exe (onedir)

资源布局与 config/paths.py 的约定保持一致:
  只读资源(resource_path)  -> sys._MEIPASS 下, 例如 _MEIPASS/weights、_MEIPASS/config
  可写数据(writable_dir)   -> %LOCALAPPDATA%/BadmintonCutter
===============================================================================
"""
import os

from PyInstaller.utils.hooks import collect_all, collect_submodules

# spec 所在目录的上一级即仓库根
ROOT = os.path.abspath(os.path.join(SPECPATH, os.pardir))


def _p(*parts):
    return os.path.join(ROOT, *parts)


# ---------------- 只读资源(必须与代码中的相对路径一致) ----------------
datas = [
    (_p("config", "kdenlive_config.yaml"), "config"),
    (_p("src", "kdenlive_generator", "templates"), "src/kdenlive_generator/templates"),
    (_p("weights"), "weights"),                 # TrackNet_best.pt / InpaintNet_best.pt
    (_p("yolov8n.pt"), "."),                    # 球员检测权重
    (_p("output", "bgm"), "output/bgm"),        # 内置 BGM(可选，供下拉框使用)
]

binaries = []

# ---------------- 隐式导入 ----------------
# 顶层包显式列出: 部分模块是在函数体内惰性导入的, 静态分析未必覆盖
hiddenimports = [
    "config",
    "config.settings",
    "config.paths",
    "src.core.main",
    "src.core.engine_adapter",
    "src.ai_engine.player_detector",
    "src.ai_engine.tracknetv3",
    "src.decision.rally_analyzer",
    "src.input.video_processor",
    "src.output.video_cutter",
    "src.utils.static_filter",
    "src.kdenlive_generator.generate_csv",
    "src.kdenlive_generator.kdenlive_generator",
]

# ultralytics 及其数据文件(配置、字体等)需要整体收集
for _pkg in ("ultralytics", "moviepy", "imageio_ffmpeg"):
    _d, _b, _h = collect_all(_pkg)
    datas += _d
    binaries += _b
    hiddenimports += _h

# 本项目源码整体纳入(含命名空间包的子模块)
hiddenimports += collect_submodules("src")
hiddenimports += collect_submodules("config")

# ---------------- 体积裁剪(排除用不到的 GUI 后端) ----------------
excludes = [
    "tkinter",
    "PyQt5",
    "PyQt6",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "ipython",
    "notebook",
]

a = Analysis(
    [_p("src", "gui", "app.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="BadmintonCutter",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,          # GUI 程序, 不弹控制台窗口
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="BadmintonCutter",
)
