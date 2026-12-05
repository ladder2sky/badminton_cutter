"""
===============================================================================
统一路径解析模块
===============================================================================
区分两类路径，兼容「开发环境」与「PyInstaller 打包(frozen)」两种运行方式：

- resource_path(): 只读资源(模型权重、模板等)。
    开发环境 = 仓库根目录；打包后 = 解压资源目录(sys._MEIPASS)。
- writable_dir(): 可写数据目录(输出结果、临时配置)。
    开发环境 = 仓库根目录；打包后 = %LOCALAPPDATA%/BadmintonCutter，
    避免写入可能只读的安装目录。

这样代码中不再依赖 os.getcwd()，打包后也能正确定位资源与输出位置。
===============================================================================
"""
import os
import sys


def is_frozen() -> bool:
    """是否运行在 PyInstaller 打包环境中。"""
    return getattr(sys, "frozen", False)


def get_project_root() -> str:
    """开发环境返回仓库根目录；打包后返回可执行文件所在目录。"""
    if is_frozen():
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_path(*parts: str) -> str:
    """
    只读资源的绝对路径。

    :param parts: 相对资源根目录的路径片段，例如 resource_path("weights", "TrackNet_best.pt")
    """
    if is_frozen():
        base = getattr(sys, "_MEIPASS", get_project_root())
    else:
        base = get_project_root()
    return os.path.join(base, *parts)


def writable_dir(*parts: str) -> str:
    """
    可写数据目录的绝对路径(不存在时自动创建)。

    :param parts: 相对可写根目录的路径片段，例如 writable_dir(".ultralytics_config")
    """
    if is_frozen():
        base = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "BadmintonCutter")
    else:
        base = get_project_root()
    path = os.path.join(base, *parts)
    os.makedirs(path, exist_ok=True)
    return path
