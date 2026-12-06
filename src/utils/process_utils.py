"""
===============================================================================
子进程工具
===============================================================================
项目在 Windows 上以 GUI (console=False) 方式运行，若直接调用 ffmpeg/ffprobe 等
控制台程序，系统会为每个子进程新建一个控制台窗口，导致界面出现连续闪烁。

run_hidden() 在 Windows 下追加 CREATE_NO_WINDOW，避免弹出黑窗口；其他平台的
行为与 subprocess.run 完全一致。
===============================================================================
"""
import subprocess
import sys


def run_hidden(cmd, **kwargs):
    """运行外部命令，Windows 下抑制子进程控制台窗口。

    参数与 subprocess.run 一致（check/stdout/stderr 等均原样透传），
    额外在 Windows 平台设置 CREATE_NO_WINDOW 以避免窗口闪烁。
    """
    if sys.platform == "win32":
        kwargs.setdefault("creationflags", getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return subprocess.run(cmd, **kwargs)
