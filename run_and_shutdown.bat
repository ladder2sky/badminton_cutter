@echo off
chcp 65001 >nul 2>&1

echo ========================================
echo   开始处理视频...
echo ========================================
echo.

:: 执行 Python 视频处理脚本
uv run python src/core/main.py "I:\movie\malaysia_open_2026_final.mp4" ^
    --gpu ^
    --generate-video ^
    --start-time 10:32 ^
    --end-time 1:07:00 ^
    --output malaysia-2026-final-womens-single ^
    --separate-clips ^
    --model-version 3

echo.
echo ========================================
echo   视频处理完成！
echo ========================================
echo.
echo 系统将在 10 秒后自动关机...
echo 如果想取消关机，请按键盘上的 【C】 键...
echo.

:: 倒计时 10 秒，默认（/d Y）执行 Y。
:: 如果用户在 10 秒内按了 C 键，choice 会退出并返回 errorlevel 2
choice /c YC /t 10 /d Y /n /m "倒计时中，取消请按 C: "
set timeout_status=%errorlevel%

if %timeout_status% == 1 (
    echo.
    echo 超时未操作，系统开始关机...
    shutdown /s /t 0
) else (
    echo.
    echo ----------------------------------------
    echo   已检测到按键，关机指令已取消。
    echo ----------------------------------------
    echo.
    pause
)