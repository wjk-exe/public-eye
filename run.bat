@echo off
chcp 65001 >nul
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo 未找到 .venv，请先运行 install.bat
    pause
    exit /b 1
)

".venv\Scripts\python.exe" -m vision_mcp serve
pause
