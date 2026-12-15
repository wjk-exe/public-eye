@echo off
if defined PUBLIC_EYE_UTF8 goto :main
setlocal
chcp 65001 >nul
set "PUBLIC_EYE_UTF8=1"
call "%~f0" %*
exit /b %errorlevel%

:main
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
