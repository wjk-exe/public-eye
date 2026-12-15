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

rem 1. 找可用的 Python 3.10+（实际执行判断，排除 Store 占位程序）
set "PY="
python -c "import sys;sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul
if not errorlevel 1 set "PY=python"
if not defined PY (
    py -3 -c "import sys;sys.exit(0 if sys.version_info>=(3,10) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
    echo [错误] 未找到 Python 3.10+。请安装后勾选 "Add python.exe to PATH"：
    echo        https://www.python.org/downloads/
    pause
    exit /b 1
)

rem 2. 创建虚拟环境
if not exist ".venv\Scripts\python.exe" (
    echo [public-eye] 创建虚拟环境 .venv ...
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建虚拟环境失败。
        pause
        exit /b 1
    )
)

rem 3. 确保 venv 内有 pip（部分环境创建后缺 pip，先修再重建）
".venv\Scripts\python.exe" -m pip --version >nul 2>nul
if errorlevel 1 (
    echo [public-eye] 虚拟环境缺少 pip，尝试修复 ...
    ".venv\Scripts\python.exe" -m ensurepip --upgrade >nul 2>nul
    ".venv\Scripts\python.exe" -m pip --version >nul 2>nul
    if errorlevel 1 (
        echo [public-eye] 修复无效，重建虚拟环境 ...
        rmdir /s /q ".venv"
        %PY% -m venv .venv
        if errorlevel 1 (
            echo [错误] 重建虚拟环境失败。
            pause
            exit /b 1
        )
        ".venv\Scripts\python.exe" -m ensurepip --upgrade >nul 2>nul
    )
)

rem 4. 安装依赖（依赖清单唯一来源是 pyproject.toml）
echo [public-eye] 安装依赖 ...
".venv\Scripts\python.exe" -m pip install -e ".[dev]"
if errorlevel 1 (
    echo [错误] 依赖安装失败。
    pause
    exit /b 1
)

rem 5. 初始化配置与运行时目录（应用自己负责）
".venv\Scripts\python.exe" -m vision_mcp init
if errorlevel 1 (
    echo [错误] 初始化失败。
    pause
    exit /b 1
)

rem 6. 自检：尚未填写 config.yaml 时必然不通过，只提示不阻断
echo.
echo [public-eye] 运行自检 ...
".venv\Scripts\python.exe" -m vision_mcp selfcheck
if errorlevel 1 (
    echo.
    echo [警告] 自检未通过：尚未填写 config.yaml 属正常，填写后重新运行即可。
)

echo.
echo 安装完成。填写 config.yaml 后运行 run.bat 启动服务。
pause
