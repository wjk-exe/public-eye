#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# 1. 找可用的 Python 3.10+
if ! command -v python3 >/dev/null 2>&1; then
    echo "未找到 python3，请安装 Python 3.10+"
    exit 1
fi
if ! python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"; then
    echo "需要 Python 3.10+，当前版本：$(python3 --version 2>&1)"
    exit 1
fi

# 2. 创建虚拟环境
if [ ! -x ".venv/bin/python" ]; then
    echo "[public-eye] 创建虚拟环境 .venv ..."
    python3 -m venv .venv
fi

# 3. 确保 venv 内有 pip（部分环境创建后缺 pip，先修再重建）
if ! ".venv/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "[public-eye] 虚拟环境缺少 pip，尝试修复 ..."
    ".venv/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
    if ! ".venv/bin/python" -m pip --version >/dev/null 2>&1; then
        echo "[public-eye] 修复无效，重建虚拟环境 ..."
        rm -rf .venv
        python3 -m venv .venv
        ".venv/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
    fi
fi

# 4. 安装依赖（依赖清单唯一来源是 pyproject.toml）
echo "[public-eye] 安装依赖 ..."
".venv/bin/python" -m pip install -e ".[dev]"

# 5. 初始化配置与运行时目录（应用自己负责）
".venv/bin/python" -m vision_mcp init

# 6. 自检：尚未填写 config.yaml 时必然不通过，只提示不阻断
echo
echo "[public-eye] 运行自检 ..."
if ".venv/bin/python" -m vision_mcp selfcheck; then
    echo "自检通过"
else
    echo
    echo "[警告] 自检未通过：尚未填写 config.yaml 属正常，填写后重新运行即可。"
fi

echo
echo "安装完成。填写 config.yaml 后运行 ./run.sh 启动服务。"
