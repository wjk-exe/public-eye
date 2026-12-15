#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# 1. 找可用的 Python 3.10+
echo "[public-eye] [1/6] 检查 Python 环境 ..."
if ! command -v python3 >/dev/null 2>&1; then
    echo "未找到 python3，请安装 Python 3.10+"
    exit 1
fi
if ! python3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"; then
    echo "需要 Python 3.10+，当前版本：$(python3 --version 2>&1)"
    exit 1
fi

# 2. 创建虚拟环境
echo "[public-eye] [2/6] 检查虚拟环境 .venv ..."
if [ ! -x ".venv/bin/python" ]; then
    echo "      创建虚拟环境 .venv ..."
    python3 -m venv .venv
fi

# 3. 确保 venv 内有 pip（部分环境创建后缺 pip，先修再重建）
echo "[public-eye] [3/6] 检查 pip ..."
if ! ".venv/bin/python" -m pip --version >/dev/null 2>&1; then
    echo "      虚拟环境缺少 pip，尝试修复 ..."
    ".venv/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
    if ! ".venv/bin/python" -m pip --version >/dev/null 2>&1; then
        echo "      修复无效，重建虚拟环境 ..."
        rm -rf .venv
        python3 -m venv .venv
        ".venv/bin/python" -m ensurepip --upgrade >/dev/null 2>&1 || true
    fi
fi

# 4. 清理上次被中断的构建残留，然后安装依赖
#    使用 pip 默认的构建隔离；镜像源等完全继承系统 pip 配置，不在此处写死
echo "[public-eye] [4/6] 清理构建残留并安装依赖 ..."
shopt -s nullglob
for d in pip-build-env-* pip-build-tracker-* pip-download-* pip-install-* pip-unpack-* pip-metadata-* pip-modern-metadata-* pip-ephem-wheel-cache-* pip-wheel-* pip-req-build-*; do
    if [ -d "$d" ]; then
        echo "      清理残留目录: $d"
        rm -rf -- "$d"
    fi
done
shopt -u nullglob
echo "      安装依赖（构建隔离，可能需要几分钟）..."
".venv/bin/python" -m pip install -e ".[dev]"

# 5. 初始化配置与运行时目录（应用自己负责）
echo "[public-eye] [5/6] 初始化配置与运行时目录 ..."
".venv/bin/python" -m vision_mcp init

# 6. 自检：尚未填写 config.yaml 时必然不通过，只提示不阻断
echo
echo "[public-eye] [6/6] 运行自检 ..."
if ".venv/bin/python" -m vision_mcp selfcheck; then
    echo "自检通过"
else
    echo
    echo "[警告] 自检未通过：尚未填写 config.yaml 属正常，填写后重新运行即可。"
fi

echo
echo "安装完成。填写 config.yaml 后运行 ./run.sh 启动服务。"
