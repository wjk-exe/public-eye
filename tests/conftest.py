"""测试初始化。

- 保证能导入 vision_mcp
- 绕开 Windows 沙箱下 tempfile.mkdtemp 私有 DACL 导致不可写的问题
- 覆盖内置 tmp_path fixture，避免 pytest numbered-dir 清理在沙箱下失败
"""

import itertools
import os
import sys
import tempfile
from pathlib import Path

import pytest

_counter = itertools.count()


def _safe_mkdtemp(suffix="", prefix="tmp", dir=None):
    base = dir or tempfile.gettempdir()
    for _ in range(10_000):
        path = os.path.join(base, f"{prefix}{next(_counter)}{suffix}")
        try:
            os.makedirs(path, exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise FileExistsError("无法创建临时目录")


tempfile.mkdtemp = _safe_mkdtemp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def tmp_path():
    """覆盖内置 tmp_path：用可写方式创建，避免沙箱下 numbered dir 失败。"""
    path = Path(_safe_mkdtemp(prefix="t-"))
    yield path
