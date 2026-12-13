"""应用侧初始化：生成 config.yaml、创建运行时目录。

与 ``load_config`` 的区别：这里刻意不校验 ``llm`` 段。
典型使用场景就是配置还没填的时候，校验会让人以为安装失败。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from .config import DEFAULT_CONFIG_NAME, PathsCfg

DEFAULT_TEMP_DIR = ".public-eye/temp"
DEFAULT_LOG_DIR = ".public-eye/logs"
DEFAULT_DATA_DIR = ".public-eye/data"

_DIR_ATTRS = (
    ("temp_dir", DEFAULT_TEMP_DIR),
    ("log_dir", DEFAULT_LOG_DIR),
    ("data_dir", DEFAULT_DATA_DIR),
)


def find_project_root() -> Path:
    """定位包含 pyproject.toml 的项目根；找不到则退回包目录的上一级。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path(__file__).resolve().parent.parent


def read_paths_lenient(config_path: Path) -> PathsCfg:
    """只读取 paths 段，忽略 llm/server 的完整性。解析失败时退回默认值。"""
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}

    section = raw.get("paths")
    if not isinstance(section, dict):
        section = {}

    values = {}
    for attr, default in _DIR_ATTRS:
        raw_value = section.get(attr, default)
        values[attr] = str(raw_value) if raw_value else default
    return PathsCfg(**values)


def resolve_dir(value: str, base: Path) -> Path:
    """把配置里的相对目录解析为绝对路径（基准与 config._resolve_dirs 一致）。"""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def init_project(config_path: str | None = None) -> tuple[list[str], list[str]]:
    """生成配置文件并创建运行时目录，返回 (新建项, 跳过项) 两个消息列表。

    幂等：config.yaml 已存在则不覆盖；目录已存在则跳过。
    """
    base = Path.cwd()
    created: list[str] = []
    skipped: list[str] = []

    target = Path(config_path).expanduser() if config_path else base / DEFAULT_CONFIG_NAME
    if not target.is_absolute():
        target = (base / target).resolve()

    if target.is_file():
        skipped.append(f"配置文件已存在: {target}")
    else:
        template = find_project_root() / "config.example.yaml"
        if not template.is_file():
            raise FileNotFoundError(f"缺少配置模板: {template}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(template, target)
        created.append(f"已生成配置文件: {target}")

    paths = read_paths_lenient(target)
    for attr, _default in _DIR_ATTRS:
        value = getattr(paths, attr)
        if not value:
            continue
        directory = resolve_dir(value, base)
        if directory.is_dir():
            skipped.append(f"目录已存在: {directory}")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            created.append(f"已创建目录: {directory}")

    return created, skipped
