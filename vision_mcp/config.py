"""配置加载、解析与校验。

加载优先级：
    1. 启动参数 --config <路径>
    2. ./config.yaml（当前工作目录）
    3. 均不存在 -> config_invalid

不使用任何环境变量。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import VisionError

DEFAULT_CONFIG_NAME = "config.yaml"


@dataclass
class Backend:
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    temperature: float = 0.0
    timeout: float = 120.0


@dataclass
class ServerCfg:
    host: str = "127.0.0.1"
    port: int = 8765
    mcp_path: str = "/mcp"


@dataclass
class PathsCfg:
    temp_dir: str = ".public-eye/temp"
    log_dir: str = ".public-eye/logs"
    data_dir: str = ".public-eye/data"
    ffmpeg_exe: str | None = None


@dataclass
class ImageCfg:
    max_size_mb: float = 20.0
    max_edge: int = 1536
    url_timeout: float = 15.0


@dataclass
class VideoCfg:
    strategy: str = "scene"
    max_frames: int = 16
    hard_max_frames: int = 300


@dataclass
class DocumentCfg:
    soffice_exe: str | None = None
    max_pages: int = 20
    dpi: int = 150


@dataclass
class SecurityCfg:
    allow_private_network: bool = False


@dataclass
class Config:
    active: str
    backends: dict[str, Backend]
    server: ServerCfg = field(default_factory=ServerCfg)
    paths: PathsCfg = field(default_factory=PathsCfg)
    image: ImageCfg = field(default_factory=ImageCfg)
    video: VideoCfg = field(default_factory=VideoCfg)
    document: DocumentCfg = field(default_factory=DocumentCfg)
    security: SecurityCfg = field(default_factory=SecurityCfg)
    config_path: Path | None = None

    @property
    def backend(self) -> Backend:
        return self.backends[self.active]


def _section(raw: dict, key: str) -> dict:
    value = raw.get(key)
    return value if isinstance(value, dict) else {}


def find_config_path(cli_path: str | None) -> Path | None:
    """按优先级定位配置文件。"""
    if cli_path:
        p = Path(cli_path).expanduser()
        if not p.is_file():
            raise VisionError("config_invalid", f"配置文件不存在: {cli_path}")
        return p
    p = Path.cwd() / DEFAULT_CONFIG_NAME
    return p if p.is_file() else None


def load_config(cli_path: str | None = None) -> Config:
    """加载并校验配置。"""
    path = find_config_path(cli_path)
    if path is None:
        raise VisionError(
            "config_invalid",
            "未找到 config.yaml：请复制 config.example.yaml 为 config.yaml，并填写 llm.backends 中的 base_url / api_key / model",
        )
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise VisionError("config_invalid", f"config.yaml 解析失败: {exc}")
    if not isinstance(raw, dict):
        raise VisionError("config_invalid", "config.yaml 顶层必须是映射（key: value）")

    cfg = _parse(raw)
    cfg.config_path = path
    _validate(cfg)
    _resolve_dirs(cfg)
    return cfg


def _parse(raw: dict) -> Config:
    llm = _section(raw, "llm")

    backends: dict[str, Backend] = {}
    raw_backends = llm.get("backends")
    if isinstance(raw_backends, dict):
        for name, braw in raw_backends.items():
            b = braw if isinstance(braw, dict) else {}
            backends[name] = Backend(
                base_url=str(b.get("base_url", "") or ""),
                api_key=str(b.get("api_key", "") or ""),
                model=str(b.get("model", "") or ""),
                temperature=float(b.get("temperature", 0.0)),
                timeout=float(b.get("timeout", 120.0)),
            )

    server_raw = _section(raw, "server")
    server = ServerCfg(
        host=str(server_raw.get("host", "127.0.0.1")),
        port=int(server_raw.get("port", 8765)),
        mcp_path=str(server_raw.get("mcp_path", "/mcp")),
    )

    paths_raw = _section(raw, "paths")
    paths = PathsCfg(
        temp_dir=str(paths_raw.get("temp_dir", ".public-eye/temp")),
        log_dir=str(paths_raw.get("log_dir", ".public-eye/logs")),
        data_dir=str(paths_raw.get("data_dir", ".public-eye/data")),
        ffmpeg_exe=(str(paths_raw["ffmpeg_exe"]) if paths_raw.get("ffmpeg_exe") else None),
    )

    image_raw = _section(raw, "image")
    image = ImageCfg(
        max_size_mb=float(image_raw.get("max_size_mb", 20.0)),
        max_edge=int(image_raw.get("max_edge", 1536)),
        url_timeout=float(image_raw.get("url_timeout", 15.0)),
    )

    video_raw = _section(raw, "video")
    video = VideoCfg(
        strategy=str(video_raw.get("strategy", "scene")),
        max_frames=int(video_raw.get("max_frames", 16)),
        hard_max_frames=int(video_raw.get("hard_max_frames", 300)),
    )

    doc_raw = _section(raw, "document")
    document = DocumentCfg(
        soffice_exe=(str(doc_raw["soffice_exe"]) if doc_raw.get("soffice_exe") else None),
        max_pages=int(doc_raw.get("max_pages", 20)),
        dpi=int(doc_raw.get("dpi", 150)),
    )

    sec_raw = _section(raw, "security")
    security = SecurityCfg(
        allow_private_network=bool(sec_raw.get("allow_private_network", False)),
    )

    return Config(
        active=str(llm.get("active", "local")),
        backends=backends,
        server=server,
        paths=paths,
        image=image,
        video=video,
        document=document,
        security=security,
    )


def _validate(cfg: Config) -> None:
    """校验必填项，失败抛出带指引的 config_invalid。"""
    if not cfg.backends:
        raise VisionError(
            "config_invalid",
            "llm.backends 为空：请在 config.yaml 中配置至少一个后端（base_url / api_key / model）",
        )
    if cfg.active not in cfg.backends:
        available = ", ".join(sorted(cfg.backends)) or "(无)"
        raise VisionError(
            "config_invalid",
            f"llm.active={cfg.active!r} 不存在，可选后端: {available}",
        )
    backend = cfg.backend
    missing = [
        name
        for name, value in (
            ("base_url", backend.base_url),
            ("api_key", backend.api_key),
            ("model", backend.model),
        )
        if not value.strip()
    ]
    if missing:
        raise VisionError(
            "config_invalid",
            f"后端 {cfg.active!r} 缺少必填项: {', '.join(missing)}（请在 config.yaml 中填写）",
        )
    if not backend.base_url.startswith(("http://", "https://")):
        raise VisionError(
            "config_invalid",
            f"后端 {cfg.active!r} 的 base_url 必须以 http:// 或 https:// 开头，当前值: {backend.base_url!r}",
        )
    if not (1 <= cfg.server.port <= 65535):
        raise VisionError("config_invalid", f"server.port 非法: {cfg.server.port}")


def _resolve_dirs(cfg: Config) -> None:
    """把相对目录解析为基于当前工作目录的绝对路径。"""
    base = Path.cwd()
    for attr in ("temp_dir", "log_dir", "data_dir"):
        value = getattr(cfg.paths, attr)
        if value:
            p = Path(value).expanduser()
            if not p.is_absolute():
                p = base / p
            setattr(cfg.paths, attr, str(p.resolve()))
