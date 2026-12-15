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
    # 接口风格：openai = OpenAI 兼容端点；ollama = Ollama 原生 /api/chat
    api_style: str = "openai"
    # 仅 Ollama 原生接口使用：显式传给 options.num_ctx；None 不设置
    num_ctx: int | None = None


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
class VideoIndexCfg:
    """video index/smart 共用的全帧扫描与候选帧参数（全部可选）。"""

    max_gap_seconds: float = 1.0
    diff_scale: int = 64
    dynamic_fps: float = 2.0
    diff_threshold: float | None = None
    diff_mad_k: float = 4.0
    candidate_budget: int = 0
    # 全帧扫描总超时（秒）；None/0 = 不限制
    scan_timeout: float | None = 1200.0


@dataclass
class VideoMemoryCfg:
    """smart 的文本记忆检索（results.jsonl 卡片 + ASR 段，本地 TF-IDF，零模型调用）。"""

    enabled: bool = True
    top_k: int = 3
    min_score: float = 0.08
    dense_fps: float = 4.0  # 命中时间段内的局部补帧密度（从全帧索引取，不改索引）
    focus: bool = True  # 命中段优先分配预算并加密
    focus_ratio: float = 0.5  # 命中段至少占用的预算比例
    context_chars: int = 600  # 注入分组 prompt 的历史记忆文本上限


@dataclass
class VideoOcrCfg:
    """可选本地 OCR 通道（通过外部 tesseract 可执行文件，不引入 Python 依赖）。"""

    enabled: bool = True
    exe: str | None = None  # 默认自动探测 tesseract
    lang: str | None = None  # 例如 "chi_sim+eng"；None 用 tesseract 默认语言
    timeout: float = 20.0
    max_chars: int = 600


@dataclass
class VideoAsrCfg:
    """可选本地 ASR 通道（whisper.cpp 的 whisper-cli 可执行文件 + ggml 模型）。"""

    enabled: bool = True
    exe: str | None = None  # 默认自动探测 whisper-cli
    model: str | None = None  # whisper.cpp ggml 模型路径；未配置则跳过
    language: str | None = None  # None=自动检测
    timeout: float = 600.0
    max_chars: int = 1200


@dataclass
class VideoSmartCfg:
    """video smart 模式参数（全部可选）。"""

    batch_frames: int = 8
    budget_frames: int = 16
    frame_edge: int = 1024
    max_output_tokens: int | None = 512  # None/0 = 不限制（最高）
    # 仅用于 old summarize=True 兼容模式和单帧观察；默认证据模式不做跨组总结
    think: bool | None = None
    # 指定 start_sec/end_sec 时，若区间内候选过稀，按该密度从全帧索引补帧（不改变全视频索引）
    range_dense_fps: float = 4.0
    # 按视频时长与模型上下文推导本轮帧预算（frames 参数显式给定时不生效）
    auto_budget: bool = True
    auto_fps: float = 2.0
    min_frames: int = 1
    context_tokens: int = 32768  # 仅用于每批帧数预算估算，不是后端实际 num_ctx
    output_reserve_tokens: int = 4096  # 为 prompt 与输出预留的 token
    tokens_per_frame: int = 0  # 0=按 frame_edge 估算（像素数/1024，下限 1024）
    # 近重复分析帧去重（只影响本轮送模型的帧，索引/候选不删除）
    dedup: bool = True
    dedup_hamming: int = 0
    dedup_color_delta: int = 2
    memory: VideoMemoryCfg = field(default_factory=VideoMemoryCfg)


@dataclass
class VideoCfg:
    strategy: str = "scene"
    max_frames: int = 16
    hard_max_frames: int = 300
    # 外部 ffmpeg 调用超时（秒）
    probe_timeout: float = 15.0
    frame_timeout: float = 30.0
    extract_timeout: float = 600.0
    index: VideoIndexCfg = field(default_factory=VideoIndexCfg)
    smart: VideoSmartCfg = field(default_factory=VideoSmartCfg)
    ocr: VideoOcrCfg = field(default_factory=VideoOcrCfg)
    asr: VideoAsrCfg = field(default_factory=VideoAsrCfg)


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


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off"):
            return False
        return default
    return bool(value)


def _as_opt_bool(value: Any) -> bool | None:
    if value is None:
        return None
    return _as_bool(value, True)


def _as_opt_limit(value: Any, default: int | None) -> int | None:
    """输出 token 上限：数字必须为正；null/0/负数表示不限制（None）。"""
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "null", "none", "unlimited", "max"):
            return None
        try:
            value = int(float(text))
        except ValueError:
            return default
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else None


def _parse_limit(section: dict, key: str, default: int | None) -> int | None:
    """解析输出上限：键缺失用 default；显式 null / "" 表示不限制（None）。"""
    if key not in section:
        return default
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in ("", "null", "none", "unlimited", "max"):
        return None
    return _as_opt_limit(value, default)


def _parse_optional_seconds(section: dict, key: str, default: float | None) -> float | None:
    """解析可选总超时：缺失用 default；null / "" / 0 表示不限制（None）。"""
    if key not in section:
        return default
    value = section.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "null", "none", "unlimited", "max"):
            return None
        value = text
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise VisionError("config_invalid", f"配置项 {key} 必须是秒数: {value!r}")
    if number < 0:
        raise VisionError("config_invalid", f"配置项 {key} 不能为负数: {number}")
    return number if number > 0 else None


def _parse_positive_seconds(section: dict, key: str, default: float) -> float:
    """解析必须为正数的外部调用超时；缺失/null 用 default。"""
    if key not in section or section.get(key) is None:
        return default
    value = section.get(key)
    if isinstance(value, str) and not value.strip():
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise VisionError("config_invalid", f"配置项 {key} 必须是正数秒: {value!r}")
    if number <= 0:
        raise VisionError("config_invalid", f"配置项 {key} 必须大于 0: {number}")
    return number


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
            num_ctx_raw = b.get("num_ctx")
            if num_ctx_raw in (None, ""):
                num_ctx = None
            else:
                try:
                    num_ctx = int(num_ctx_raw)
                except (TypeError, ValueError):
                    raise VisionError(
                        "config_invalid",
                        f"后端 {name!r} 的 num_ctx 必须是正整数: {num_ctx_raw!r}",
                    )
                if num_ctx <= 0:
                    raise VisionError(
                        "config_invalid",
                        f"后端 {name!r} 的 num_ctx 必须大于 0: {num_ctx}",
                    )
            backends[name] = Backend(
                base_url=str(b.get("base_url", "") or ""),
                api_key=str(b.get("api_key", "") or ""),
                model=str(b.get("model", "") or ""),
                temperature=float(b.get("temperature", 0.0)),
                timeout=float(b.get("timeout", 120.0)),
                api_style=str(b.get("api_style", "openai") or "openai").strip().lower(),
                num_ctx=num_ctx,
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
    index_raw = _section(video_raw, "index")
    smart_raw = _section(video_raw, "smart")
    ocr_raw = _section(video_raw, "ocr")
    asr_raw = _section(video_raw, "asr")
    memory_raw = _section(smart_raw, "memory")
    video = VideoCfg(
        strategy=str(video_raw.get("strategy", "scene")),
        max_frames=int(video_raw.get("max_frames", 16)),
        hard_max_frames=int(video_raw.get("hard_max_frames", 300)),
        probe_timeout=_parse_positive_seconds(video_raw, "probe_timeout", 15.0),
        frame_timeout=_parse_positive_seconds(video_raw, "frame_timeout", 30.0),
        extract_timeout=_parse_positive_seconds(video_raw, "extract_timeout", 600.0),
        index=VideoIndexCfg(
            max_gap_seconds=float(index_raw.get("max_gap_seconds", 1.0)),
            diff_scale=int(index_raw.get("diff_scale", 64)),
            dynamic_fps=float(index_raw.get("dynamic_fps", 2.0)),
            diff_threshold=(
                float(index_raw["diff_threshold"])
                if index_raw.get("diff_threshold") is not None
                else None
            ),
            diff_mad_k=float(index_raw.get("diff_mad_k", 4.0)),
            candidate_budget=int(index_raw.get("candidate_budget", 0)),
            scan_timeout=_parse_optional_seconds(index_raw, "scan_timeout", 1200.0),
        ),
        ocr=VideoOcrCfg(
            enabled=_as_bool(ocr_raw.get("enabled"), True),
            exe=(str(ocr_raw["exe"]) if ocr_raw.get("exe") else None),
            lang=(str(ocr_raw["lang"]) if ocr_raw.get("lang") else None),
            timeout=float(ocr_raw.get("timeout", 20.0)),
            max_chars=int(ocr_raw.get("max_chars", 600)),
        ),
        asr=VideoAsrCfg(
            enabled=_as_bool(asr_raw.get("enabled"), True),
            exe=(str(asr_raw["exe"]) if asr_raw.get("exe") else None),
            model=(str(asr_raw["model"]) if asr_raw.get("model") else None),
            language=(str(asr_raw["language"]) if asr_raw.get("language") else None),
            timeout=float(asr_raw.get("timeout", 600.0)),
            max_chars=int(asr_raw.get("max_chars", 1200)),
        ),
        smart=VideoSmartCfg(
            batch_frames=int(smart_raw.get("batch_frames", 8)),
            budget_frames=int(smart_raw.get("budget_frames", 16)),
            frame_edge=int(smart_raw.get("frame_edge", 1024)),
            max_output_tokens=_parse_limit(smart_raw, "max_output_tokens", 512),
            think=_as_opt_bool(smart_raw.get("think")),
            range_dense_fps=float(smart_raw.get("range_dense_fps", 4.0)),
            auto_budget=_as_bool(smart_raw.get("auto_budget"), True),
            auto_fps=float(smart_raw.get("auto_fps", 2.0)),
            min_frames=int(smart_raw.get("min_frames", 1)),
            context_tokens=int(smart_raw.get("context_tokens", 32768)),
            output_reserve_tokens=int(smart_raw.get("output_reserve_tokens", 4096)),
            tokens_per_frame=int(smart_raw.get("tokens_per_frame", 0)),
            dedup=_as_bool(smart_raw.get("dedup"), True),
            dedup_hamming=int(smart_raw.get("dedup_hamming", 0)),
            dedup_color_delta=int(smart_raw.get("dedup_color_delta", 2)),
            memory=VideoMemoryCfg(
                enabled=_as_bool(memory_raw.get("enabled"), True),
                top_k=int(memory_raw.get("top_k", 3)),
                min_score=float(memory_raw.get("min_score", 0.08)),
                dense_fps=float(memory_raw.get("dense_fps", 4.0)),
                focus=_as_bool(memory_raw.get("focus"), True),
                focus_ratio=float(memory_raw.get("focus_ratio", 0.5)),
                context_chars=int(memory_raw.get("context_chars", 600)),
            ),
        ),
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
    for name, candidate in cfg.backends.items():
        if candidate.api_style not in ("openai", "ollama"):
            raise VisionError(
                "config_invalid",
                f"后端 {name!r} 的 api_style 非法: {candidate.api_style!r}（可选 openai/ollama）",
            )
        if candidate.num_ctx is not None and candidate.num_ctx <= 0:
            raise VisionError(
                "config_invalid",
                f"后端 {name!r} 的 num_ctx 必须大于 0: {candidate.num_ctx}",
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
