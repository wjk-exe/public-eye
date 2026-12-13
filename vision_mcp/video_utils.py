"""视频抽帧：scene（场景变化）/ uniform（均匀）/ all（全部，受硬上限约束）。

使用 imageio-ffmpeg 自带的 ffmpeg 二进制，无需系统预装。
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg

from .config import Config
from .errors import VisionError
from .image_utils import prepare_image

_STRATEGIES = {"scene", "uniform", "all"}


def _ffmpeg_exe(cfg: Config) -> str:
    return cfg.paths.ffmpeg_exe or imageio_ffmpeg.get_ffmpeg_exe()


def probe_duration(ffmpeg: str, path: str) -> float:
    """从 ffmpeg -i 的 stderr 中解析视频时长（秒）。"""
    proc = subprocess.run([ffmpeg, "-i", path], capture_output=True, text=True)
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not match:
        raise VisionError("unsupported_format", "无法读取视频时长（可能不是有效视频文件）")
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _build_filter(strategy: str, duration: float, target: int, max_edge: int) -> str:
    scale = f"scale='min(iw,{max_edge})':-1"
    if strategy == "scene":
        return f"select='gt(scene,0.3)',{scale}"
    if strategy == "uniform":
        fps = max(target / duration, 0.01) if duration > 0 else target
        return f"fps={fps:.4f},{scale}"
    # all
    return scale


def extract_frames(
    path: str,
    cfg: Config,
    frames: int | None = None,
    strategy: str | None = None,
) -> list[bytes]:
    """抽帧并返回预处理后的图片字节列表。"""
    p = Path(path).expanduser()
    if not p.is_file():
        raise VisionError("file_not_found", f"文件不存在: {path}")

    strategy = (strategy or cfg.video.strategy).lower()
    if strategy not in _STRATEGIES:
        raise VisionError("unsupported_format", f"未知抽帧策略: {strategy}（可选 scene/uniform/all）")

    ffmpeg = _ffmpeg_exe(cfg)
    duration = probe_duration(ffmpeg, str(p))

    target = frames or cfg.video.max_frames
    target = max(1, min(target, cfg.video.hard_max_frames))
    vf = _build_filter(strategy, duration, target, cfg.image.max_edge)

    tmp_root = Path(cfg.paths.temp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        pattern = str(Path(tmpdir) / "frame_%04d.png")
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(p),
            "-vf",
            vf,
            "-vsync",
            "vfr",
            "-frames:v",
            str(target),
            pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        files = sorted(Path(tmpdir).glob("frame_*.png"))
        if not files:
            raise VisionError(
                "unsupported_format",
                f"未能抽取到视频帧: {proc.stderr[-500:]}",
            )
        return [prepare_image(f.read_bytes(), cfg.image.max_edge) for f in files]
