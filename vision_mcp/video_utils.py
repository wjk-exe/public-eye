"""视频抽帧：scene（场景变化）/ uniform（均匀）/ all（全部，受硬上限约束）。

使用 imageio-ffmpeg 自带的 ffmpeg 二进制，无需系统预装。
本模块同时提供 index/smart 模式复用的 ffmpeg 与时间工具函数。
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import imageio_ffmpeg
from PIL import Image

from .config import Config
from .errors import VisionError
from .image_utils import prepare_image

_STRATEGIES = {"scene", "uniform", "all"}


def ffmpeg_exe(cfg: Config) -> str:
    """确定 ffmpeg 可执行文件路径。"""
    return cfg.paths.ffmpeg_exe or imageio_ffmpeg.get_ffmpeg_exe()


# 兼容旧内部调用名
_ffmpeg_exe = ffmpeg_exe


def even_pick(items: Sequence, count: int) -> list:
    """按时间顺序均匀取至多 count 个元素（保持首尾）。"""
    values = list(items)
    if count <= 0 or not values:
        return []
    if count >= len(values):
        return values
    if count == 1:
        return [values[len(values) // 2]]
    result: list = []
    seen: set[int] = set()
    for i in range(count):
        idx = round(i * (len(values) - 1) / (count - 1))
        if idx not in seen:
            seen.add(idx)
            result.append(values[idx])
    return result


def hash_key(payload: dict) -> str:
    """对可 JSON 序列化的负载计算稳定短 hash。"""
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def probe_media(ffmpeg: str, path: str, *, timeout: float | None = 15.0) -> dict:
    """从 ffmpeg -i 的 stderr 中解析时长与分辨率（容错，取不到为 None）。"""
    try:
        proc = subprocess.run(
            [ffmpeg, "-hide_banner", "-i", path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise VisionError("timeout", f"视频探测超时（{timeout}s）: {path}")
    stderr = proc.stderr or ""
    duration = None
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if match:
        hours, minutes, seconds = match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    width = height = None
    vmatch = re.search(
        r"Stream\s+#\d+:\d+[^\n]*?Video:[^\n]*?\b(\d{2,5})x(\d{2,5})\b",
        stderr,
    )
    if vmatch:
        width, height = int(vmatch.group(1)), int(vmatch.group(2))
    return {"duration": duration, "width": width, "height": height}


def probe_duration(ffmpeg: str, path: str, *, timeout: float | None = 15.0) -> float:
    """从 ffmpeg -i 的 stderr 中解析视频时长（秒）。"""
    duration = probe_media(ffmpeg, path, timeout=timeout)["duration"]
    if duration is None:
        raise VisionError("unsupported_format", "无法读取视频时长（可能不是有效视频文件）")
    return duration


def format_timestamp(seconds: float) -> str:
    """把秒格式化为 mm:ss.s（超过 1 小时为 h:mm:ss.s）。"""
    value = max(0.0, float(seconds))
    total_tenths = int(round(value * 10))
    hours, rem = divmod(total_tenths, 36000)
    minutes, rem = divmod(rem, 600)
    secs, tenths = divmod(rem, 10)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}.{tenths}"
    return f"{minutes:02d}:{secs:02d}.{tenths}"


def extract_frame_jpeg(
    ffmpeg: str,
    path: str,
    seconds: float,
    max_edge: int,
    *,
    timeout: float | None = 30.0,
) -> bytes:
    """按时间戳从原视频提取一帧，缩放并转 JPEG 字节。"""
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{max(0.0, float(seconds)):.3f}",
        "-i",
        path,
        "-frames:v",
        "1",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"scale='min(iw,{max_edge})':-1",
        "-q:v",
        "3",
        "-f",
        "image2pipe",
        "-vcodec",
        "mjpeg",
        "-",
    ]
    try:
        proc = subprocess.run(command, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise VisionError(
            "timeout",
            f"视频抽帧超时（{timeout}s）: t={float(seconds):.3f}s",
        )
    if proc.returncode != 0 or not proc.stdout:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip()[-300:]
        raise VisionError("unsupported_format", f"无法提取视频帧（t={seconds:.3f}s）: {detail}")
    return prepare_image(proc.stdout, max_edge)


def validate_crop_spec(spec: str | None) -> str | None:
    """校验局部裁剪参数。

    支持 ``center``（中心 60% 区域）或 ``x0,y0,x1,y1``（0-1 比例或像素坐标）。
    """
    if spec is None:
        return None
    value = str(spec).strip().lower()
    if not value:
        return None
    if value == "center":
        return value
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise VisionError(
            "invalid_argument", "crop 格式应为 center 或 x0,y0,x1,y1（0-1 比例或像素）"
        )
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        raise VisionError("invalid_argument", f"crop 参数必须是数字: {spec!r}")
    if any(n < 0 for n in nums):
        raise VisionError("invalid_argument", f"crop 坐标不能为负: {spec!r}")
    if all(n <= 1.0 for n in nums):
        if nums[2] > 1.0 or nums[3] > 1.0 or nums[2] <= nums[0] or nums[3] <= nums[1]:
            raise VisionError("invalid_argument", f"crop 需要 0<=x0<x1<=1 且 0<=y0<y1<=1: {spec!r}")
    elif nums[2] <= nums[0] or nums[3] <= nums[1]:
        raise VisionError("invalid_argument", f"crop 需要 x0<x1 且 y0<y1: {spec!r}")
    return ",".join(parts)


def resolve_crop_box(spec: str | None, width: int, height: int) -> tuple[int, int, int, int]:
    """把 crop 参数解析为像素裁剪框 (left, top, right, bottom)。"""
    normalized = validate_crop_spec(spec)
    if normalized is None:
        return 0, 0, width, height
    if normalized == "center":
        return int(width * 0.2), int(height * 0.2), int(width * 0.8), int(height * 0.8)
    nums = [float(p) for p in normalized.split(",")]
    if all(n <= 1.0 for n in nums):
        left, top = nums[0] * width, nums[1] * height
        right, bottom = nums[2] * width, nums[3] * height
    else:
        left, top, right, bottom = nums
    box_left = max(0, int(round(left)))
    box_top = max(0, int(round(top)))
    box_right = min(width, int(round(right)))
    box_bottom = min(height, int(round(bottom)))
    if box_right - box_left < 16 or box_bottom - box_top < 16:
        raise VisionError(
            "invalid_argument",
            f"crop 区域过小（{box_right - box_left}x{box_bottom - box_top}）: {spec!r}",
        )
    return box_left, box_top, box_right, box_bottom


def apply_crop(image_bytes: bytes, crop: str | None, max_edge: int) -> bytes:
    """按 crop 参数裁剪分析帧，并确保长边不超过 max_edge；无裁剪时原样返回。"""
    normalized = validate_crop_spec(crop)
    if normalized is None:
        return image_bytes
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as exc:  # noqa: BLE001
        raise VisionError("unsupported_format", f"无法识别图片内容: {exc}")
    img = img.convert("RGB")
    box = resolve_crop_box(normalized, img.width, img.height)
    img = img.crop(box)
    width, height = img.size
    scale = min(1.0, max_edge / max(width, height))
    if scale < 1.0:
        img = img.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS
        )
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=90)
    return out.getvalue()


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
    duration = probe_duration(
        ffmpeg, str(p), timeout=float(cfg.video.probe_timeout)
    )

    target = frames or cfg.video.max_frames
    target = max(1, min(target, cfg.video.hard_max_frames))
    vf = _build_filter(strategy, duration, target, cfg.image.max_edge)

    tmp_root = Path(cfg.paths.temp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        pattern = str(Path(tmpdir) / "frame_%04d.png")

        def run_filter(filter_expr: str) -> tuple[subprocess.CompletedProcess, list[Path]]:
            command = [
                ffmpeg,
                "-y",
                "-i",
                str(p),
                "-vf",
                filter_expr,
                "-fps_mode",
                "vfr",
                "-frames:v",
                str(target),
                pattern,
            ]
            try:
                proc = subprocess.run(
                    command,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=float(cfg.video.extract_timeout),
                )
            except subprocess.TimeoutExpired:
                raise VisionError(
                    "timeout",
                    f"视频抽帧超时（{cfg.video.extract_timeout}s，策略 {strategy}）",
                )
            return proc, sorted(Path(tmpdir).glob("frame_*.png"))

        proc, files = run_filter(vf)
        if not files and strategy == "scene":
            # 画面几乎无变化时 scene 检测可能一帧都抽不到，退回均匀抽帧
            vf = _build_filter("uniform", duration, target, cfg.image.max_edge)
            proc, files = run_filter(vf)
        if not files:
            raise VisionError(
                "unsupported_format",
                f"未能抽取到视频帧: {proc.stderr[-500:]}",
            )
        return [prepare_image(f.read_bytes(), cfg.image.max_edge) for f in files]
