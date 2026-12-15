"""视频全帧变化索引与候选关键帧选择。

`index` 与 `smart` 模式共用本模块：

- ``scan_video``：一次 ffmpeg 解码，得到全帧轻量差分索引（不保存图片）；
- ``select_candidates``：纯逻辑候选选择（不依赖 ffmpeg，便于离线测试）；
- ``ensure_index`` / ``ensure_candidates``：缓存读写、原子替换、刷新；
- ``ensure_frame_file``：按需从原视频提取分析帧并缓存；
- ``build_index_report``：``index`` 模式的纯文本报告。

缓存布局（位于 ``cfg.paths.data_dir`` 下）::

    videos/<cache_key>/
      manifest.json
      index.jsonl
      candidates.json
      frames/
      results.jsonl
"""

from __future__ import annotations

import hashlib
import json
import operator
import os
import re
import subprocess
import tempfile
import threading
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .config import Config
from .errors import VisionError
from .video_utils import extract_frame_jpeg, ffmpeg_exe, format_timestamp, probe_media

# 索引算法版本（改动扫描/差分口径时必须递增，用于缓存失效）
INDEX_ALGO_VERSION = "video-index/1"
CANDIDATE_ALGO_VERSION = "video-candidates/1"

_SCAN_FPS_MODE = "passthrough"

_REASON_ORDER = {
    "scene_boundary": 0,
    "change_start": 1,
    "change_end": 2,
    "change_dense": 3,
    "gap_fill": 4,
    "baseline": 5,
}


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameSample:
    """一帧的轻量索引样本。"""

    n: int
    t: float
    d: float

    def to_dict(self) -> dict:
        return {"n": self.n, "t": self.t, "d": self.d}

    @classmethod
    def from_dict(cls, raw: dict) -> "FrameSample":
        return cls(n=int(raw["n"]), t=float(raw["t"]), d=float(raw["d"]))


@dataclass(frozen=True)
class Candidate:
    """候选关键帧。"""

    n: int
    t: float
    d: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"n": self.n, "t": self.t, "d": self.d, "reasons": list(self.reasons)}


@dataclass
class CandidateSelection:
    """候选选择结果与覆盖统计。"""

    candidates: list[Candidate]
    threshold: float
    median: float
    mad: float
    change_segments: list[tuple[int, int]]
    spikes: list[int]
    coverage: dict
    budget_exceeded: bool
    warnings: list[str]

    @property
    def total_frames(self) -> int:
        return int(self.coverage.get("total_frames", 0))

    @property
    def candidate_count(self) -> int:
        return len(self.candidates)


@dataclass
class IndexState:
    """某个视频的索引缓存状态。"""

    path: Path
    cache_key: str
    cache_dir: Path
    manifest: dict
    frames: list[FrameSample]
    duration: float
    width: int | None
    height: int | None
    fps: float | None
    hit: bool
    scan_seconds: float
    ffmpeg: str

    @property
    def index_path(self) -> Path:
        return self.cache_dir / "index.jsonl"

    @property
    def candidates_path(self) -> Path:
        return self.cache_dir / "candidates.json"

    @property
    def frames_dir(self) -> Path:
        return self.cache_dir / "frames"

    @property
    def results_path(self) -> Path:
        return self.cache_dir / "results.jsonl"

    @property
    def total_frames(self) -> int:
        return len(self.frames)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _data_dir(cfg: Config) -> Path:
    raw = Path(str(cfg.paths.data_dir or ".public-eye/data")).expanduser()
    if not raw.is_absolute():
        raw = Path.cwd() / raw
    return raw


def gray_size(diff_scale: int) -> tuple[int, int]:
    """扫描灰度帧尺寸：宽度由配置决定，高度按 16:9 规则定。"""
    width = max(8, int(diff_scale))
    height = max(1, round(width * 9 / 16))
    return width, height


def compute_cache_key(path: Path, cfg: Config) -> str:
    """缓存键 = 规范化路径 + 大小 + mtime + 算法版本 + 扫描参数。"""
    try:
        stat = path.stat()
    except OSError as exc:
        raise VisionError("file_not_found", f"无法读取视频文件信息: {path} ({exc})")
    diff_scale = int(cfg.video.index.diff_scale)
    payload = {
        "path": os.path.normcase(str(path.resolve())),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "algo_version": INDEX_ALGO_VERSION,
        "scan": {
            "diff_scale": diff_scale,
            "gray": list(gray_size(diff_scale)),
            "fps_mode": _SCAN_FPS_MODE,
        },
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _atomic_write_text(path: Path, text: str) -> None:
    """写入临时文件后原子替换，避免中断留下不完整文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> dict | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    count = len(ordered)
    mid = count // 2
    if count % 2:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) / 2.0


# ---------------------------------------------------------------------------
# 候选选择（纯逻辑）
# ---------------------------------------------------------------------------


def select_candidates(
    frames: Sequence[FrameSample],
    *,
    max_gap_seconds: float = 1.0,
    dynamic_fps: float = 2.0,
    diff_threshold: float | None = None,
    diff_mad_k: float = 4.0,
    candidate_budget: int = 0,
) -> CandidateSelection:
    """根据全帧差分索引选出候选关键帧，并计算覆盖统计。

    保真规则：
    - 变化段保留首帧、尾帧并按 ``dynamic_fps`` 补中间帧；
    - 场景边界（差分尖峰）保留尖峰帧及其前后帧；
    - 稳态长段只留基线：按 ``max_gap_seconds`` 时间桶每桶至少一帧，
      并收紧相邻候选间隔不超过该值；
    - 候选默认不设上限；配置了 ``candidate_budget`` 且超限时，
      不删除基线覆盖与场景边界，只在警告中报告超预算。
    """
    ordered = sorted(frames, key=lambda f: (f.t, f.n))
    warnings: list[str] = []
    if not ordered:
        coverage = {
            "total_frames": 0,
            "candidate_count": 0,
            "candidate_ratio": 0.0,
            "change_segments": 0,
            "spikes": 0,
            "max_gap_limit": float(max_gap_seconds),
            "max_gap_actual": 0.0,
            "bucket_count": 0,
            "covered_buckets": 0,
            "coverage_ratio": 1.0,
            "uncovered_buckets": [],
            "gap_violations": [],
            "budget_exceeded": False,
        }
        return CandidateSelection(
            candidates=[],
            threshold=0.0,
            median=0.0,
            mad=0.0,
            change_segments=[],
            spikes=[],
            coverage=coverage,
            budget_exceeded=False,
            warnings=["视频没有可用帧"],
        )

    times = [f.t for f in ordered]
    diffs = [f.d for f in ordered]
    median = _median(diffs)
    mad = _median([abs(d - median) for d in diffs])
    if diff_threshold is None:
        threshold = median + float(diff_mad_k) * mad
    else:
        threshold = float(diff_threshold)
    # 避免阈值为 0 时任何微小噪声都被当成变化
    threshold = max(threshold, 1e-6)

    gap_limit = max(0.001, float(max_gap_seconds))
    fps = float(dynamic_fps) if dynamic_fps and dynamic_fps > 0 else 0.0

    reasons: dict[int, list[str]] = {}
    frame_by_n = {f.n: f for f in ordered}

    def add(frame: FrameSample, reason: str) -> None:
        bucket = reasons.setdefault(frame.n, [])
        if reason not in bucket:
            bucket.append(reason)
        bucket.sort(key=lambda r: _REASON_ORDER.get(r, 99))

    is_change = [d > threshold for d in diffs]

    # 变化段：连续超过阈值的帧
    change_segments: list[tuple[int, int]] = []
    idx = 0
    while idx < len(ordered):
        if is_change[idx]:
            end = idx
            while end + 1 < len(ordered) and is_change[end + 1]:
                end += 1
            change_segments.append((idx, end))
            idx = end + 1
        else:
            idx += 1

    for start, end in change_segments:
        add(ordered[start], "change_start")
        add(ordered[end], "change_end")
        if fps > 0 and end > start:
            step = 1.0 / fps
            next_t = times[start] + step
            for pos in range(start + 1, end):
                if times[pos] >= next_t - 1e-9:
                    add(ordered[pos], "change_dense")
                    next_t = times[pos] + step

    # 场景边界（差分尖峰）：局部极大且显著高于阈值与邻域
    spikes: list[int] = []
    for pos, diff in enumerate(diffs):
        if not is_change[pos]:
            continue
        prev_diff = diffs[pos - 1] if pos > 0 else 0.0
        next_diff = diffs[pos + 1] if pos + 1 < len(diffs) else 0.0
        neighbour = max(prev_diff, next_diff)
        if (
            diff >= prev_diff
            and diff >= next_diff
            and diff >= 2.0 * threshold
            and diff > 1.5 * neighbour
        ):
            spikes.append(pos)
            for near in (pos - 1, pos, pos + 1):
                if 0 <= near < len(ordered):
                    add(ordered[near], "scene_boundary")

    # 时间桶基线覆盖：每桶至少一帧
    t_start = times[0]
    t_last = times[-1]
    bucket_count = int((t_last - t_start) // gap_limit) + 1
    bucket_count = max(1, bucket_count)
    bucket_ranges: list[tuple[float, float]] = [
        (t_start + k * gap_limit, t_start + (k + 1) * gap_limit) for k in range(bucket_count)
    ]

    for lo, hi in bucket_ranges:
        lo_pos = bisect_left(times, lo)
        hi_pos = bisect_left(times, hi)
        if lo_pos >= hi_pos:
            continue
        if any(ordered[pos].n in reasons for pos in range(lo_pos, hi_pos)):
            continue
        mid = (lo + hi) / 2.0
        best = min(
            range(lo_pos, hi_pos),
            key=lambda pos: (abs(times[pos] - mid), times[pos]),
        )
        add(ordered[best], "baseline")

    # 收紧：任意相邻候选间隔不超过 max_gap_seconds
    def enforce_gap() -> list[tuple[float, float]]:
        violations: set[tuple[float, float]] = set()
        guard = 0
        while guard <= len(ordered) + 2:
            guard += 1
            cand_times = sorted(frame_by_n[n].t for n in reasons)
            points = [t_start] + cand_times + [t_last]
            added = False
            for left, right in zip(points, points[1:]):
                if right - left <= gap_limit + 1e-6:
                    continue
                mid = (left + right) / 2.0
                lo_pos = bisect_left(times, left)
                hi_pos = bisect_right(times, right)
                best: tuple[float, int] | None = None
                for pos in range(lo_pos, hi_pos):
                    if ordered[pos].n in reasons:
                        continue
                    distance = abs(times[pos] - mid)
                    if best is None or distance < best[0]:
                        best = (distance, pos)
                if best is not None:
                    add(ordered[best[1]], "gap_fill")
                    added = True
                    break
                violations.add((round(left, 6), round(right, 6)))
            if not added:
                return sorted(violations)
        return sorted(violations)

    gap_violations = enforce_gap()

    candidates = [
        Candidate(
            n=frame.n,
            t=frame.t,
            d=frame.d,
            reasons=tuple(reasons[frame.n]),
        )
        for frame in ordered
        if frame.n in reasons
    ]
    candidates.sort(key=lambda c: (c.t, c.n))

    cand_times = [c.t for c in candidates]
    points = [t_start] + cand_times + [t_last]
    max_gap_actual = max((right - left for left, right in zip(points, points[1:])), default=0.0)

    uncovered_buckets: list[list[float]] = []
    covered_buckets = 0
    for lo, hi in bucket_ranges:
        has_any = any(lo - 1e-9 <= t < hi for t in cand_times)
        if has_any:
            covered_buckets += 1
        else:
            uncovered_buckets.append([round(lo, 4), round(hi, 4)])

    budget_exceeded = False
    if int(candidate_budget) > 0 and len(candidates) > int(candidate_budget):
        budget_exceeded = True
        warnings.append(
            f"候选帧 {len(candidates)} 超过预算 {int(candidate_budget)}："
            "按保真约束未裁剪任何候选（基线覆盖与场景边界必须保留）；"
            "如需减少，请放宽 video.index.max_gap_seconds、提高 dynamic_fps，"
            "或在 smart 中用 start_sec/end_sec 限定分析范围"
        )
    if gap_violations:
        warnings.append(
            "以下区间相邻候选间隔超过 max_gap_seconds（区间内没有可补的帧）："
            + ", ".join(f"{format_timestamp(a)}-{format_timestamp(b)}" for a, b in gap_violations)
        )
    if uncovered_buckets:
        warnings.append(
            "以下时间桶没有候选帧（桶内无视频帧）："
            + ", ".join(f"{format_timestamp(a)}-{format_timestamp(b)}" for a, b in uncovered_buckets)
        )

    total = len(ordered)
    coverage = {
        "total_frames": total,
        "candidate_count": len(candidates),
        "candidate_ratio": (len(candidates) / total) if total else 0.0,
        "change_segments": len(change_segments),
        "spikes": len(spikes),
        "max_gap_limit": gap_limit,
        "max_gap_actual": round(max_gap_actual, 4),
        "bucket_count": bucket_count,
        "covered_buckets": covered_buckets,
        "coverage_ratio": (covered_buckets / bucket_count) if bucket_count else 1.0,
        "uncovered_buckets": uncovered_buckets,
        "gap_violations": [[round(a, 4), round(b, 4)] for a, b in gap_violations],
        "candidate_budget": int(candidate_budget),
        "budget_exceeded": budget_exceeded,
    }
    return CandidateSelection(
        candidates=candidates,
        threshold=round(threshold, 6),
        median=round(median, 6),
        mad=round(mad, 6),
        change_segments=change_segments,
        spikes=spikes,
        coverage=coverage,
        budget_exceeded=budget_exceeded,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# 全帧扫描
# ---------------------------------------------------------------------------


def scan_video(
    ffmpeg: str,
    path: str,
    diff_scale: int = 64,
    *,
    scan_timeout: float | None = None,
    probe_timeout: float = 15.0,
) -> dict:
    """一次 ffmpeg 扫描全视频，返回逐帧差分（不保存 raw frames）。

    逐帧读取、逐帧计算差分；只保存上一帧和 ``diffs`` 列表。总超时由看门狗
    在读取过程中 kill ffmpeg，避免管道卡死时无法中断。
    """
    width, height = gray_size(diff_scale)
    frame_bytes = width * height
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "info",
        "-i",
        path,
        "-an",
        "-sn",
        "-dn",
        "-vf",
        f"showinfo,scale={width}:{height},format=gray",
        "-fps_mode",
        _SCAN_FPS_MODE,
        "-f",
        "rawvideo",
        "-",
    ]
    started = time.perf_counter()
    try:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as exc:
        raise VisionError("video_scan_failed", f"无法启动 ffmpeg: {exc}")

    pts_values: list[float | None] = []
    info: dict = {"width": None, "height": None}
    tail_lines: list[str] = []

    def _read_stderr() -> None:
        stream = proc.stderr
        if stream is None:
            return
        for raw_line in stream:
            line = raw_line.decode("utf-8", "replace")
            stripped = line.rstrip()
            if stripped:
                tail_lines.append(stripped)
                if len(tail_lines) > 30:
                    del tail_lines[0]
            if "pts_time" not in stripped:
                continue
            match = re.search(r"pts_time:\s*(-?\d+(?:\.\d+)?)", stripped)
            pts_values.append(float(match.group(1)) if match else None)
            if info["width"] is None:
                size_match = re.search(r"\bs:(\d+)x(\d+)\b", stripped)
                if size_match:
                    info["width"] = int(size_match.group(1))
                    info["height"] = int(size_match.group(2))

    timed_out = threading.Event()
    timer: threading.Timer | None = None
    if scan_timeout and float(scan_timeout) > 0:

        def _on_timeout() -> None:
            if proc.poll() is not None:
                return
            timed_out.set()
            try:
                proc.kill()
            except OSError:
                pass

        timer = threading.Timer(float(scan_timeout), _on_timeout)
        timer.daemon = True
        timer.start()

    reader: threading.Thread | None = None
    diffs: list[float] = []
    try:
        reader = threading.Thread(target=_read_stderr, daemon=True)
        reader.start()

        previous: bytes | None = None
        stdout = proc.stdout
        if stdout is not None:
            while True:
                chunk = stdout.read(frame_bytes)
                if len(chunk) < frame_bytes:
                    break
                if previous is None:
                    diff = 0.0
                else:
                    total = sum(map(abs, map(operator.sub, previous, chunk)))
                    # 平均绝对差归一化到 0-1
                    diff = total / (frame_bytes * 255.0)
                diffs.append(diff)
                previous = chunk
            stdout.close()
        proc.wait()
    finally:
        if timer is not None:
            timer.cancel()
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        if reader is not None:
            reader.join(timeout=5)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    scan_seconds = time.perf_counter() - started
    if timed_out.is_set():
        raise VisionError(
            "timeout", f"视频全帧扫描超时（>{float(scan_timeout):g}s）"
        )
    if proc.returncode not in (0, None) and not diffs:
        detail = " | ".join(tail_lines[-5:])
        raise VisionError(
            "video_scan_failed",
            f"ffmpeg 扫描失败（返回码 {proc.returncode}）: {detail}",
        )
    if not diffs:
        detail = " | ".join(tail_lines[-5:])
        raise VisionError(
            "video_scan_failed",
            f"未能从视频解码出任何帧（可能不是有效视频文件）: {detail}",
        )

    media = probe_media(ffmpeg, path, timeout=probe_timeout)
    duration = media.get("duration") or 0.0
    frame_count = len(diffs)
    fps = (frame_count / duration) if duration > 0 else None

    frames: list[FrameSample] = []
    last_t = 0.0
    for pos, diff in enumerate(diffs):
        t_value = pts_values[pos] if pos < len(pts_values) else None
        if t_value is None:
            t_value = (pos / fps) if fps else float(pos)
        if pos > 0 and t_value < last_t:
            t_value = last_t
        last_t = t_value
        frames.append(FrameSample(n=pos, t=round(t_value, 6), d=round(diff, 6)))

    video_width = info["width"] or media.get("width")
    video_height = info["height"] or media.get("height")
    return {
        "frames": frames,
        "duration": duration,
        "width": video_width,
        "height": video_height,
        "fps": fps,
        "frame_count": frame_count,
        "scan_seconds": round(scan_seconds, 3),
        "diff_scale": int(diff_scale),
        "gray": [width, height],
    }


# ---------------------------------------------------------------------------
# 缓存读写
# ---------------------------------------------------------------------------


def _manifest_scan(cfg: Config) -> dict:
    diff_scale = int(cfg.video.index.diff_scale)
    return {
        "diff_scale": diff_scale,
        "gray": list(gray_size(diff_scale)),
        "fps_mode": _SCAN_FPS_MODE,
    }


def _index_jsonl(frames: Iterable[FrameSample]) -> str:
    return "".join(
        json.dumps({"n": f.n, "t": f.t, "d": f.d}, ensure_ascii=False) + "\n" for f in frames
    )


def _read_index_jsonl(path: Path) -> list[FrameSample] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    frames: list[FrameSample] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            data = json.loads(line)
            frames.append(FrameSample.from_dict(data))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None
    return frames


def ensure_index(
    path: str,
    cfg: Config,
    *,
    refresh: bool = False,
    ffmpeg: str | None = None,
) -> IndexState:
    """确保视频索引存在（命中缓存则复用），返回索引状态。"""
    source = Path(path).expanduser()
    if not source.is_file():
        raise VisionError("file_not_found", f"文件不存在: {path}")
    ffmpeg_path = ffmpeg or ffmpeg_exe(cfg)
    cache_key = compute_cache_key(source, cfg)
    cache_dir = _data_dir(cfg) / "videos" / cache_key
    manifest_path = cache_dir / "manifest.json"
    index_path = cache_dir / "index.jsonl"

    if refresh:
        # 刷新时重建索引与候选/拼图缓存；分析帧与结果按内容键复用
        for stale in (manifest_path, index_path, cache_dir / "candidates.json"):
            try:
                stale.unlink()
            except OSError:
                pass

    scan_params = _manifest_scan(cfg)
    manifest = _read_json(manifest_path) if manifest_path.is_file() else None
    cached_frames = None
    if (
        not refresh
        and manifest is not None
        and manifest.get("algo_version") == INDEX_ALGO_VERSION
        and manifest.get("scan") == scan_params
        and manifest.get("cache_key") == cache_key
        and index_path.is_file()
    ):
        cached_frames = _read_index_jsonl(index_path)
        if cached_frames is not None and len(cached_frames) != int(
            manifest.get("frame_count") or -1
        ):
            cached_frames = None

    if cached_frames is not None and manifest is not None:
        return IndexState(
            path=source,
            cache_key=cache_key,
            cache_dir=cache_dir,
            manifest=manifest,
            frames=cached_frames,
            duration=_duration_from_manifest(manifest, cached_frames),
            width=_optional_int((manifest.get("video") or {}).get("width")),
            height=_optional_int((manifest.get("video") or {}).get("height")),
            fps=_optional_float((manifest.get("video") or {}).get("fps")),
            hit=True,
            scan_seconds=float(manifest.get("scan_seconds") or 0.0),
            ffmpeg=ffmpeg_path,
        )

    scan = scan_video(
        ffmpeg_path,
        str(source),
        int(cfg.video.index.diff_scale),
        scan_timeout=cfg.video.index.scan_timeout,
        probe_timeout=float(cfg.video.probe_timeout),
    )
    frames: list[FrameSample] = scan["frames"]
    stat = source.stat()
    manifest = {
        "cache_key": cache_key,
        "algo_version": INDEX_ALGO_VERSION,
        "source": {
            "path": str(source.resolve()),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        },
        "video": {
            "duration": float(scan.get("duration") or 0.0),
            "width": scan.get("width"),
            "height": scan.get("height"),
            "fps": scan.get("fps"),
        },
        "frame_count": len(frames),
        "scan": scan_params,
        "scan_seconds": scan.get("scan_seconds"),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(index_path, _index_jsonl(frames))
    _atomic_write_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2))
    return IndexState(
        path=source,
        cache_key=cache_key,
        cache_dir=cache_dir,
        manifest=manifest,
        frames=frames,
        duration=float(scan.get("duration") or 0.0),
        width=scan.get("width"),
        height=scan.get("height"),
        fps=scan.get("fps"),
        hit=False,
        scan_seconds=float(scan.get("scan_seconds") or 0.0),
        ffmpeg=ffmpeg_path,
    )


def _optional_int(value) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _optional_float(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _duration_from_manifest(manifest: dict, frames: Sequence[FrameSample]) -> float:
    duration = _optional_float((manifest.get("video") or {}).get("duration")) or 0.0
    if duration <= 0 and frames:
        duration = frames[-1].t
    return duration


# ---------------------------------------------------------------------------
# 候选缓存
# ---------------------------------------------------------------------------


def candidate_params(cfg: Config) -> dict:
    index_cfg = cfg.video.index
    return {
        "max_gap_seconds": float(index_cfg.max_gap_seconds),
        "dynamic_fps": float(index_cfg.dynamic_fps),
        "diff_threshold": (
            float(index_cfg.diff_threshold) if index_cfg.diff_threshold is not None else None
        ),
        "diff_mad_k": float(index_cfg.diff_mad_k),
        "candidate_budget": int(index_cfg.candidate_budget),
    }


def _candidate_doc(selection: CandidateSelection, params: dict) -> dict:
    return {
        "algo_version": CANDIDATE_ALGO_VERSION,
        "params": params,
        "threshold": selection.threshold,
        "median": selection.median,
        "mad": selection.mad,
        "candidates": [c.to_dict() for c in selection.candidates],
        "coverage": selection.coverage,
        "warnings": selection.warnings,
    }


def _candidate_selection_from_doc(doc: dict) -> CandidateSelection:
    raw_candidates = doc.get("candidates") or []
    candidates = [
        Candidate(
            n=int(item["n"]),
            t=float(item["t"]),
            d=float(item.get("d", 0.0)),
            reasons=tuple(str(r) for r in item.get("reasons") or []),
        )
        for item in raw_candidates
    ]
    coverage = doc.get("coverage") or {}
    return CandidateSelection(
        candidates=candidates,
        threshold=float(doc.get("threshold", 0.0)),
        median=float(doc.get("median", 0.0)),
        mad=float(doc.get("mad", 0.0)),
        change_segments=[],
        spikes=[],
        coverage=coverage,
        budget_exceeded=bool(coverage.get("budget_exceeded", False)),
        warnings=[str(w) for w in doc.get("warnings") or []],
    )


def ensure_candidates(
    state: IndexState,
    cfg: Config,
    *,
    force: bool = False,
) -> tuple[CandidateSelection, bool]:
    """确保候选清单存在；返回 (候选结果, 是否命中缓存)。"""
    params = candidate_params(cfg)
    path = state.candidates_path
    if not force and path.is_file():
        doc = _read_json(path)
        if (
            doc is not None
            and doc.get("algo_version") == CANDIDATE_ALGO_VERSION
            and doc.get("params") == params
            and doc.get("cache_key") == state.cache_key
        ):
            try:
                return _candidate_selection_from_doc(doc), True
            except (KeyError, TypeError, ValueError):
                pass
    selection = select_candidates(
        state.frames,
        max_gap_seconds=params["max_gap_seconds"],
        dynamic_fps=params["dynamic_fps"],
        diff_threshold=params["diff_threshold"],
        diff_mad_k=params["diff_mad_k"],
        candidate_budget=params["candidate_budget"],
    )
    doc = _candidate_doc(selection, params)
    doc["cache_key"] = state.cache_key
    _atomic_write_text(path, json.dumps(doc, ensure_ascii=False, indent=2))
    return selection, False


# ---------------------------------------------------------------------------
# 按需抽帧
# ---------------------------------------------------------------------------


def frame_file_name(frame: FrameSample, edge: int) -> str:
    return f"frame_{frame.n:06d}_t{int(round(frame.t * 1000)):010d}_e{int(edge)}.jpg"


def ensure_frame_file(
    state: IndexState,
    frame: FrameSample,
    edge: int,
    *,
    timeout: float | None = 30.0,
) -> tuple[bytes, Path]:
    """按需从原视频提取一帧并缓存到 frames/，返回 (JPEG 字节, 文件路径)。"""
    target = state.frames_dir / frame_file_name(frame, edge)
    if target.is_file():
        try:
            data = target.read_bytes()
            if data:
                return data, target
        except OSError:
            pass
    data = extract_frame_jpeg(
        state.ffmpeg, str(state.path), frame.t, int(edge), timeout=timeout
    )
    atomic_write_bytes(target, data)
    return data, target


# ---------------------------------------------------------------------------
# index 模式报告
# ---------------------------------------------------------------------------


def format_coverage_lines(selection: CandidateSelection) -> list[str]:
    coverage = selection.coverage
    total = int(coverage.get("total_frames", 0) or 0)
    count = int(coverage.get("candidate_count", 0) or 0)
    ratio = float(coverage.get("candidate_ratio", 0.0) or 0.0)
    max_gap_limit = float(coverage.get("max_gap_limit", 0.0) or 0.0)
    max_gap_actual = float(coverage.get("max_gap_actual", 0.0) or 0.0)
    buckets = int(coverage.get("bucket_count", 0) or 0)
    covered = int(coverage.get("covered_buckets", 0) or 0)
    coverage_ratio = float(coverage.get("coverage_ratio", 1.0) or 0.0)
    lines = [
        f"候选关键帧: {count} / {total}（{ratio * 100:.1f}%）",
        f"变化段: {int(coverage.get('change_segments', 0) or 0)}，场景边界尖峰: {int(coverage.get('spikes', 0) or 0)}",
        f"最大时间间隔: {max_gap_actual:.3f}s（上限 {max_gap_limit:.3f}s）",
        f"时间桶覆盖: {covered} / {buckets}（{coverage_ratio * 100:.1f}%）",
    ]
    uncovered = coverage.get("uncovered_buckets") or []
    if uncovered:
        lines.append(
            "未覆盖时间桶: "
            + ", ".join(
                f"{format_timestamp(float(a))}-{format_timestamp(float(b))}" for a, b in uncovered
            )
        )
    violations = coverage.get("gap_violations") or []
    if violations:
        lines.append(
            "间隔超限区间: "
            + ", ".join(
                f"{format_timestamp(float(a))}-{format_timestamp(float(b))}"
                for a, b in violations
            )
        )
    if coverage.get("budget_exceeded"):
        lines.append("候选预算: 已超限（未裁剪候选帧，详见警告）")
    else:
        budget = (coverage.get("candidate_budget") or 0)
        lines.append("候选预算: " + (f"{budget}" if budget else "未限制"))
    if selection.warnings:
        for warning in selection.warnings:
            lines.append(f"警告: {warning}")
    else:
        lines.append("警告: 无")
    return lines


def build_index_report(path: str, cfg: Config, *, refresh: bool = False) -> str:
    """``index`` 模式：建立/复用全帧索引与候选清单，不调用模型。"""
    state = ensure_index(path, cfg, refresh=refresh)
    selection, candidates_hit = ensure_candidates(state, cfg, force=refresh)

    lines = ["【视频变化索引】（index 模式，不调用模型）"]
    lines.append(f"视频: {state.path}")
    duration = state.duration or (state.frames[-1].t if state.frames else 0.0)
    size_text = ""
    if state.width and state.height:
        size_text = f"，分辨率 {state.width}x{state.height}"
    lines.append(
        f"总帧数: {state.total_frames}，时长: {duration:.2f}s{size_text}"
        + (f"，平均帧率: {state.fps:.2f}fps" if state.fps else "")
    )
    if state.hit:
        lines.append(
            f"索引缓存: 命中（{state.cache_dir}，建立于 {state.manifest.get('created_at', '未知')}，"
            f"上次扫描耗时 {state.scan_seconds:.2f}s）"
        )
    else:
        lines.append(f"索引缓存: 新建（{state.cache_dir}，扫描耗时 {state.scan_seconds:.2f}s）")
    if candidates_hit:
        lines.append("候选清单: 命中缓存")
    else:
        lines.append("候选清单: 已重算")
    lines.append(
        f"扫描参数: 灰度 {state.manifest.get('scan', {}).get('gray')}，"
        f"差分阈值: {selection.threshold:.6f}（median={selection.median:.6f}, MAD={selection.mad:.6f}）"
    )
    lines.append(f"索引文件: {state.index_path}")
    lines.append(f"候选文件: {state.candidates_path}")
    lines.extend(format_coverage_lines(selection))
    frame_edge = max(64, int(cfg.video.smart.frame_edge))
    cached_current, cached_total = _cached_frame_stats(state.frames_dir, frame_edge)
    if cached_total:
        lines.append(
            f"分析帧: 已缓存 {cached_current} 帧（长边 e{frame_edge}；"
            f"frames/ 共 {cached_total} 个文件）"
        )
    else:
        lines.append(
            f"分析帧: 尚未生成（仅索引与候选清单；smart 模式会按需提取至 {state.frames_dir}）"
        )
    return "\n".join(lines)


def _cached_frame_stats(frames_dir: Path, edge: int) -> tuple[int, int]:
    """统计 frames/ 中当前长边与全部缓存图片数量（容错）。"""
    try:
        files = [p for p in frames_dir.glob("*.jpg") if p.is_file()]
    except OSError:
        return 0, 0
    suffix = f"_e{int(edge)}.jpg"
    return sum(1 for p in files if p.name.endswith(suffix)), len(files)
