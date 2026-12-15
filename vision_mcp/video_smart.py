"""video smart 模式：索引 → 算法候选/记忆 → 分组画面观察 → 返回证据。

设计取舍：
- 默认不让 VLM 做选帧、规划、跨组总结或最终回答；小 VLM 只输出画面事实证据；
- 默认证据模式不依赖问题，也不把 OCR/ASR/历史记忆注入画面提示，这些信息与
  分组观察一起返回给主 LLM，由主 LLM 做检索、推理和最终回答；
- ``summarize=True`` 保留旧的“分组 prompt + VLM 汇总”兼容模式；
- 分组证据按「视频缓存键 + 帧集合/组范围 + prompt 版本」写入 ``results.jsonl``，
  默认证据模式跨问题复用；兼容汇总模式继续包含问题键；
- 模型异常统一转成 ``VisionError``；部分批次失败在返回中标注，全部失败则抛出。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import video_channels
from .config import Config
from .errors import VisionError
from .prompts import (
    SMART_OBSERVATION_PROMPT_VERSION,
    SMART_SEGMENT_PROMPT_VERSION,
    SMART_SUMMARY_PROMPT_VERSION,
    build_observation_prompt,
    build_segment_prompt,
    build_summary_prompt,
)
from .video_channels import OCR_ALGO_VERSION, transcript_for_range
from .video_index import (
    Candidate,
    FrameSample,
    IndexState,
    _atomic_write_text,
    ensure_candidates,
    ensure_frame_file,
    ensure_index,
    frame_file_name,
)
from .video_memory import (
    dedup_signatures,
    extract_keywords,
    frame_signature,
    load_memory_cards,
    merge_ranges,
    search_memory,
)
from .video_utils import (
    apply_crop,
    even_pick,
    format_timestamp,
    hash_key,
    validate_crop_spec,
)
from .vlm import call_vlm_labeled, call_vlm_text, output_boost_events, think_unsupported


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------


def plan_batches(frames: Sequence, batch_frames: int) -> list[list]:
    """按时间顺序切分批次，每批不超过 batch_frames 帧。"""
    size = max(1, int(batch_frames))
    values = list(frames)
    return [values[i : i + size] for i in range(0, len(values), size)]


# ---------------------------------------------------------------------------
# 结果缓存（results.jsonl）
# ---------------------------------------------------------------------------


def load_ok_results(path: Path) -> dict[str, dict]:
    """读取 results.jsonl，返回 key → 最新成功记录。坏行忽略。"""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return {}
    results: dict[str, dict] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        key = record.get("key")
        if key and record.get("status") == "ok":
            results[str(key)] = record
    return results


def append_result(path: Path, record: dict) -> None:
    """追加一条结果记录（原子写，避免中断留下不完整 JSON）。"""
    existing = ""
    if path.is_file():
        try:
            existing = path.read_text(encoding="utf-8")
        except OSError:
            existing = ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    line = json.dumps(record, ensure_ascii=False) + "\n"
    _atomic_write_text(path, existing + line)


# ---------------------------------------------------------------------------
# 时间范围与候选池
# ---------------------------------------------------------------------------


def video_duration(state: IndexState) -> float:
    if state.duration and state.duration > 0:
        return float(state.duration)
    return float(state.frames[-1].t) if state.frames else 0.0


def resolve_time_range(
    state: IndexState,
    start_sec: float | None,
    end_sec: float | None,
) -> tuple[float, float]:
    """校验并解析 smart 的分析时间范围。"""
    duration = video_duration(state)
    start = 0.0 if start_sec is None else float(start_sec)
    end = duration if end_sec is None else float(end_sec)
    if start < 0:
        raise VisionError("invalid_argument", f"start_sec 必须 >= 0，当前 {start_sec}")
    if end < 0:
        raise VisionError("invalid_argument", f"end_sec 必须 >= 0，当前 {end_sec}")
    if duration > 0 and start >= duration:
        raise VisionError(
            "invalid_argument", f"start_sec={start:.3f} 超出视频时长 {duration:.3f}s"
        )
    if duration > 0 and end > duration + 1e-6:
        raise VisionError(
            "invalid_argument", f"end_sec={end:.3f} 超出视频时长 {duration:.3f}s"
        )
    if end <= start:
        raise VisionError(
            "invalid_argument", f"要求 start_sec < end_sec，当前 {start:.3f} - {end:.3f}"
        )
    return start, end


def build_candidate_pool(
    candidates: Sequence[Candidate],
    state: IndexState,
    start: float,
    end: float,
    cfg: Config,
    *,
    subrange: bool,
) -> tuple[list[Candidate], int]:
    """把候选清单限制到时间范围；区间过稀时按 range_dense_fps 从全帧索引补帧。

    返回 (池, 补充帧数)。补充帧只作用于本轮池，不写回 candidates.json，也不改索引。
    """
    pool = [c for c in candidates if start - 1e-9 <= c.t <= end + 1e-9]
    pool.sort(key=lambda c: (c.t, c.n))
    if not subrange:
        return pool, 0

    dense_fps = float(cfg.video.smart.range_dense_fps or 0.0)
    if dense_fps <= 0 or not state.frames:
        return pool, 0

    step = 1.0 / dense_fps
    pool_times = [c.t for c in pool]
    points = [start] + pool_times + [end]
    sparse = len(pool) < 2 or any(
        right - left > step + 1e-6 for left, right in zip(points, points[1:])
    )
    if not sparse:
        return pool, 0

    frame_times = [f.t for f in state.frames]
    existing = {c.n for c in pool}
    added: list[Candidate] = []
    count = int((end - start) / step) + 1
    for k in range(max(1, count + 1)):
        target = start + k * step
        if target > end + 1e-9:
            break
        nearest = _nearest_frame_index(frame_times, target)
        if nearest is None:
            continue
        frame = state.frames[nearest]
        if not (start - 1e-9 <= frame.t <= end + 1e-9):
            continue
        if frame.n in existing:
            continue
        existing.add(frame.n)
        added.append(Candidate(n=frame.n, t=frame.t, d=frame.d, reasons=("range_dense",)))
    if added:
        pool = sorted(pool + added, key=lambda c: (c.t, c.n))
    return pool, len(added)


def _nearest_frame_index(times: Sequence[float], target: float) -> int | None:
    if not times:
        return None
    lo, hi = 0, len(times)
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    candidates = []
    if lo < len(times):
        candidates.append(lo)
    if lo > 0:
        candidates.append(lo - 1)
    if not candidates:
        return None
    return min(candidates, key=lambda idx: (abs(times[idx] - target), times[idx]))


# ---------------------------------------------------------------------------
# 输出上限
# ---------------------------------------------------------------------------


def _output_limit(settings) -> int | None:
    """分组/汇总的输出上限；None 表示不限制（最高）。"""
    value = settings.max_output_tokens
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _limit_text(limit: int | None) -> str:
    return "不限制" if limit is None else str(limit)


# ---------------------------------------------------------------------------
# 分组观察 / 兼容汇总
# ---------------------------------------------------------------------------


def _observation_prompt_payload(
    batch: Sequence[Candidate],
    group_index: int,
    group_total: int,
) -> tuple[str, str, str]:
    start_text = format_timestamp(batch[0].t)
    end_text = format_timestamp(batch[-1].t)
    prompt = build_observation_prompt(
        group_index,
        group_total,
        start_text,
        end_text,
        len(batch),
    )
    return prompt, start_text, end_text


def _group_prompt_payload(
    batch: Sequence[Candidate],
    group_index: int,
    group_total: int,
    question: str,
    *,
    transcript_text: str = "",
    ocr_text: str = "",
    memory_text: str = "",
) -> tuple[str, str, str]:
    """旧兼容模式（summarize=True）的分组 prompt，包含问题/OCR/ASR/记忆。"""
    start_text = format_timestamp(batch[0].t)
    end_text = format_timestamp(batch[-1].t)
    prompt = build_segment_prompt(
        question,
        group_index=group_index,
        group_total=group_total,
        start_text=start_text,
        end_text=end_text,
        frame_count=len(batch),
        transcript_text=transcript_text,
        ocr_text=ocr_text,
        memory_text=memory_text,
    )
    return prompt, start_text, end_text


def _group_cache_key(
    state: IndexState,
    cfg: Config,
    question: str,
    batch: Sequence[Candidate],
    prompt: str,
    *,
    prompt_version: str,
    include_question: bool,
    crop: str | None = None,
    frame_edge: int | None = None,
) -> str:
    payload = {
        "type": "group",
        "video_cache_key": state.cache_key,
        "frames": [c.n for c in batch],
        "range": [round(batch[0].t, 4), round(batch[-1].t, 4)],
        "prompt_version": prompt_version,
        "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
        "model": cfg.backend.model,
        "crop": crop,
        "frame_edge": int(frame_edge) if frame_edge else None,
    }
    if include_question:
        payload["question"] = question.strip()
    return hash_key(payload)


def _summary_cache_key(
    state: IndexState,
    cfg: Config,
    question: str,
    segments: Sequence[dict],
    prompt: str,
) -> str:
    return hash_key(
        {
            "type": "summary",
            "video_cache_key": state.cache_key,
            "question": question.strip(),
            "segments": [
                {
                    "index": seg.get("index"),
                    "range": seg.get("range"),
                    "failed": bool(seg.get("failed", False)),
                    "text": seg.get("text", ""),
                }
                for seg in segments
            ],
            "prompt_version": SMART_SUMMARY_PROMPT_VERSION,
            "prompt_sha": hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16],
            "model": cfg.backend.model,
        }
    )


@dataclass
class GroupResult:
    index: int
    start: float
    end: float
    frames: list[Candidate]
    text: str = ""
    error: str = ""
    cached: bool = False
    ocr_text: str = ""
    asr_text: str = ""
    memory_text: str = ""

    @property
    def failed(self) -> bool:
        return bool(self.error)

    @property
    def range_text(self) -> str:
        return f"{format_timestamp(self.start)} - {format_timestamp(self.end)}"


def _group_evidence_lines(group: GroupResult) -> list[str]:
    """把单个分组的观察、OCR/ASR、帧时间整理成主模型可消费的证据。"""
    status = "缓存命中" if group.cached else "新分析"
    lines = [
        f"【分组 {group.index}】{group.range_text}（{len(group.frames)} 帧；{status}）"
    ]
    if group.failed:
        lines.append(f"观察: 分析失败: {group.error}")
    else:
        lines.append(f"观察: {group.text or '（无）'}")
    if group.frames:
        lines.append(
            "帧时间: " + ", ".join(format_timestamp(cand.t) for cand in group.frames)
        )
    lines.append(f"OCR: {group.ocr_text or '（无）'}")
    lines.append(f"ASR: {group.asr_text or '（无）'}")
    if group.memory_text:
        lines.append(f"历史记忆: {group.memory_text}")
    return lines


# ---------------------------------------------------------------------------
# 预算 / 上下文 / 记忆定位 / 微观重扫
# ---------------------------------------------------------------------------


def estimate_tokens_per_frame(settings) -> int:
    """估算单帧图像 token：像素数/1024，下限 1024（与需求中的模型视觉配置一致）。"""
    configured = int(getattr(settings, "tokens_per_frame", 0) or 0)
    if configured > 0:
        return configured
    edge = max(64, int(settings.frame_edge))
    pixels = edge * edge * 9.0 / 16.0
    return max(1024, int(round(pixels / 1024.0)))


def effective_batch_frames(settings, notes: list[str]) -> int:
    """按模型上下文限制每批帧数，并把限制显式记录到 notes。"""
    batch = max(1, int(settings.batch_frames))
    context = int(settings.context_tokens)
    reserve = int(settings.output_reserve_tokens)
    per_frame = estimate_tokens_per_frame(settings)
    available = max(0, context - reserve)
    max_by_context = max(1, available // per_frame) if per_frame > 0 else batch
    if batch > max_by_context:
        notes.append(
            f"每批帧数受上下文限制：{batch} → {max_by_context}"
            f"（context={context} tokens，约 {per_frame} token/帧，预留 {reserve}）"
        )
        batch = max_by_context
    return batch


def _resolve_budget(
    frames: int | None,
    cfg: Config,
    *,
    duration: float,
    dense_fps: float | None = None,
    range_duration: float | None = None,
) -> tuple[int, str, list[str]]:
    """本轮帧预算：手动 frames > dense_fps 推导 > 按视频时长自动推导 > 配置默认。"""
    settings = cfg.video.smart
    warnings: list[str] = []
    if frames is not None:
        try:
            budget = int(frames)
        except (TypeError, ValueError):
            raise VisionError("invalid_argument", f"frames 必须是正整数，当前 {frames!r}")
        if budget <= 0:
            raise VisionError("invalid_argument", f"frames 必须为正整数，当前 {frames!r}")
        source = f"frames={budget} 手动指定"
    elif dense_fps is not None:
        span = max(0.001, float(range_duration or duration))
        budget = max(1, int(math.ceil(span * float(dense_fps))))
        source = f"dense_fps={dense_fps} × {span:.2f}s → {budget}"
    elif settings.auto_budget:
        auto_fps = max(0.01, float(settings.auto_fps))
        computed = max(1, int(math.ceil(max(0.001, float(duration)) * auto_fps)))
        budget = min(max(computed, int(settings.min_frames)), int(settings.budget_frames))
        source = (
            f"自动：时长 {duration:.2f}s × {auto_fps}fps → {computed}，按上限 "
            f"{int(settings.budget_frames)} / 下限 {int(settings.min_frames)} 取 {budget}"
        )
    else:
        budget = int(settings.budget_frames)
        source = f"配置 budget_frames={budget}"
    if budget <= 0:
        budget = 1
    hard = max(1, int(cfg.video.hard_max_frames))
    if budget > hard:
        warnings.append(
            f"帧预算 {budget} 超过 hard_max_frames={hard}，已截断为 {hard}（显式预算截断）"
        )
        budget = hard
    return budget, source, warnings


def clip_ranges(
    ranges: Sequence[tuple[float, float]], low: float, high: float
) -> list[tuple[float, float]]:
    clipped: list[tuple[float, float]] = []
    for start, end in ranges:
        left = max(float(low), float(start))
        right = min(float(high), float(end))
        if right - left > 1e-6:
            clipped.append((left, right))
    return clipped


def _in_ranges(t: float, ranges: Sequence[tuple[float, float]]) -> bool:
    return any(start - 1e-6 <= t <= end + 1e-6 for start, end in ranges)


def dense_scan_pool(
    state: IndexState, start: float, end: float, dense_fps: float
) -> list[Candidate]:
    """微观重扫：按 dense_fps 从全帧索引直接采样（不经过算法候选与拼图选帧）。"""
    if dense_fps <= 0 or not state.frames:
        return []
    step = 1.0 / float(dense_fps)
    frame_times = [f.t for f in state.frames]
    seen: set[int] = set()
    result: list[Candidate] = []
    count = int((end - start) / step) + 1
    for k in range(max(1, count + 1)):
        target = start + k * step
        if target > end + 1e-9:
            break
        idx = _nearest_frame_index(frame_times, target)
        if idx is None:
            continue
        frame = state.frames[idx]
        if not (start - 1e-9 <= frame.t <= end + 1e-9):
            continue
        if frame.n in seen:
            continue
        seen.add(frame.n)
        result.append(
            Candidate(n=frame.n, t=frame.t, d=frame.d, reasons=("dense_scan",))
        )
    return result


def apply_memory_dense(
    state: IndexState,
    pool: Sequence[Candidate],
    range_start: float,
    range_end: float,
    hit_ranges: Sequence[tuple[float, float]],
    cfg: Config,
) -> tuple[list[Candidate], int]:
    """给文本记忆命中的时间段补充更高密度候选，并给命中段候选打 memory_hit 标记。

    只改变本轮候选池，不写回 candidates.json，也不修改全视频索引。
    """
    if not hit_ranges or not state.frames:
        return list(pool), 0
    clipped = clip_ranges(hit_ranges, range_start, range_end)
    if not clipped:
        return list(pool), 0
    dense_fps = float(cfg.video.smart.memory.dense_fps)
    step = 1.0 / dense_fps if dense_fps > 0 else None
    frame_times = [f.t for f in state.frames]
    by_n: dict[int, Candidate] = {}
    updated: list[Candidate] = []
    for cand in pool:
        by_n[cand.n] = cand
        if _in_ranges(cand.t, clipped) and "memory_hit" not in cand.reasons:
            updated.append(
                Candidate(
                    n=cand.n, t=cand.t, d=cand.d, reasons=cand.reasons + ("memory_hit",)
                )
            )
        else:
            updated.append(cand)
    added: list[Candidate] = []
    if step:
        for start, end in clipped:
            count = int((end - start) / step) + 1
            for k in range(max(1, count + 1)):
                target = start + k * step
                if target > end + 1e-9:
                    break
                idx = _nearest_frame_index(frame_times, target)
                if idx is None:
                    continue
                frame = state.frames[idx]
                if not (start - 1e-9 <= frame.t <= end + 1e-9):
                    continue
                if frame.n in by_n:
                    continue
                cand = Candidate(
                    n=frame.n, t=frame.t, d=frame.d, reasons=("memory_hit",)
                )
                by_n[frame.n] = cand
                added.append(cand)
    merged = sorted(updated + added, key=lambda c: (c.t, c.n))
    return merged, len(added)


def select_budget_frames(
    selected: Sequence[Candidate],
    budget: int,
    focus_ranges: Sequence[tuple[float, float]],
    *,
    focus_ratio: float = 0.5,
) -> list[Candidate]:
    """按预算取帧；有文本记忆命中段时，命中段优先占用 focus_ratio 比例的预算。"""
    values = list(selected)
    if budget <= 0 or not values:
        return []
    if not focus_ranges:
        return even_pick(values, budget)
    focus = [c for c in values if _in_ranges(c.t, focus_ranges)]
    others = [c for c in values if not _in_ranges(c.t, focus_ranges)]
    if not focus:
        return even_pick(values, budget)
    ratio = max(0.0, min(1.0, float(focus_ratio)))
    focus_count = min(len(focus), max(1, int(math.ceil(budget * ratio))))
    chosen = even_pick(focus, focus_count)
    chosen_ids = {c.n for c in chosen}
    remaining = [c for c in others if c.n not in chosen_ids]
    if len(chosen) < budget:
        chosen.extend(even_pick(remaining, budget - len(chosen)))
    if len(chosen) < budget:
        leftover_focus = [c for c in focus if c.n not in {x.n for x in chosen}]
        chosen.extend(even_pick(leftover_focus, budget - len(chosen)))
    chosen.sort(key=lambda c: (c.t, c.n))
    return chosen


def _memory_context_for_batch(
    hits: Sequence[dict], start: float, end: float, max_chars: int
) -> str:
    parts: list[str] = []
    total = 0
    for hit in hits:
        try:
            hit_start = float(hit.get("start"))
            hit_end = float(hit.get("end"))
        except (TypeError, ValueError):
            continue
        if hit_end < start - 0.05 or hit_start > end + 0.05:
            continue
        text = str(hit.get("text") or hit.get("asr") or "").strip()
        if not text:
            continue
        piece = f"[{format_timestamp(hit_start)}-{format_timestamp(hit_end)}] {text}"
        parts.append(piece)
        total += len(piece) + 1
        if max_chars > 0 and total >= max_chars:
            break
    merged = "\n".join(parts)
    if max_chars > 0:
        merged = merged[:max_chars]
    return merged


def motion_for_range(state: IndexState, start: float, end: float) -> float | None:
    """按全帧索引计算某时间段内的平均差分（运动强度）。"""
    frames = state.frames
    if not frames:
        return None
    times = [f.t for f in frames]
    lo = bisect_left(times, start - 1e-6)
    hi = bisect_right(times, end + 1e-6)
    if hi <= lo:
        return None
    values = [frames[i].d for i in range(lo, hi)]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _ocr_cache_key(cand: Candidate, edge: int, crop: str | None = None) -> str:
    base = f"{cand.n}|e{int(edge)}"
    return f"{base}|c{crop}" if crop else base


def _load_ocr_cache(path: Path, cfg: Config, exe: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    if data.get("algo_version") != OCR_ALGO_VERSION:
        return {}
    if data.get("exe") != exe or data.get("lang") != cfg.video.ocr.lang:
        return {}
    frames = data.get("frames")
    return dict(frames) if isinstance(frames, dict) else {}


# ---------------------------------------------------------------------------
# smart 主流程
# ---------------------------------------------------------------------------


def analyze_smart_video(
    path: str,
    cfg: Config,
    *,
    question: str = "",
    frames: int | None = None,
    start_sec: float | None = None,
    end_sec: float | None = None,
    refresh: bool = False,
    dense_fps: float | None = None,
    crop: str | None = None,
    summarize: bool = False,
) -> str:
    """smart 模式主流程：索引 → 算法候选/记忆 → 分组观察 → 返回证据。

    默认 ``summarize=False``：只让 VLM 观察画面事实，返回分组证据（时间段、
    观察、OCR/ASR、帧时间、覆盖统计），不做模型选帧、跨组总结或最终回答；
    由调用方主 LLM 基于证据规划和回答。``summarize=True`` 保留旧的 VLM 汇总
    兼容模式。
    """
    state = ensure_index(path, cfg, refresh=refresh)
    selection, candidates_hit = ensure_candidates(state, cfg, force=refresh)
    settings = cfg.video.smart
    notes: list[str] = []
    info_lines: list[str] = []
    boost_before = len(output_boost_events())
    header = (
        "【智能视频分析】（smart 模式）"
        if summarize
        else "【视频证据】（smart 模式；未做模型汇总）"
    )

    crop_spec = validate_crop_spec(crop)
    dense: float | None = None
    if dense_fps is not None:
        try:
            dense = float(dense_fps)
        except (TypeError, ValueError):
            raise VisionError("invalid_argument", f"dense_fps 必须是正数，当前 {dense_fps!r}")
        if dense <= 0:
            raise VisionError("invalid_argument", f"dense_fps 必须是正数，当前 {dense_fps!r}")
        if dense > 30.0:
            notes.append(f"dense_fps={dense} 过大，已限制为 30.0")
            dense = 30.0

    range_start, range_end = resolve_time_range(state, start_sec, end_sec)
    subrange = start_sec is not None or end_sec is not None
    duration = video_duration(state)
    range_duration = max(0.001, range_end - range_start)

    budget, budget_source, budget_warnings = _resolve_budget(
        frames, cfg, duration=duration, dense_fps=dense, range_duration=range_duration
    )
    notes.extend(budget_warnings)
    batch_size = effective_batch_frames(settings, notes)
    info_lines.append(f"帧预算: {budget}（{budget_source}）；每批 {batch_size} 帧")
    info_lines.append(
        "模型输出上限: " f"分组/汇总={_limit_text(_output_limit(settings))}"
    )

    # ---- 可选 ASR 通道（独立于 VLM）----
    asr_segments: list[dict] = []
    if cfg.video.asr.enabled:
        asr_state = video_channels.ensure_asr(state, cfg)
        asr_segments = asr_state.segments
        if asr_state.status == "failed":
            info_lines.append(f"ASR: 失败已跳过（{asr_state.note}）")
        elif asr_state.status == "unavailable":
            info_lines.append(f"ASR: 跳过（{asr_state.note}）")
        else:
            info_lines.append(f"ASR: {asr_state.note}")
    else:
        info_lines.append("ASR: 已禁用")

    # ---- 可选 OCR 通道可用性 ----
    ocr_exe, ocr_note = video_channels.ocr_available(cfg)
    if not ocr_exe:
        info_lines.append(f"OCR: 跳过（{ocr_note}）")

    # ---- 候选池 ----
    memory_cards: list[dict] = []
    memory_hits: list[dict] = []
    memory_ranges: list[tuple[float, float]] = []
    dense_added = 0
    ok_results = load_ok_results(state.results_path)

    if dense is not None:
        pool = dense_scan_pool(state, range_start, range_end, dense)
        info_lines.append(
            f"微观重扫: dense_fps={dense}，范围 {format_timestamp(range_start)} - "
            f"{format_timestamp(range_end)}，按全帧索引采样 {len(pool)} 帧"
        )
        info_lines.append("文本记忆: dense_fps 模式未使用检索")
    else:
        pool, dense_added = build_candidate_pool(
            selection.candidates, state, range_start, range_end, cfg, subrange=subrange
        )
        if settings.memory.enabled and question.strip():
            memory_cards = load_memory_cards(
                state.results_path,
                exclude_question=question.strip(),
                asr_path=state.cache_dir / "asr.json",
            )
            memory_hits = search_memory(
                memory_cards,
                question,
                top_k=int(settings.memory.top_k),
                min_score=float(settings.memory.min_score),
            )
            if memory_hits:
                hit_ranges = clip_ranges(
                    merge_ranges([(h["start"], h["end"]) for h in memory_hits]),
                    range_start,
                    range_end,
                )
                memory_added = 0
                if hit_ranges and settings.memory.focus:
                    memory_ranges = hit_ranges
                    pool, memory_added = apply_memory_dense(
                        state, pool, range_start, range_end, hit_ranges, cfg
                    )
                    dense_added += memory_added
                hit_text = ", ".join(
                    f"{format_timestamp(h['start'])}-{format_timestamp(h['end'])}"
                    f"（{float(h.get('score', 0.0)):.2f}）"
                    for h in memory_hits
                )
                if memory_ranges:
                    focus_text = (
                        f"；已聚焦并加密命中段（补充 {memory_added} 帧）"
                    )
                elif not settings.memory.focus:
                    focus_text = "；未聚焦（memory.focus=false）"
                else:
                    focus_text = "；命中段不在当前分析时间范围内（未应用聚焦）"
                info_lines.append(
                    f"文本记忆: 命中 {len(memory_hits)} 段（卡片 {len(memory_cards)} 张）：{hit_text}"
                    + focus_text
                )
            else:
                info_lines.append(f"文本记忆: 无匹配（卡片 {len(memory_cards)} 张）")
        elif settings.memory.enabled:
            info_lines.append("文本记忆: 未检索（question 为空）")
        else:
            info_lines.append("文本记忆: 已禁用")

    if dense is not None:
        chosen = even_pick(pool, budget)
    else:
        focus_ranges = memory_ranges if (settings.memory.focus and memory_ranges) else []
        chosen = select_budget_frames(
            pool,
            budget,
            focus_ranges,
            focus_ratio=float(settings.memory.focus_ratio),
        )

    if crop_spec:
        info_lines.append(f"裁剪: {crop_spec}（仅作用于本轮分析帧）")

    if not chosen:
        lines = [header]
        lines.append(f"视频: {state.path}")
        lines.append(
            f"时间范围: {format_timestamp(range_start)} - {format_timestamp(range_end)}"
        )
        lines.append(
            f"候选: 全视频 {selection.candidate_count} 帧；本时间范围 {len(pool)} 帧"
            + (f"（按局部密度补充 {dense_added} 帧）" if dense_added else "")
        )
        lines.append("分析帧: 0")
        lines.append("说明: 该时间范围内没有可分析的帧，未调用模型。")
        lines.extend(info_lines)
        for warning in notes:
            lines.append(f"警告: {warning}")
        return "\n".join(lines)

    frame_edge = max(64, int(settings.frame_edge))
    extraction_failures: list[str] = []
    prepared: list[tuple[Candidate, bytes]] = []
    for cand in chosen:
        try:
            frame_bytes, _ = ensure_frame_file(
                state,
                _as_frame_sample(cand),
                frame_edge,
                timeout=float(cfg.video.frame_timeout),
            )
            if crop_spec:
                frame_bytes = apply_crop(frame_bytes, crop_spec, frame_edge)
            prepared.append((cand, frame_bytes))
        except VisionError as exc:
            extraction_failures.append(
                f"帧 {cand.n}（t={format_timestamp(cand.t)}）提取失败: {exc.as_text()}"
            )
        except Exception as exc:  # noqa: BLE001 - 显式记录，不裸奔
            extraction_failures.append(
                f"帧 {cand.n}（t={format_timestamp(cand.t)}）提取失败: {exc!r}"
            )
    if not prepared:
        detail = extraction_failures[0] if extraction_failures else "没有可分析的帧"
        raise VisionError("unsupported_format", f"无法提取任何分析帧: {detail}")

    extracted_count = len(prepared)
    dedup_skipped: list[str] = []
    if settings.dedup and dense is None and len(prepared) > 1:
        try:
            signatures = [frame_signature(image) for _, image in prepared]
            # 文本记忆命中的聚焦帧强制保留，避免被去重删掉
            force_keep = [
                idx
                for idx, (cand, _) in enumerate(prepared)
                if "memory_hit" in cand.reasons
            ]
            kept_indices = dedup_signatures(
                signatures,
                hamming=int(settings.dedup_hamming),
                color_delta=int(settings.dedup_color_delta),
                force_keep=force_keep,
            )
            kept_set = set(kept_indices)
            for idx, (cand, _) in enumerate(prepared):
                if idx not in kept_set:
                    dedup_skipped.append(
                        f"帧 {cand.n}(t={format_timestamp(cand.t)})"
                    )
            prepared = [prepared[idx] for idx in kept_indices]
        except VisionError as exc:
            notes.append(f"近重复去重已跳过（无法计算帧指纹）: {exc.as_text()}")
    usable = [cand for cand, _ in prepared]
    frame_images = {cand.n: image for cand, image in prepared}
    if dense is not None:
        info_lines.append(f"去重: 微观重扫模式保留全部 {len(usable)} 个采样帧（不做去重）")
    elif not settings.dedup:
        info_lines.append("去重: 已禁用（video.smart.dedup=false）")
    else:
        info_lines.append(
            f"去重: 提取 {extracted_count} 帧，保留 {len(usable)} 帧"
            + (
                f"，跳过 {len(dedup_skipped)} 帧（内容近似，索引/候选仍保留："
                + "、".join(dedup_skipped[:5])
                + ("..." if len(dedup_skipped) > 5 else "")
                + "）"
                if dedup_skipped
                else "，无重复"
            )
        )

    batches = plan_batches(usable, batch_size)

    ocr_cache: dict = {}
    ocr_processed = 0
    ocr_failed = 0
    ocr_cache_dirty = False
    ocr_cache_path = state.cache_dir / "ocr.json"
    if ocr_exe:
        ocr_cache = _load_ocr_cache(ocr_cache_path, cfg, ocr_exe)

    group_results: list[GroupResult] = []
    first_error: VisionError | None = None
    for group_index, batch in enumerate(batches, start=1):
        group_start = batch[0].t
        group_end = batch[-1].t
        transcript_text = ""
        if asr_segments:
            transcript_text = transcript_for_range(
                asr_segments,
                group_start,
                group_end,
                max_chars=int(cfg.video.asr.max_chars),
            )
        memory_text = ""
        if memory_hits:
            memory_text = _memory_context_for_batch(
                memory_hits,
                group_start,
                group_end,
                int(settings.memory.context_chars),
            )
        ocr_text = ""
        if ocr_exe:
            ocr_parts: list[str] = []
            for cand in batch:
                cache_key = _ocr_cache_key(cand, frame_edge, crop_spec)
                text = ocr_cache.get(cache_key)
                if text is None:
                    try:
                        if crop_spec:
                            text = video_channels.ocr_image_bytes(
                                ocr_exe,
                                frame_images[cand.n],
                                lang=cfg.video.ocr.lang,
                                timeout=float(cfg.video.ocr.timeout),
                                temp_dir=cfg.paths.temp_dir,
                            )
                        else:
                            frame_path = state.frames_dir / frame_file_name(
                                _as_frame_sample(cand), frame_edge
                            )
                            text = video_channels.ocr_image(
                                ocr_exe,
                                frame_path,
                                lang=cfg.video.ocr.lang,
                                timeout=float(cfg.video.ocr.timeout),
                            )
                        ocr_cache[cache_key] = text
                        ocr_cache_dirty = True
                        ocr_processed += 1
                    except video_channels.ChannelError as exc:
                        ocr_failed += 1
                        text = ""
                        if ocr_failed <= 3:
                            notes.append(f"OCR 失败（帧 {cand.n}）: {exc}")
                if text:
                    ocr_parts.append(f"[{format_timestamp(cand.t)}] {text}")
            ocr_text = video_channels.clean_extracted_text(
                " ".join(ocr_parts), int(cfg.video.ocr.max_chars)
            )

        if summarize:
            prompt, start_text, end_text = _group_prompt_payload(
                batch,
                group_index,
                len(batches),
                question,
                transcript_text=transcript_text,
                ocr_text=ocr_text,
                memory_text=memory_text,
            )
            prompt_version = SMART_SEGMENT_PROMPT_VERSION
            include_question = True
        else:
            prompt, start_text, end_text = _observation_prompt_payload(
                batch, group_index, len(batches)
            )
            prompt_version = SMART_OBSERVATION_PROMPT_VERSION
            include_question = False
        key = _group_cache_key(
            state,
            cfg,
            question,
            batch,
            prompt,
            prompt_version=prompt_version,
            include_question=include_question,
            crop=crop_spec,
            frame_edge=frame_edge,
        )
        cached_record = ok_results.get(key)
        group = GroupResult(
            index=group_index,
            start=group_start,
            end=group_end,
            frames=list(batch),
            ocr_text=ocr_text,
            asr_text=transcript_text,
            memory_text=memory_text,
        )
        if cached_record and cached_record.get("text"):
            group.text = str(cached_record["text"])
            group.ocr_text = str(cached_record.get("ocr") or ocr_text)
            group.asr_text = str(cached_record.get("asr") or transcript_text)
            group.cached = True
            group_results.append(group)
            continue

        items: list[tuple[str, bytes]] = []
        try:
            for frame_no, cand in enumerate(batch, start=1):
                label = f"帧 {frame_no} t={format_timestamp(cand.t)}（帧号 {cand.n}）"
                items.append((label, frame_images[cand.n]))
            text = call_vlm_labeled(
                cfg.backend,
                items,
                prompt,
                max_tokens=_output_limit(settings),
                think=settings.think,
            )
            group.text = text
            keywords = extract_keywords(" ".join([text, ocr_text, transcript_text]))
            motion = motion_for_range(state, group_start, group_end)
            try:
                append_result(
                    state.results_path,
                    {
                        "type": "group",
                        "key": key,
                        "status": "ok",
                        "group": group_index,
                        "range": [group.start, group.end],
                        "start": group.start,
                        "end": group.end,
                        "summary": text,
                        "start_text": start_text,
                        "end_text": end_text,
                        "frames": [c.n for c in batch],
                        "question": question if summarize else "",
                        "prompt_version": prompt_version,
                        "mode": "summary" if summarize else "evidence",
                        "text": text,
                        "keywords": keywords,
                        "ocr": ocr_text,
                        "asr": transcript_text,
                        "memory": memory_text,
                        "motion": motion,
                        "crop": crop_spec,
                        "dense_fps": dense,
                        "model": cfg.backend.model,
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                )
            except OSError:
                pass
        except VisionError as exc:
            group.error = exc.as_text()
            if first_error is None:
                first_error = exc
            try:
                append_result(
                    state.results_path,
                    {
                        "type": "group",
                        "key": key,
                        "status": "error",
                        "group": group_index,
                        "range": [group.start, group.end],
                        "frames": [c.n for c in batch],
                        "question": question if summarize else "",
                        "prompt_version": prompt_version,
                        "mode": "summary" if summarize else "evidence",
                        "error": group.error,
                        "ocr": ocr_text,
                        "asr": transcript_text,
                        "memory": memory_text,
                        "crop": crop_spec,
                        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                )
            except OSError:
                pass
        except Exception as exc:  # noqa: BLE001
            group.error = f"错误[video_analysis_failed]: 模型调用异常: {exc!r}"
            if first_error is None:
                first_error = VisionError(
                    "video_analysis_failed", f"模型调用异常: {exc!r}"
                )
            try:
                append_result(
                    state.results_path,
                    {
                        "type": "group",
                        "key": key,
                        "status": "error",
                        "group": group_index,
                        "error": group.error,
                        "crop": crop_spec,
                    },
                )
            except OSError:
                pass
        group_results.append(group)

    if ocr_cache_dirty:
        try:
            _atomic_write_text(
                ocr_cache_path,
                json.dumps(
                    {
                        "algo_version": OCR_ALGO_VERSION,
                        "exe": ocr_exe,
                        "lang": cfg.video.ocr.lang,
                        "frames": ocr_cache,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )
        except OSError:
            pass
    if ocr_exe:
        info_lines.append(
            f"OCR: 可用（{ocr_exe}），本轮新处理 {ocr_processed} 帧"
            + (f"，失败 {ocr_failed} 帧" if ocr_failed else "")
            + "，其余命中 ocr.json 缓存"
            + ("（使用裁剪后的分析帧）" if crop_spec else "")
        )

    if all(group.failed for group in group_results) and first_error is not None:
        raise first_error

    # 兼容模式才让 VLM 做跨组总结；默认证据模式不做汇总。
    summary_cached = False
    summary_text = ""
    summary_warning = ""
    if summarize:
        segments = [
            {
                "index": group.index,
                "range": group.range_text,
                "text": group.text,
                "failed": group.failed,
                "error": group.error,
            }
            for group in group_results
        ]
        summary_prompt = build_summary_prompt(question, segments)
        summary_key = _summary_cache_key(state, cfg, question, segments, summary_prompt)
        summary_record = ok_results.get(summary_key)
        if summary_record and summary_record.get("text"):
            summary_text = str(summary_record["text"])
            summary_cached = True
        else:
            try:
                summary_text = call_vlm_text(
                    cfg.backend,
                    summary_prompt,
                    max_tokens=_output_limit(settings),
                    think=settings.think,
                )
                try:
                    append_result(
                        state.results_path,
                        {
                            "type": "summary",
                            "key": summary_key,
                            "status": "ok",
                            "question": question,
                            "prompt_version": SMART_SUMMARY_PROMPT_VERSION,
                            "text": summary_text,
                            "model": cfg.backend.model,
                            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        },
                    )
                except OSError:
                    pass
            except VisionError as exc:
                summary_warning = exc.as_text()
                parts = []
                for group in group_results:
                    if group.failed:
                        parts.append(f"【{group.range_text}】分析失败：{group.error}")
                    else:
                        parts.append(f"【{group.range_text}】\n{group.text}")
                summary_text = "\n\n".join(parts)
                notes.append(
                    f"汇总模型调用失败（{summary_warning}），已回退为各组摘要拼接"
                )

    if think_unsupported(cfg.backend) and settings.think is not None:
        notes.append("think 参数不被当前端点接受，已忽略")

    # 返回文本
    lines = [header]
    lines.append(f"视频: {state.path}")
    size_text = ""
    if state.width and state.height:
        size_text = f"，分辨率 {state.width}x{state.height}"
    lines.append(
        f"总帧数: {state.total_frames}，时长: {duration:.2f}s{size_text}"
        + (f"，平均帧率: {state.fps:.2f}fps" if state.fps else "")
    )
    lines.append(
        f"时间范围: {format_timestamp(range_start)} - {format_timestamp(range_end)}"
        + ("（用户指定）" if subrange else "（全视频）")
    )
    if state.hit:
        lines.append(f"索引: 命中缓存（{state.cache_dir}）")
    else:
        lines.append(f"索引: 新建（{state.cache_dir}，扫描耗时 {state.scan_seconds:.2f}s）")
    lines.append("候选清单: " + ("命中缓存" if candidates_hit else "已重算"))
    lines.append(
        f"候选: 全视频 {selection.candidate_count} 帧；本时间范围 {len(pool)} 帧"
        + (f"（按局部密度补充 {dense_added} 帧）" if dense_added else "")
    )
    if dense is not None:
        lines.append("选帧: 全帧索引按 dense_fps 采样（无模型选帧）")
    else:
        lines.append("选帧: 算法候选 + 文本记忆（无模型选帧）")
    lines.append(
        f"分析帧: {len(usable)}（预算 {budget}）；分组 {len(batches)} 批（每批 ≤ {batch_size}）"
    )
    unanalyzed = max(0, len(pool) - len(usable))
    if unanalyzed:
        lines.append(
            f"未分析候选: {unanalyzed} 帧（本轮未送入模型，仍完整保留在索引与候选清单中）"
        )
    if chosen:
        lines.append(
            "实际时间段: "
            f"{format_timestamp(chosen[0].t)} - {format_timestamp(chosen[-1].t)}"
        )
    lines.append(
        "覆盖: "
        + f"候选最大间隔 {float(selection.coverage.get('max_gap_actual', 0.0)):.3f}s"
        + f"（上限 {float(selection.coverage.get('max_gap_limit', 0.0)):.3f}s），"
        + f"时间桶覆盖 {float(selection.coverage.get('coverage_ratio', 1.0)) * 100:.1f}%"
    )
    failed_groups = [g for g in group_results if g.failed]
    cached_groups = [g for g in group_results if g.cached]
    lines.append(
        f"分组结果: {len(group_results)} 组（缓存命中 {len(cached_groups)}，失败 {len(failed_groups)}）"
        + ("，汇总命中缓存" if summarize and summary_cached else "")
    )
    lines.append(f"结果缓存: {state.results_path}")
    lines.extend(info_lines)

    # 证据正文：主模型据此回答或决定下一步查看的时间段。
    lines.append("")
    lines.append("【分组证据】")
    for group in group_results:
        lines.extend(_group_evidence_lines(group))
        lines.append("")

    new_boosts = output_boost_events()[boost_before:]
    if selection.warnings:
        for warning in selection.warnings:
            lines.append(f"警告: {warning}")
    for warning in notes:
        lines.append(f"警告: {warning}")
    for failure in extraction_failures:
        lines.append(f"警告: {failure}")
    if failed_groups:
        for group in failed_groups:
            lines.append(
                f"警告: 第 {group.index} 组（{group.range_text}）分析失败（结果不完整）: {group.error}"
            )
    if new_boosts:
        pairs = sorted({(e["from"], e["to"]) for e in new_boosts})
        pair_text = ", ".join(f"{a}→{b}" for a, b in pairs)
        lines.append(
            f"警告: 模型输出在输出上限处被截断（思考型模型会先消耗输出 token），"
            f"已自动提升上限重试 {len(new_boosts)} 次（{pair_text}）"
        )
        if any(e.get("finish") == "length" or e.get("empty") for e in new_boosts):
            lines.append(
                "警告: 部分调用在提升后输出仍被截断，建议增大 config.yaml 的 "
                "video.smart.max_output_tokens（设为 null 表示不限制）"
            )
    if not (
        selection.warnings
        or notes
        or extraction_failures
        or failed_groups
        or new_boosts
    ):
        lines.append("警告: 无")

    if summarize:
        lines.append("")
        lines.append("【最终回答】")
        lines.append(summary_text)
    else:
        lines.append("")
        lines.append(
            "说明: 以上为分组观察证据，未生成最终回答；请由主模型据此回答，"
            "或基于证据用 start_sec/end_sec 继续按时间段调用。"
        )
    return "\n".join(lines)


def _as_frame_sample(cand: Candidate) -> FrameSample:
    return FrameSample(n=cand.n, t=cand.t, d=cand.d)
