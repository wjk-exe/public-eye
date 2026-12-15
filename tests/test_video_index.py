import io
import json
import re
import subprocess
import threading

import imageio_ffmpeg
import pytest

import vision_mcp.video_index as video_index
from vision_mcp.config import Backend, Config
from vision_mcp.errors import VisionError
from vision_mcp.video_index import (
    FrameSample,
    build_index_report,
    ensure_candidates,
    ensure_frame_file,
    ensure_index,
    scan_video,
    select_candidates,
)
from vision_mcp.video_utils import probe_media


def _frames(count: int, step: float = 0.1, diffs: dict[int, float] | None = None):
    diffs = diffs or {}
    return [
        FrameSample(n=i, t=round(i * step, 6), d=float(diffs.get(i, 0.01)))
        for i in range(count)
    ]


def _cfg(tmp_path):
    cfg = Config(
        active="local",
        backends={"local": Backend(base_url="http://x", api_key="k", model="m")},
    )
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.temp_dir = str(tmp_path / "temp")
    return cfg


def _make_video(tmp_path, name="sample.mp4", duration=3, rate=10):
    out = tmp_path / name
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=160x120:rate={rate}",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


# ---------------------------------------------------------------------------
# 候选选择（纯逻辑，不依赖 ffmpeg）
# ---------------------------------------------------------------------------


def test_max_gap_seconds_coverage():
    frames = _frames(100)  # 10s 静态，d 恒定
    selection = select_candidates(frames, max_gap_seconds=1.0, dynamic_fps=2.0)
    times = [c.t for c in selection.candidates]
    assert times
    assert all(b - a <= 1.0 + 1e-6 for a, b in zip(times, times[1:]))
    coverage = selection.coverage
    assert coverage["bucket_count"] == 10
    assert coverage["covered_buckets"] == coverage["bucket_count"]
    assert coverage["coverage_ratio"] == pytest.approx(1.0)


def test_static_long_segment_keeps_baseline_only():
    frames = _frames(60)  # 6s 静态
    selection = select_candidates(frames, max_gap_seconds=1.0, dynamic_fps=2.0)
    assert len(selection.candidates) <= 8
    assert selection.coverage["change_segments"] == 0
    assert all("baseline" in c.reasons or "gap_fill" in c.reasons for c in selection.candidates)


def test_change_segment_keeps_edges_and_dense():
    diffs = {i: 0.5 for i in range(0, 14)}  # 0..1.3s 连续变化
    frames = _frames(30, diffs=diffs)
    selection = select_candidates(frames, max_gap_seconds=1.0, dynamic_fps=2.0)
    by_n = {c.n: c for c in selection.candidates}
    assert 0 in by_n and "change_start" in by_n[0].reasons
    assert 13 in by_n and "change_end" in by_n[13].reasons
    # 变化段内按 dynamic_fps=2 抽到 t=0.5 和 t=1.0
    dense_ns = [n for n, c in by_n.items() if "change_dense" in c.reasons]
    assert 5 in dense_ns and 10 in dense_ns
    assert selection.coverage["change_segments"] >= 1


def test_scene_spike_keeps_neighbours():
    frames = _frames(30, diffs={15: 0.8})
    selection = select_candidates(frames, max_gap_seconds=1.0, dynamic_fps=2.0)
    by_n = {c.n: c for c in selection.candidates}
    for n in (14, 15, 16):
        assert n in by_n
        assert "scene_boundary" in by_n[n].reasons
    assert selection.coverage["spikes"] >= 1


def test_gap_fill_tightens_candidate_spacing():
    frames = [
        FrameSample(n=0, t=0.0, d=0.01),
        FrameSample(n=1, t=1.0, d=0.01),
        FrameSample(n=2, t=1.9, d=0.01),
    ]
    selection = select_candidates(frames, max_gap_seconds=1.0)
    times = [c.t for c in selection.candidates]
    assert all(b - a <= 1.0 + 1e-6 for a, b in zip(times, times[1:]))
    # 桶基线选中 t=0.0 与 t=1.9，间隔超限，gap_fill 补入 t=1.0
    assert 1 in {c.n for c in selection.candidates}
    assert selection.coverage["gap_violations"] == []


def test_budget_does_not_silently_truncate():
    frames = _frames(60)
    selection = select_candidates(frames, max_gap_seconds=1.0, candidate_budget=2)
    assert selection.budget_exceeded is True
    assert selection.coverage["budget_exceeded"] is True
    # 不裁剪：候选数保持基线覆盖的数量
    assert len(selection.candidates) == 6
    assert any("预算" in w for w in selection.warnings)

    unrestricted = select_candidates(frames, max_gap_seconds=1.0, candidate_budget=0)
    assert unrestricted.budget_exceeded is False
    assert unrestricted.warnings == []


def test_coverage_stats_values():
    frames = _frames(10)  # t=0.0..0.9，1 个时间桶
    selection = select_candidates(frames, max_gap_seconds=1.0)
    coverage = selection.coverage
    assert coverage["total_frames"] == 10
    assert coverage["bucket_count"] == 1
    assert coverage["covered_buckets"] == 1
    assert coverage["coverage_ratio"] == pytest.approx(1.0)
    assert coverage["max_gap_actual"] == pytest.approx(0.5, abs=0.05)
    assert coverage["candidate_ratio"] == pytest.approx(
        len(selection.candidates) / 10
    )


def test_candidates_sorted_by_time_and_reasons():
    frames = _frames(30, diffs={10: 0.5, 11: 0.5})
    selection = select_candidates(frames)
    times = [c.t for c in selection.candidates]
    assert times == sorted(times)
    for candidate in selection.candidates:
        assert candidate.reasons
    for candidate in selection.candidates:
        assert candidate.n in {f.n for f in frames}


# ---------------------------------------------------------------------------
# index 集成（真实 ffmpeg）
# ---------------------------------------------------------------------------


def test_index_files_cache_and_refresh(tmp_path):
    video = _make_video(tmp_path)
    cfg = _cfg(tmp_path)

    state = ensure_index(str(video), cfg)
    assert state.hit is False
    assert state.total_frames == 30
    assert state.index_path.is_file()

    lines = [
        json.loads(line)
        for line in state.index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 30
    assert [line["n"] for line in lines] == list(range(30))
    assert all(a["t"] <= b["t"] for a, b in zip(lines, lines[1:]))
    assert all(0.0 <= line["d"] <= 1.0 for line in lines)

    selection, hit = ensure_candidates(state, cfg)
    assert hit is False
    assert selection.candidates
    saved = json.loads(state.candidates_path.read_text(encoding="utf-8"))
    index_ns = {line["n"] for line in lines}
    assert all(item["n"] in index_ns for item in saved["candidates"])
    assert all(item["t"] >= 0 for item in saved["candidates"])

    # 二次调用命中缓存
    state2 = ensure_index(str(video), cfg)
    assert state2.hit is True
    assert state2.cache_key == state.cache_key
    _, hit2 = ensure_candidates(state2, cfg)
    assert hit2 is True

    # refresh 强制重建
    state3 = ensure_index(str(video), cfg, refresh=True)
    assert state3.hit is False
    assert state3.total_frames == 30


def test_index_report_text(tmp_path):
    video = _make_video(tmp_path)
    cfg = _cfg(tmp_path)
    report = build_index_report(str(video), cfg)
    assert "视频变化索引" in report
    assert "总帧数: 30" in report
    assert "候选关键帧" in report
    assert "时间桶覆盖" in report
    assert "索引缓存: 新建" in report
    second = build_index_report(str(video), cfg)
    assert "索引缓存: 命中" in second
    assert "候选清单: 命中缓存" in second


def test_index_missing_file(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(VisionError) as ei:
        ensure_index(str(tmp_path / "nope.mp4"), cfg)
    assert ei.value.code == "file_not_found"


def test_index_static_video_candidates(tmp_path):
    out = tmp_path / "static.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x120:d=5:r=10",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    cfg = _cfg(tmp_path)
    state = ensure_index(str(out), cfg)
    selection, _ = ensure_candidates(state, cfg)
    assert state.total_frames == 50
    # 静态视频：约每秒一个基线帧，不做全帧候选
    assert len(selection.candidates) <= 8
    assert selection.coverage["max_gap_actual"] <= 1.0 + 1e-6
    assert selection.coverage["coverage_ratio"] == pytest.approx(1.0)


def _reference_frames(video, diff_scale=64):
    """测试用旧算法参考实现（只用于回归比较，生产代码不保留 raw frames）。"""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    width, height = video_index.gray_size(diff_scale)
    frame_bytes = width * height
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "info",
            "-i",
            str(video),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"showinfo,scale={width}:{height},format=gray",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    )
    raw_frames = [
        proc.stdout[i : i + frame_bytes]
        for i in range(0, len(proc.stdout), frame_bytes)
        if len(proc.stdout[i : i + frame_bytes]) == frame_bytes
    ]
    pts_values = []
    for line in proc.stderr.decode("utf-8", "replace").splitlines():
        if "pts_time" not in line:
            continue
        match = re.search(r"pts_time:\s*(-?\d+(?:\.\d+)?)", line)
        pts_values.append(float(match.group(1)) if match else None)
    media = probe_media(ffmpeg, str(video))
    duration = media.get("duration") or 0.0
    frame_count = len(raw_frames)
    fps = frame_count / duration if duration > 0 else None
    frames = []
    previous = None
    last_t = 0.0
    for pos, raw in enumerate(raw_frames):
        t_value = pts_values[pos] if pos < len(pts_values) else None
        if t_value is None:
            t_value = (pos / fps) if fps else float(pos)
        if pos > 0 and t_value < last_t:
            t_value = last_t
        last_t = t_value
        if previous is None:
            diff = 0.0
        else:
            diff = sum(abs(a - b) for a, b in zip(previous, raw)) / (
                frame_bytes * 255.0
            )
        previous = raw
        frames.append(FrameSample(n=pos, t=round(t_value, 6), d=round(diff, 6)))
    return frames


def test_streaming_scan_matches_reference_per_frame(tmp_path):
    video = _make_video(tmp_path, duration=2, rate=10)
    result = scan_video(imageio_ffmpeg.get_ffmpeg_exe(), str(video))
    expected = _reference_frames(video)
    assert result["frame_count"] == len(expected)
    assert result["frames"] == expected


class _FakeProc:
    def __init__(self, stdout, stderr, event=None):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = None
        self.killed = False
        self._event = event

    def wait(self):
        if self.returncode is None:
            self.returncode = -9 if self.killed else 0
        return self.returncode

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9
        if self._event is not None:
            self._event.set()


def test_scan_pts_fallback_and_rounding(tmp_path, monkeypatch):
    frame_bytes = 64 * 36
    data = (
        b"\x00" * frame_bytes
        + b"\xff" * frame_bytes
        + b"\xff" * frame_bytes
        + b"\x00" * frame_bytes
    )
    stderr = (
        b"[Parsed_showinfo_0] n:0 pts:0 pts_time:0.0 s:160x120\n"
        b"[Parsed_showinfo_0] n:1 pts:1 pts_time:1.0\n"
        b"[Parsed_showinfo_0] n:2 pts:2 pts_time:0.5\n"
        b"[Parsed_showinfo_0] n:3 pts:3 pts_time:N/A\n"
    )
    proc = _FakeProc(io.BytesIO(data), io.BytesIO(stderr))
    monkeypatch.setattr(video_index.subprocess, "Popen", lambda *a, **k: proc)
    monkeypatch.setattr(
        video_index,
        "probe_media",
        lambda *a, **k: {"duration": 4.0, "width": 160, "height": 120},
    )

    result = scan_video("ffmpeg", "x.mp4", scan_timeout=None)

    frames = result["frames"]
    assert [f.t for f in frames] == [0.0, 1.0, 1.0, 3.0]
    assert [f.d for f in frames] == [0.0, 1.0, 0.0, 1.0]
    assert result["frame_count"] == 4
    assert result["width"] == 160 and result["height"] == 120


def test_scan_timeout_kills_blocked_process(monkeypatch):
    event = threading.Event()

    class _BlockingStdout:
        def read(self, size):
            event.wait(2)
            return b""

        def close(self):
            pass

    proc = _FakeProc(_BlockingStdout(), io.BytesIO(b""), event=event)
    monkeypatch.setattr(video_index.subprocess, "Popen", lambda *a, **k: proc)

    with pytest.raises(VisionError) as ei:
        scan_video("ffmpeg", "x.mp4", scan_timeout=0.05)
    assert ei.value.code == "timeout"
    assert proc.killed is True


def test_index_report_reports_cached_analysis_frames(tmp_path):
    video = _make_video(tmp_path)
    cfg = _cfg(tmp_path)
    state = ensure_index(str(video), cfg)
    ensure_frame_file(state, state.frames[0], 1024)
    report = build_index_report(str(video), cfg)
    assert "分析帧: 已缓存 1 帧" in report
    assert "长边 e1024" in report
