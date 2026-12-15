import json
import re
import subprocess

import imageio_ffmpeg
import pytest

import vision_mcp.video_smart as video_smart
from vision_mcp.config import Backend, Config
from vision_mcp.errors import VisionError
from vision_mcp.video_index import ensure_index
from vision_mcp.video_smart import (
    analyze_smart_video,
    even_pick,
    plan_batches,
)


def _cfg(tmp_path, *, dynamic_fps=5.0):
    cfg = Config(
        active="local",
        backends={"local": Backend(base_url="http://x", api_key="k", model="m")},
    )
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.temp_dir = str(tmp_path / "temp")
    cfg.video.index.dynamic_fps = dynamic_fps
    # 现有断言聚焦批次/预算/缓存，不引入去重与外部 OCR/ASR 通道的干扰
    cfg.video.smart.dedup = False
    cfg.video.ocr.enabled = False
    cfg.video.asr.enabled = False
    return cfg


def _make_video(tmp_path, duration=10, rate=10, name="sample.mp4"):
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


def _make_static_video(tmp_path, duration=5, name="static.mp4"):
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
            f"color=c=black:s=160x120:d={duration}:r=10",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


class _Recorder:
    def __init__(self):
        self.labeled: list[dict] = []
        self.text: list[str] = []

    def labeled_fn(
        self,
        backend,
        items,
        prompt,
        *,
        max_tokens=None,
        think=None,
        auto_boost=True,
        timeout=None,
        config_hint=None,
    ):
        self.labeled.append(
            {
                "items": list(items),
                "prompt": prompt,
                "max_tokens": max_tokens,
                "think": think,
                "auto_boost": auto_boost,
                "timeout": timeout,
                "config_hint": config_hint,
                "backend": backend.model,
            }
        )
        return "画面事实 t=00:01.0"

    def text_fn(self, backend, prompt, *, max_tokens=None, think=None):
        self.text.append(prompt)
        return "汇总回答"


def _parse_label_time(label: str) -> float:
    match = re.search(r"t=(\d+):(\d+\.\d+)", label)
    assert match, f"标签缺少时间戳: {label}"
    return int(match.group(1)) * 60 + float(match.group(2))


def _mount(monkeypatch, rec):
    monkeypatch.setattr(video_smart, "call_vlm_labeled", rec.labeled_fn)
    monkeypatch.setattr(video_smart, "call_vlm_text", rec.text_fn)


def test_even_pick_and_plan_batches():
    assert even_pick([1, 2, 3, 4, 5], 2) == [1, 5]
    assert even_pick([1, 2, 3], 5) == [1, 2, 3]
    assert even_pick([1, 2, 3, 4, 5], 1) == [3]
    assert even_pick([], 3) == []
    assert plan_batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert plan_batches([], 8) == []


def test_smart_default_returns_evidence_without_summary(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(
        str(video), cfg, question="视频里发生了什么？", frames=12
    )
    assert rec.text == []  # 默认不做跨组汇总
    assert "【视频证据】" in out
    assert "【最终回答】" not in out
    assert "【分组证据】" in out
    assert "观察: 画面事实 t=00:01.0" in out
    assert "帧时间:" in out
    assert "OCR: （无）" in out
    assert "ASR: （无）" in out
    assert "分析帧: 12（预算 12）" in out
    assert "分组 2 批（每批 ≤ 8）" in out

    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert len(group_calls) == 2
    assert [len(c["items"]) for c in group_calls] == [8, 4]
    for call in group_calls:
        assert len(call["items"]) <= 8
        for label, image_bytes in call["items"]:
            assert "帧 " in label and "t=" in label
            assert image_bytes[:2] == b"\xff\xd8"
        assert "时间范围" in call["prompt"]
        assert "画面观察员" in call["prompt"]
        # 默认证据模式：问题、OCR、ASR、记忆都不注入画面观察 prompt
        assert "用户的问题" not in call["prompt"]
        assert "视频里发生了什么" not in call["prompt"]
        assert "OCR" not in call["prompt"]
        assert "ASR" not in call["prompt"]


def test_smart_summarize_compatibility_mode(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(
        str(video), cfg, question="视频里发生了什么？", frames=12, summarize=True
    )
    assert rec.text  # 兼容模式会调用汇总
    assert "【最终回答】" in out
    assert "汇总回答" in out
    assert "【分组证据】" in out  # 兼容模式同时保留证据
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert len(group_calls) == 2
    assert "用户的问题：视频里发生了什么？" in group_calls[0]["prompt"]


def test_smart_frames_budget(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg, frames=3)
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert len(group_calls) == 1
    assert len(group_calls[0]["items"]) == 3
    assert "分析帧: 3（预算 3）" in out


def test_smart_time_range(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(
        str(video), cfg, frames=6, start_sec=2.0, end_sec=4.0
    )
    assert "时间范围: 00:02.0 - 00:04.0" in out
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert group_calls
    times = [
        _parse_label_time(label)
        for call in group_calls
        for label, _ in call["items"]
    ]
    assert times
    assert all(2.0 - 1e-6 <= t <= 4.0 + 1e-6 for t in times)


@pytest.mark.parametrize(
    "start,end",
    [(-1.0, None), (5.0, 2.0), (2.0, 2.0), (None, 99.0), (99.0, None)],
)
def test_smart_invalid_time_range(tmp_path, start, end):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    with pytest.raises(VisionError) as ei:
        analyze_smart_video(str(video), cfg, start_sec=start, end_sec=end)
    assert ei.value.code == "invalid_argument"


def test_smart_invalid_frames(tmp_path):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    with pytest.raises(VisionError) as ei:
        analyze_smart_video(str(video), cfg, frames=0)
    assert ei.value.code == "invalid_argument"


def test_smart_evidence_cache_reused_across_questions(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    cfg.video.smart.memory.enabled = False
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out1 = analyze_smart_video(str(video), cfg, question="q1", frames=4)
    assert len(rec.labeled) == 1
    assert rec.text == []
    assert "观察:" in out1

    out2 = analyze_smart_video(str(video), cfg, question="q1", frames=4)
    assert len(rec.labeled) == 1
    assert "缓存命中 1" in out2
    assert "观察:" in out2

    # 默认证据卡片与问题无关，换问题仍复用同一分组的画面观察
    out3 = analyze_smart_video(str(video), cfg, question="完全不同的问题", frames=4)
    assert len(rec.labeled) == 1
    assert rec.text == []
    assert "【分组证据】" in out3


def test_smart_summarize_cache_and_resume(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    cfg.video.smart.memory.enabled = False
    rec = _Recorder()
    _mount(monkeypatch, rec)

    analyze_smart_video(str(video), cfg, question="q", frames=4, summarize=True)
    assert len(rec.labeled) == 1
    assert len(rec.text) == 1

    out2 = analyze_smart_video(
        str(video), cfg, question="q", frames=4, summarize=True
    )
    assert len(rec.labeled) == 1
    assert len(rec.text) == 1
    assert "缓存命中 1" in out2
    assert "汇总命中缓存" in out2

    # 兼容汇总模式的分组/汇总缓存仍按问题区分
    analyze_smart_video(
        str(video), cfg, question="另一个问题", frames=4, summarize=True
    )
    assert len(rec.labeled) == 2
    assert len(rec.text) == 2


def test_smart_model_error_raises_vision_error(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)

    def boom(*args, **kwargs):
        raise VisionError("timeout", "模型超时")

    monkeypatch.setattr(video_smart, "call_vlm_labeled", boom)
    monkeypatch.setattr(video_smart, "call_vlm_text", lambda *a, **k: "汇总回答")
    with pytest.raises(VisionError) as ei:
        analyze_smart_video(str(video), cfg, frames=2)
    assert ei.value.code == "timeout"
    assert ei.value.as_text().startswith("错误[timeout]")


def test_smart_auto_budget_short_video(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=2)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg)
    assert "帧预算: 4（自动：时长 2.00s × 2.0fps → 4" in out
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert len(group_calls) == 1
    assert 1 <= len(group_calls[0]["items"]) <= 4
    assert "分析帧: " in out


def test_smart_auto_budget_disabled(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=2)
    cfg = _cfg(tmp_path)
    cfg.video.smart.auto_budget = False
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg)
    assert "配置 budget_frames=16" in out


def test_smart_batch_capped_by_context(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    cfg.video.smart.context_tokens = 8192
    cfg.video.smart.output_reserve_tokens = 4096
    cfg.video.smart.tokens_per_frame = 1024
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg, frames=8)
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert [len(c["items"]) for c in group_calls] == [4, 4]
    assert "每批帧数受上下文限制：8 → 4" in out


def test_smart_dense_fps_micro_scan(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(
        str(video), cfg, start_sec=2.0, end_sec=3.0, dense_fps=10
    )
    assert "微观重扫: dense_fps=10.0" in out
    assert "帧预算: 10（dense_fps=10.0 × 1.00s → 10）" in out
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert [len(c["items"]) for c in group_calls] == [8, 2]
    times = [
        _parse_label_time(label)
        for call in group_calls
        for label, _ in call["items"]
    ]
    assert all(2.0 - 1e-6 <= t <= 3.0 + 1e-6 for t in times)
    assert "微观重扫模式保留全部" in out


@pytest.mark.parametrize("dense_fps", [0, -2])
def test_smart_invalid_dense_fps(tmp_path, dense_fps):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    with pytest.raises(VisionError) as ei:
        analyze_smart_video(str(video), cfg, dense_fps=dense_fps)
    assert ei.value.code == "invalid_argument"


def test_smart_crop_center(tmp_path, monkeypatch):
    import io

    from PIL import Image

    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg, frames=2, crop="center")
    assert "裁剪: center" in out
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    image_bytes = group_calls[0]["items"][0][1]
    assert Image.open(io.BytesIO(image_bytes)).size == (96, 72)


def test_smart_invalid_crop(tmp_path):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    with pytest.raises(VisionError) as ei:
        analyze_smart_video(str(video), cfg, crop="0.5,0.5,0.4,0.9")
    assert ei.value.code == "invalid_argument"


def test_smart_dedup_skips_near_duplicates(tmp_path, monkeypatch):
    video = _make_static_video(tmp_path)
    cfg = _cfg(tmp_path)
    cfg.video.smart.dedup = True
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg, frames=5)
    assert "去重: 提取 5 帧，保留 1 帧，跳过 4 帧" in out
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert len(group_calls[0]["items"]) == 1


def test_smart_memory_search_focuses_new_question(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    calls: list[dict] = []

    def labeled(backend, items, prompt, *, max_tokens=None, think=None, auto_boost=True):
        calls.append({"items": list(items), "prompt": prompt})
        if "本组是第" not in prompt:
            return "分组摘要"
        first_t = _parse_label_time(items[0][0])
        if first_t < 4.5:
            return "开始时是蓝色背景"
        return "出现红色方块并持续移动"

    monkeypatch.setattr(video_smart, "call_vlm_labeled", labeled)
    monkeypatch.setattr(video_smart, "call_vlm_text", lambda *a, **k: "汇总回答")

    out1 = analyze_smart_video(str(video), cfg, question="第一问", frames=16)
    assert "分组结果: 2 组" in out1

    calls.clear()
    out2 = analyze_smart_video(str(video), cfg, question="红色方块在哪里", frames=8)
    assert "文本记忆: 命中" in out2
    group_calls = [c for c in calls if "本组是第" in c["prompt"]]
    assert group_calls
    times = [
        _parse_label_time(label)
        for call in group_calls
        for label, _ in call["items"]
    ]
    match = re.search(
        r"文本记忆: 命中 \d+ 段（卡片 \d+ 张）：(\d+):(\d+\.\d+)-(\d+):(\d+\.\d+)",
        out2,
    )
    assert match
    hit_start = int(match.group(1)) * 60 + float(match.group(2))
    hit_end = int(match.group(3)) * 60 + float(match.group(4))
    in_hit = [t for t in times if hit_start - 1e-6 <= t <= hit_end + 1e-6]
    assert len(in_hit) >= len(times) / 2


def test_smart_ocr_text_returned_as_evidence_and_cached(tmp_path, monkeypatch):
    from vision_mcp import video_channels

    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    cfg.video.ocr.enabled = True
    monkeypatch.setattr(video_channels, "ocr_available", lambda cfg: ("tesseract", ""))
    ocr_calls: list[str] = []

    def fake_ocr(exe, image_path, *, lang=None, timeout=20.0):
        ocr_calls.append(str(image_path))
        return "HELLO 屏幕文字"

    monkeypatch.setattr(video_channels, "ocr_image", fake_ocr)
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg, frames=4)
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert "HELLO 屏幕文字" not in group_calls[0]["prompt"]  # 默认不注入画面 prompt
    assert "HELLO 屏幕文字" in out  # 但作为证据返回
    assert "OCR: 可用（tesseract），本轮新处理 4 帧" in out
    assert len(ocr_calls) == 4

    n_calls = len(rec.labeled)
    out2 = analyze_smart_video(str(video), cfg, frames=4)
    assert len(rec.labeled) == n_calls  # 分组证据命中缓存
    assert len(ocr_calls) == 4  # 第二轮 OCR 命中 ocr.json
    assert "HELLO 屏幕文字" in out2
    assert "OCR: 可用（tesseract），本轮新处理 0 帧" in out2


def test_smart_asr_text_returned_as_evidence(tmp_path, monkeypatch):
    from vision_mcp import video_channels
    from vision_mcp.video_channels import AsrState

    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    cfg.video.asr.enabled = True
    monkeypatch.setattr(
        video_channels,
        "ensure_asr",
        lambda state, cfg: AsrState(
            segments=[{"start": 0.0, "end": 10.0, "text": "这是语音讲解"}],
            status="ok",
            note="ASR 转写完成（1 段）",
        ),
    )
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg, frames=4)
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert "这是语音讲解" not in group_calls[0]["prompt"]
    assert "ASR: 这是语音讲解" in out
    assert "ASR: ASR 转写完成（1 段）" in out


def test_smart_unlimited_output_tokens(tmp_path, monkeypatch):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    cfg.video.smart.max_output_tokens = None
    rec = _Recorder()
    _mount(monkeypatch, rec)

    out = analyze_smart_video(str(video), cfg, frames=2)
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert group_calls and group_calls[0]["max_tokens"] is None
    assert "模型输出上限: 分组/汇总=不限制" in out


def test_smart_memory_hit_outside_range_does_not_claim_focus_disabled(
    tmp_path, monkeypatch
):
    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    rec = _Recorder()
    _mount(monkeypatch, rec)
    monkeypatch.setattr(
        video_smart,
        "load_memory_cards",
        lambda *a, **k: [
            {"question": "旧问题", "start": 8.0, "end": 9.0, "text": "tail"}
        ],
    )
    monkeypatch.setattr(
        video_smart,
        "search_memory",
        lambda *a, **k: [
            {"start": 8.0, "end": 9.0, "score": 0.5, "text": "tail"}
        ],
    )

    out = analyze_smart_video(
        str(video), cfg, question="新问题", frames=2, start_sec=0.0, end_sec=2.0
    )
    assert "命中段不在当前分析时间范围内（未应用聚焦）" in out
    assert "未聚焦（memory.focus=false）" not in out


def test_smart_ocr_crop_uses_cropped_frames_and_crop_cache_key(tmp_path, monkeypatch):
    import io

    from PIL import Image

    from vision_mcp import video_channels

    video = _make_video(tmp_path, duration=10)
    cfg = _cfg(tmp_path)
    cfg.video.ocr.enabled = True
    monkeypatch.setattr(video_channels, "ocr_available", lambda cfg: ("tesseract", ""))
    bytes_calls: list[bytes] = []

    def fake_ocr_bytes(exe, image_bytes, *, lang=None, timeout=20.0, temp_dir=None):
        bytes_calls.append(image_bytes)
        return "CROP 屏幕文字"

    def fail(*args, **kwargs):
        raise AssertionError("crop 模式不应读取裁剪前的缓存帧")

    monkeypatch.setattr(video_channels, "ocr_image_bytes", fake_ocr_bytes)
    monkeypatch.setattr(video_channels, "ocr_image", fail)
    rec = _Recorder()
    _mount(monkeypatch, rec)
    state = ensure_index(str(video), cfg)

    out = analyze_smart_video(str(video), cfg, frames=2, crop="center")
    group_calls = [c for c in rec.labeled if "本组是第" in c["prompt"]]
    assert "CROP 屏幕文字" not in group_calls[0]["prompt"]
    assert "CROP 屏幕文字" in out
    assert "使用裁剪后的分析帧" in out
    assert bytes_calls
    assert Image.open(io.BytesIO(bytes_calls[0])).size == (96, 72)
    ocr_data = json.loads(
        (state.cache_dir / "ocr.json").read_text(encoding="utf-8")
    )
    assert any(key.endswith("|ccenter") for key in ocr_data["frames"])
