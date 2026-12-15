import subprocess

import imageio_ffmpeg
import pytest

import vision_mcp.video_utils as video_utils
from vision_mcp.config import Backend, Config
from vision_mcp.errors import VisionError
from vision_mcp.video_utils import extract_frame_jpeg, extract_frames, probe_media


def _cfg(tmp_path):
    cfg = Config(
        active="local",
        backends={"local": Backend(base_url="http://x", api_key="k", model="m")},
    )
    cfg.paths.temp_dir = str(tmp_path)
    return cfg


def test_missing_file(tmp_path):
    with pytest.raises(VisionError) as ei:
        extract_frames(str(tmp_path / "no.mp4"), _cfg(tmp_path))
    assert ei.value.code == "file_not_found"


def test_unknown_strategy(tmp_path):
    f = tmp_path / "x.mp4"
    f.write_bytes(b"")
    with pytest.raises(VisionError) as ei:
        extract_frames(str(f), _cfg(tmp_path), strategy="bad")
    assert ei.value.code == "unsupported_format"


def _make_video(tmp_path):
    out = tmp_path / "sample.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=160x120:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


@pytest.mark.parametrize("strategy", ["scene", "uniform", "all"])
def test_extract_frames_real_video(tmp_path, strategy):
    video = _make_video(tmp_path)
    frames = extract_frames(str(video), _cfg(tmp_path), frames=4, strategy=strategy)
    assert 1 <= len(frames) <= 4
    assert frames[0][:2] == b"\xff\xd8"


def test_probe_media_timeout_maps_to_vision_error(monkeypatch):
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", kwargs.get("timeout") or 1)

    monkeypatch.setattr(video_utils.subprocess, "run", fake_run)
    with pytest.raises(VisionError) as ei:
        probe_media("ffmpeg", "x.mp4", timeout=1)
    assert ei.value.code == "timeout"


def test_extract_frame_jpeg_timeout_maps_to_vision_error(monkeypatch):
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", kwargs.get("timeout") or 1)

    monkeypatch.setattr(video_utils.subprocess, "run", fake_run)
    with pytest.raises(VisionError) as ei:
        extract_frame_jpeg("ffmpeg", "x.mp4", 0.0, 320, timeout=1)
    assert ei.value.code == "timeout"


def test_extract_frames_timeout_maps_to_vision_error(tmp_path, monkeypatch):
    fake = tmp_path / "x.mp4"
    fake.write_bytes(b"")
    monkeypatch.setattr(video_utils, "probe_duration", lambda *a, **k: 2.0)

    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffmpeg", kwargs.get("timeout") or 1)

    monkeypatch.setattr(video_utils.subprocess, "run", fake_run)
    with pytest.raises(VisionError) as ei:
        extract_frames(str(fake), _cfg(tmp_path), frames=2)
    assert ei.value.code == "timeout"
