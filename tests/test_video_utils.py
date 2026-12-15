import subprocess

import imageio_ffmpeg
import pytest

from vision_mcp.config import Backend, Config
from vision_mcp.errors import VisionError
from vision_mcp.video_utils import extract_frames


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
