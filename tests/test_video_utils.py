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
