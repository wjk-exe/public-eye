import io

import pytest
from PIL import Image

from vision_mcp.errors import VisionError
from vision_mcp.image_utils import is_remote_url, prepare_image, validate_url


def _png(w, h, mode="RGB"):
    color = (255, 0, 0) if mode == "RGB" else (255, 0, 0, 0)  # RGBA 用全透明
    img = Image.new(mode, (w, h), color)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_is_remote_url():
    assert is_remote_url("http://example.com/a.png")
    assert is_remote_url("https://example.com/a.png")
    assert not is_remote_url("C:/pictures/a.png")
    assert not is_remote_url("./a.png")


def test_validate_url_blocks_private():
    with pytest.raises(VisionError) as ei:
        validate_url("http://127.0.0.1/a.png", allow_private=False)
    assert ei.value.code == "url_blocked"


def test_validate_url_allows_private_when_configured():
    validate_url("http://127.0.0.1/a.png", allow_private=True)


def test_validate_url_public_ok():
    validate_url("https://example.com/a.png", allow_private=False)


def test_validate_url_bad_scheme():
    with pytest.raises(VisionError) as ei:
        validate_url("ftp://example.com/a.png", allow_private=False)
    assert ei.value.code == "url_blocked"


def test_prepare_scales_long_edge():
    out = prepare_image(_png(3000, 1000), max_edge=1536)
    img = Image.open(io.BytesIO(out))
    assert img.format == "JPEG"
    assert max(img.size) <= 1536


def test_prepare_keeps_small_image():
    out = prepare_image(_png(200, 100), max_edge=1536)
    img = Image.open(io.BytesIO(out))
    assert img.size == (200, 100)


def test_prepare_transparent_to_white():
    out = prepare_image(_png(10, 10, mode="RGBA"), max_edge=1536)
    img = Image.open(io.BytesIO(out)).convert("RGB")
    # 透明区域应贴成白底
    assert img.getpixel((0, 0)) == (255, 255, 255)


def test_prepare_invalid_bytes():
    with pytest.raises(VisionError) as ei:
        prepare_image(b"not an image", max_edge=1536)
    assert ei.value.code == "unsupported_format"
