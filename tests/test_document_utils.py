import pytest

from vision_mcp.config import Backend, Config
from vision_mcp.document_utils import parse_page_range, render_document
from vision_mcp.errors import VisionError


def _cfg(tmp_path):
    cfg = Config(
        active="local",
        backends={"local": Backend(base_url="http://x", api_key="k", model="m")},
    )
    cfg.paths.temp_dir = str(tmp_path)
    return cfg


def test_parse_pages_range():
    assert parse_page_range("1-3", 10) == [0, 1, 2]


def test_parse_pages_all():
    assert parse_page_range("all", 3) == [0, 1, 2]


def test_parse_pages_single():
    assert parse_page_range("2", 3) == [1]


def test_parse_pages_out_of_bounds():
    assert parse_page_range("9", 3) == []


def test_missing_file(tmp_path):
    with pytest.raises(VisionError) as ei:
        render_document(str(tmp_path / "no.pdf"), _cfg(tmp_path))
    assert ei.value.code == "file_not_found"


def test_unsupported_ext(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("x", encoding="utf-8")
    with pytest.raises(VisionError) as ei:
        render_document(str(f), _cfg(tmp_path))
    assert ei.value.code == "unsupported_format"


def test_render_pdf(tmp_path):
    import pymupdf as fitz

    pdf = tmp_path / "t.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Hello public-eye")
    doc.save(str(pdf))
    doc.close()

    images, total = render_document(str(pdf), _cfg(tmp_path))
    assert total == 1
    assert len(images) == 1
    assert images[0][:2] == b"\xff\xd8"  # JPEG 魔数
