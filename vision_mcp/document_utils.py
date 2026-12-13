"""文档渲染：pdf 直接渲染；docx / pptx 先经 LibreOffice 转 pdf，再渲染为图片。"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf as fitz  # PyMuPDF

from .config import Config
from .errors import VisionError
from .image_utils import prepare_image

_DOC_EXTS = {".pdf", ".docx", ".pptx"}


def find_soffice(cfg: Config) -> str:
    if cfg.document.soffice_exe:
        p = Path(cfg.document.soffice_exe).expanduser()
        if p.is_file():
            return str(p)
        raise VisionError("soffice_unavailable", f"配置的 document.soffice_exe 不存在: {p}")

    exe = shutil.which("soffice") or shutil.which("soffice.exe")
    if exe:
        return exe

    if sys.platform == "win32":
        candidates = [
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        ]
        for c in candidates:
            if Path(c).is_file():
                return c

    raise VisionError(
        "soffice_unavailable",
        "未找到 LibreOffice（soffice）。处理 docx/pptx 需要安装 LibreOffice，"
        "或在 config.yaml 的 document.soffice_exe 指定其路径。PDF 文件不需要 LibreOffice。",
    )


def parse_page_range(spec: str, total: int) -> list[int]:
    """把 '1-5' / 'all' / '1,3,5' 解析为 0-based 页索引列表。"""
    if not spec or spec.strip().lower() == "all":
        return list(range(total))
    result: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                a, b = part.split("-", 1)
                start, end = int(a), int(b)
            else:
                start = end = int(part)
        except ValueError:
            raise VisionError("unsupported_format", f"无法解析页范围: {spec!r}")
        for page_no in range(start, end + 1):
            idx = page_no - 1
            if 0 <= idx < total:
                result.add(idx)
    return sorted(result)


def _convert_to_pdf(soffice: str, src: Path, outdir: str) -> Path:
    proc = subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf", "--outdir", outdir, str(src)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    pdf_path = Path(outdir) / (src.stem + ".pdf")
    if not pdf_path.is_file():
        raise VisionError(
            "document_convert_failed",
            f"LibreOffice 转换失败: {proc.stderr[-500:] or '未生成 PDF'}",
        )
    return pdf_path


def render_document(path: str, cfg: Config, pages_spec: str = "all") -> tuple[list[bytes], int]:
    """把文档渲染为图片字节列表（按页）。返回 (images, 总页数)。"""
    p = Path(path).expanduser()
    if not p.is_file():
        raise VisionError("file_not_found", f"文件不存在: {path}")
    ext = p.suffix.lower()
    if ext not in _DOC_EXTS:
        raise VisionError("unsupported_format", f"不支持的文档格式: {ext}（可选 pdf/docx/pptx）")

    tmp_root = Path(cfg.paths.temp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        if ext == ".pdf":
            pdf_path = p
        else:
            soffice = find_soffice(cfg)
            pdf_path = _convert_to_pdf(soffice, p, tmpdir)
        return _render_pdf(pdf_path, cfg, pages_spec)


def extract_text(path: str, cfg: Config, pages_spec: str = "all") -> tuple[str, int]:
    """text 模式：提取文档文字（docx/pptx 先转 pdf）。返回 (text, 总页数)。"""
    p = Path(path).expanduser()
    if not p.is_file():
        raise VisionError("file_not_found", f"文件不存在: {path}")
    ext = p.suffix.lower()
    if ext not in _DOC_EXTS:
        raise VisionError("unsupported_format", f"不支持的文档格式: {ext}（可选 pdf/docx/pptx）")

    tmp_root = Path(cfg.paths.temp_dir)
    tmp_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        if ext == ".pdf":
            pdf_path = p
        else:
            pdf_path = _convert_to_pdf(find_soffice(cfg), p, tmpdir)

        doc = fitz.open(str(pdf_path))
        try:
            total = doc.page_count
            indices = parse_page_range(pages_spec, total)[: cfg.document.max_pages]
            pages_text = [doc.load_page(idx).get_text() for idx in indices]
            return "\n\n".join(pages_text).strip(), total
        finally:
            doc.close()


def _render_pdf(pdf_path: Path, cfg: Config, pages_spec: str) -> tuple[list[bytes], int]:
    doc = fitz.open(str(pdf_path))
    try:
        total = doc.page_count
        indices = parse_page_range(pages_spec, total)[: cfg.document.max_pages]
        if not indices:
            raise VisionError("unsupported_format", f"页范围 {pages_spec!r} 未匹配任何页（共 {total} 页）")
        zoom = cfg.document.dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        images: list[bytes] = []
        for idx in indices:
            pix = doc.load_page(idx).get_pixmap(matrix=matrix)
            images.append(prepare_image(pix.tobytes("png"), cfg.image.max_edge))
        return images, total
    finally:
        doc.close()
