"""图片获取与预处理：本地路径 / 公网 URL、EXIF 旋正、长边缩放。"""

from __future__ import annotations

import io
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlparse

import httpx
from PIL import Image, ImageOps

from .config import Config
from .errors import VisionError

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


def is_remote_url(value: str) -> bool:
    return value.lower().startswith(("http://", "https://"))


def _is_private_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise VisionError("download_failed", f"无法解析域名 {host}: {exc}")
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return True
    return False


def validate_url(url: str, allow_private: bool) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise VisionError("url_blocked", f"仅支持 http/https URL，当前: {parsed.scheme}")
    host = parsed.hostname
    if not host:
        raise VisionError("url_blocked", f"URL 缺少主机名: {url}")
    if not allow_private and _is_private_host(host):
        raise VisionError("url_blocked", f"禁止访问内网/回环地址: {host}")


def _check_size(size: int, max_mb: float, source: str) -> None:
    if size > max_mb * 1024 * 1024:
        raise VisionError(
            "file_too_large",
            f"{source} 大小 {size / 1024 / 1024:.1f}MB 超过上限 {max_mb}MB",
        )


def _load_local(path: str, cfg: Config) -> bytes:
    p = Path(path).expanduser()
    if not p.is_file():
        raise VisionError("file_not_found", f"文件不存在: {path}")
    if p.suffix.lower() not in _IMAGE_EXTS:
        raise VisionError("unsupported_format", f"不支持的图片格式: {p.suffix}")
    data = p.read_bytes()
    _check_size(len(data), cfg.image.max_size_mb, str(p))
    return data


def _load_remote(url: str, cfg: Config) -> bytes:
    validate_url(url, cfg.security.allow_private_network)
    try:
        with httpx.stream(
            "GET", url, timeout=cfg.image.url_timeout, follow_redirects=True
        ) as resp:
            if resp.status_code != 200:
                raise VisionError("download_failed", f"下载失败（HTTP {resp.status_code}）: {url}")
            ctype = resp.headers.get("content-type", "")
            if not ctype.startswith("image/"):
                raise VisionError(
                    "unsupported_format", f"URL 返回的不是图片（content-type={ctype}）"
                )
            limit = int(cfg.image.max_size_mb * 1024 * 1024)
            buf = bytearray()
            for chunk in resp.iter_bytes():
                buf.extend(chunk)
                if len(buf) > limit:
                    raise VisionError(
                        "file_too_large", f"下载内容超过上限 {cfg.image.max_size_mb}MB"
                    )
            return bytes(buf)
    except httpx.HTTPError as exc:
        raise VisionError("download_failed", f"下载失败: {exc}")


def load_image_bytes(source: str, cfg: Config) -> bytes:
    if is_remote_url(source):
        return _load_remote(source, cfg)
    return _load_local(source, cfg)


def prepare_image(image_bytes: bytes, max_edge: int) -> bytes:
    """EXIF 旋正、长边缩放、统一转 JPEG。"""
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.load()
    except Exception as exc:
        raise VisionError("unsupported_format", f"无法识别图片内容: {exc}")

    img = ImageOps.exif_transpose(img)

    # 透明图贴白底，避免转 JPEG 后背景发黑
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")

    w, h = img.size
    scale = min(1.0, max_edge / max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)

    out = io.BytesIO()
    img.save(out, format="JPEG", quality=90)
    return out.getvalue()


def load_and_prepare(source: str, cfg: Config) -> bytes:
    raw = load_image_bytes(source, cfg)
    return prepare_image(raw, cfg.image.max_edge)


def load_and_prepare_many(sources: list[str], cfg: Config) -> list[bytes]:
    return [load_and_prepare(s, cfg) for s in sources]
