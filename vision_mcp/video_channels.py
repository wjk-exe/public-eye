"""可选本地 OCR / ASR 通道：只调用外部可执行文件，不引入新的 Python 依赖。

- OCR：``tesseract``（可配置 ``video.ocr.exe`` / ``video.ocr.lang``）；
- ASR：whisper.cpp 的 ``whisper-cli`` + ggml 模型（``video.asr.exe`` / ``video.asr.model``）。

两个通道都是可选的：未安装、未配置或执行失败时返回明确状态，由 smart 跳过并写进返回文本，
不会让整个分析失败。ASR 结果缓存到视频缓存目录的 ``asr.json``。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .config import Config
from .video_index import IndexState, _atomic_write_text
from .video_utils import ffmpeg_exe

OCR_ALGO_VERSION = "video-ocr/1"
ASR_ALGO_VERSION = "video-asr/1"


class ChannelError(Exception):
    """OCR/ASR 通道的局部失败（调用方应跳过而不是失败整个分析）。"""


def find_executable(configured: str | None, candidates: Sequence[str]) -> str | None:
    """解析可执行文件：优先配置值（路径或 PATH 名称），否则按候选名在 PATH 中探测。"""
    if configured:
        path = Path(configured).expanduser()
        if path.is_file():
            return str(path)
        return shutil.which(configured)
    for name in candidates:
        found = shutil.which(name)
        if found:
            return found
    return None


def run_command(command: Sequence[str], timeout: float) -> subprocess.CompletedProcess:
    """执行外部命令（测试可 monkeypatch）。"""
    return subprocess.run(
        list(command),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=float(timeout),
    )


def _tail(text: str | None, limit: int = 300) -> str:
    return (text or "").strip()[-limit:]


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------


def ocr_available(cfg: Config) -> tuple[str | None, str]:
    """返回 (可执行文件, 不可用原因)。"""
    if not cfg.video.ocr.enabled:
        return None, "OCR 已禁用（video.ocr.enabled=false）"
    exe = find_executable(cfg.video.ocr.exe, ("tesseract",))
    if not exe:
        return None, "未找到 tesseract（可安装或配置 video.ocr.exe）"
    return exe, ""


def clean_extracted_text(text: str, max_chars: int = 600) -> str:
    """整理 OCR/ASR 文本：去空行、压缩空白、截断。"""
    lines = [line.strip() for line in (text or "").replace("\f", "\n").splitlines()]
    merged = " ".join(line for line in lines if line)
    merged = " ".join(merged.split())
    if max_chars > 0:
        merged = merged[:max_chars]
    return merged


def ocr_image(
    ocr_exe: str,
    image_path: str | Path,
    *,
    lang: str | None = None,
    timeout: float = 20.0,
) -> str:
    """对单张图片执行 tesseract OCR，返回文本。"""
    base = [str(ocr_exe), str(image_path), "stdout"]
    command = base + (["-l", lang] if lang else [])
    try:
        proc = run_command(command, timeout)
    except subprocess.TimeoutExpired:
        raise ChannelError(f"OCR 超时（{timeout}s）")
    except OSError as exc:
        raise ChannelError(f"OCR 启动失败: {exc}")
    if proc.returncode != 0:
        if lang:
            # 语言包缺失时回退到 tesseract 默认语言
            try:
                fallback = run_command(base, timeout)
            except (subprocess.TimeoutExpired, OSError) as exc:
                raise ChannelError(f"OCR 回退执行失败: {exc}")
            if fallback.returncode == 0:
                return clean_extracted_text(fallback.stdout)
            raise ChannelError(
                f"OCR 失败（tesseract 返回码 {proc.returncode}）: {_tail(proc.stderr)}"
            )
        raise ChannelError(
            f"OCR 失败（tesseract 返回码 {proc.returncode}）: {_tail(proc.stderr)}"
        )
    return clean_extracted_text(proc.stdout)


def ocr_image_bytes(
    ocr_exe: str,
    image_bytes: bytes,
    *,
    lang: str | None = None,
    timeout: float = 20.0,
    temp_dir: str | Path | None = None,
) -> str:
    """对图片字节执行 OCR；临时文件无论成功/失败/超时都会清理。"""
    if not image_bytes:
        raise ChannelError("OCR 图片为空")
    temp_path: Path | None = None
    try:
        base = Path(temp_dir) if temp_dir else None
        if base is not None:
            base.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=base, suffix=".jpg", delete=False
        ) as handle:
            handle.write(image_bytes)
            temp_path = Path(handle.name)
        # 句柄已关闭，Windows 下 tesseract 才能正常读取
        return ocr_image(ocr_exe, temp_path, lang=lang, timeout=timeout)
    except OSError as exc:
        raise ChannelError(f"OCR 临时文件失败: {exc}")
    finally:
        if temp_path is not None:
            try:
                temp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# ASR（whisper.cpp）
# ---------------------------------------------------------------------------


@dataclass
class AsrState:
    segments: list[dict] = field(default_factory=list)
    status: str = "unavailable"  # ok / cached / unavailable / failed
    note: str = ""

    @property
    def available(self) -> bool:
        return self.status in ("ok", "cached")


def asr_available(cfg: Config) -> tuple[str | None, str | None, str]:
    """返回 (可执行文件, 模型路径, 不可用原因)。"""
    asr = cfg.video.asr
    if not asr.enabled:
        return None, None, "ASR 已禁用（video.asr.enabled=false）"
    exe = find_executable(asr.exe, ("whisper-cli",))
    if not exe:
        return None, None, "未找到 whisper-cli（可安装 whisper.cpp 或配置 video.asr.exe）"
    if not asr.model:
        return None, None, "未配置 video.asr.model（whisper.cpp 的 ggml 模型路径）"
    model = Path(asr.model).expanduser()
    if not model.is_file():
        return None, None, f"ASR 模型文件不存在: {asr.model}"
    return exe, str(model), ""


def _read_asr_cache(path: Path, cfg: Config) -> list[dict] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("algo_version") != ASR_ALGO_VERSION:
        return None
    if payload.get("model") != cfg.video.asr.model:
        return None
    if payload.get("language") != cfg.video.asr.language:
        return None
    segments = payload.get("segments")
    if not isinstance(segments, list):
        return None
    return segments


def _parse_whisper_json(path: Path) -> list[dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ChannelError(f"无法读取 whisper 输出 JSON: {exc}")
    if not isinstance(payload, dict):
        raise ChannelError("whisper 输出 JSON 结构异常")
    segments: list[dict] = []
    for item in payload.get("transcription") or []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        offsets = item.get("offsets") or {}
        try:
            start = float(offsets.get("from")) / 1000.0
            end = float(offsets.get("to")) / 1000.0
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        segments.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    return segments


def ensure_asr(state: IndexState, cfg: Config) -> AsrState:
    """确保 ASR 转写存在（命中缓存则复用）；不可用/失败时返回状态而不抛异常。"""
    cache_path = state.cache_dir / "asr.json"
    cached = _read_asr_cache(cache_path, cfg)
    if cached is not None:
        return AsrState(segments=cached, status="cached", note=f"ASR 命中缓存（{len(cached)} 段）")

    exe, model, reason = asr_available(cfg)
    if not exe or not model:
        return AsrState(status="unavailable", note=reason)

    timeout = float(cfg.video.asr.timeout)
    ffmpeg = ffmpeg_exe(cfg)
    tmp_root = Path(cfg.paths.temp_dir)
    try:
        tmp_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        tmp_root = state.cache_dir
    try:
        with tempfile.TemporaryDirectory(dir=str(tmp_root)) as tmpdir:
            wav_path = Path(tmpdir) / "audio.wav"
            out_base = Path(tmpdir) / "transcript"
            extract = run_command(
                [
                    ffmpeg,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(state.path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    str(wav_path),
                ],
                timeout=max(60.0, timeout),
            )
            if extract.returncode != 0 or not wav_path.is_file():
                return AsrState(
                    status="failed",
                    note=f"ASR 音频提取失败: {_tail(extract.stderr)}",
                )
            command = [exe, "-m", model, "-f", str(wav_path), "-oj", "-of", str(out_base)]
            if cfg.video.asr.language:
                command += ["-l", str(cfg.video.asr.language)]
            proc = run_command(command, timeout)
            if proc.returncode != 0:
                return AsrState(
                    status="failed",
                    note=f"ASR 转写失败（whisper-cli 返回码 {proc.returncode}）: {_tail(proc.stderr)}",
                )
            json_path = out_base.with_suffix(".json")
            if not json_path.is_file():
                # 某些版本不带 -oj；退回到同名前缀 .json / .txt
                for candidate in (out_base.parent / (out_base.name + ".json"),):
                    if candidate.is_file():
                        json_path = candidate
                        break
            if not json_path.is_file():
                return AsrState(status="failed", note="ASR 未生成 JSON 输出（whisper-cli 需要支持 -oj）")
            try:
                segments = _parse_whisper_json(json_path)
            except ChannelError as exc:
                return AsrState(status="failed", note=str(exc))
    except subprocess.TimeoutExpired:
        return AsrState(status="failed", note=f"ASR 超时（{timeout}s）")
    except OSError as exc:
        return AsrState(status="failed", note=f"ASR 执行失败: {exc}")

    payload = {
        "algo_version": ASR_ALGO_VERSION,
        "model": cfg.video.asr.model,
        "language": cfg.video.asr.language,
        "segments": segments,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    try:
        _atomic_write_text(cache_path, json.dumps(payload, ensure_ascii=False, indent=2))
    except OSError:
        pass
    return AsrState(segments=segments, status="ok", note=f"ASR 转写完成（{len(segments)} 段）")


def transcript_for_range(
    segments: Sequence[dict],
    start: float,
    end: float,
    *,
    max_chars: int = 1200,
) -> str:
    """取与时间范围重叠的 ASR 文本，按时间顺序拼接并截断。"""
    parts: list[str] = []
    total = 0
    for segment in segments:
        try:
            seg_start = float(segment.get("start"))
            seg_end = float(segment.get("end"))
        except (TypeError, ValueError):
            continue
        if seg_end <= start - 0.05 or seg_start >= end + 0.05:
            continue
        text = str(segment.get("text") or "").strip()
        if not text:
            continue
        parts.append(text)
        total += len(text) + 1
        if max_chars > 0 and total >= max_chars:
            break
    merged = " ".join(parts)
    if max_chars > 0:
        merged = merged[:max_chars]
    return merged
