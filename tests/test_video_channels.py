import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import pytest

from vision_mcp import video_channels as vc
from vision_mcp.config import Backend, Config
from vision_mcp.video_index import ensure_index


def _cfg(tmp_path):
    cfg = Config(
        active="local",
        backends={"local": Backend(base_url="http://x", api_key="k", model="m")},
    )
    cfg.paths.data_dir = str(tmp_path / "data")
    cfg.paths.temp_dir = str(tmp_path / "temp")
    return cfg


def _video(tmp_path, duration=2):
    out = tmp_path / "v.mp4"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size=160x120:rate=10",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
        capture_output=True,
    )
    return out


def test_ocr_available_disabled_and_missing(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.video.ocr.enabled = False
    exe, note = vc.ocr_available(cfg)
    assert exe is None and "禁用" in note

    cfg.video.ocr.enabled = True
    cfg.video.ocr.exe = "definitely-not-exists-tesseract"
    exe, note = vc.ocr_available(cfg)
    assert exe is None and "tesseract" in note


def test_ocr_image_parses_and_cleans(tmp_path, monkeypatch):
    monkeypatch.setattr(
        vc,
        "run_command",
        lambda cmd, timeout: subprocess.CompletedProcess(
            cmd, 0, "  HELLO  世界 \n\n  WORLD ", ""
        ),
    )
    text = vc.ocr_image("tesseract", tmp_path / "f.jpg", lang="chi_sim+eng", timeout=5)
    assert text == "HELLO 世界 WORLD"


def test_ocr_image_retries_without_lang(tmp_path, monkeypatch):
    calls = []

    def fake(cmd, timeout):
        calls.append(list(cmd))
        if "-l" in cmd:
            return subprocess.CompletedProcess(cmd, 1, "", "Failed loading language")
        return subprocess.CompletedProcess(cmd, 0, "fallback text", "")

    monkeypatch.setattr(vc, "run_command", fake)
    assert vc.ocr_image("tesseract", "x.jpg", lang="chi_sim") == "fallback text"
    assert len(calls) == 2
    assert "-l" not in calls[1]


def test_ocr_image_raises_channel_error(monkeypatch):
    monkeypatch.setattr(
        vc,
        "run_command",
        lambda cmd, timeout: subprocess.CompletedProcess(cmd, 1, "", "boom"),
    )
    with pytest.raises(vc.ChannelError):
        vc.ocr_image("tesseract", "x.jpg")


def test_clean_extracted_text():
    assert vc.clean_extracted_text(" a \n\n b\f c ", max_chars=550) == "a b c"
    assert vc.clean_extracted_text("abcdef", max_chars=3) == "abc"


def test_asr_available_states(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.video.asr.enabled = False
    exe, model, reason = vc.asr_available(cfg)
    assert exe is None and "禁用" in reason

    cfg.video.asr.enabled = True
    cfg.video.asr.exe = "definitely-not-exists-whisper"
    exe, model, reason = vc.asr_available(cfg)
    assert exe is None and "whisper-cli" in reason

    cfg = _cfg(tmp_path)
    exe_file = tmp_path / "whisper-cli.exe"
    exe_file.write_bytes(b"fake")
    cfg.video.asr.exe = str(exe_file)
    cfg.video.asr.model = None
    exe, model, reason = vc.asr_available(cfg)
    assert exe is None and "model" in reason

    cfg.video.asr.model = str(tmp_path / "missing.bin")
    exe, model, reason = vc.asr_available(cfg)
    assert exe is None and "不存在" in reason


def test_ensure_asr_ok_and_cached(tmp_path, monkeypatch):
    video = _video(tmp_path)
    cfg = _cfg(tmp_path)
    exe_file = tmp_path / "whisper-cli.exe"
    exe_file.write_bytes(b"fake")
    model_file = tmp_path / "ggml-base.bin"
    model_file.write_bytes(b"fake")
    cfg.video.asr.exe = str(exe_file)
    cfg.video.asr.model = str(model_file)
    state = ensure_index(str(video), cfg)

    calls = []

    def fake_run(cmd, timeout):
        calls.append(list(cmd))
        if "ffmpeg" in Path(cmd[0]).name.lower():
            Path(cmd[-1]).write_bytes(b"RIFFfake")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        base = cmd[cmd.index("-of") + 1]
        Path(base + ".json").write_text(
            json.dumps(
                {
                    "transcription": [
                        {"offsets": {"from": 0, "to": 1500}, "text": "第一段"},
                        {"offsets": {"from": 1500, "to": 2600}, "text": "第二段"},
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(vc, "run_command", fake_run)
    result = vc.ensure_asr(state, cfg)
    assert result.status == "ok"
    assert len(result.segments) == 2
    assert result.segments[0]["text"] == "第一段"
    assert result.segments[1]["start"] == 1.5
    assert (state.cache_dir / "asr.json").is_file()
    assert len(calls) == 2  # 提取音频 + whisper-cli

    # 第二次命中 asr.json 缓存，不再调用外部命令
    result2 = vc.ensure_asr(state, cfg)
    assert result2.status == "cached"
    assert [s["text"] for s in result2.segments] == ["第一段", "第二段"]
    assert len(calls) == 2


def test_ensure_asr_failed_without_crashing(tmp_path, monkeypatch):
    video = _video(tmp_path)
    cfg = _cfg(tmp_path)
    exe_file = tmp_path / "whisper-cli.exe"
    exe_file.write_bytes(b"fake")
    model_file = tmp_path / "ggml-base.bin"
    model_file.write_bytes(b"fake")
    cfg.video.asr.exe = str(exe_file)
    cfg.video.asr.model = str(model_file)
    state = ensure_index(str(video), cfg)

    def fake_run(cmd, timeout):
        if "ffmpeg" in Path(cmd[0]).name.lower():
            Path(cmd[-1]).write_bytes(b"RIFFfake")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "whisper boom")

    monkeypatch.setattr(vc, "run_command", fake_run)
    result = vc.ensure_asr(state, cfg)
    assert result.status == "failed"
    assert "whisper-cli" in result.note
    assert result.segments == []

    def timeout_run(cmd, timeout):
        if "ffmpeg" in Path(cmd[0]).name.lower():
            Path(cmd[-1]).write_bytes(b"RIFFfake")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(vc, "run_command", timeout_run)
    result2 = vc.ensure_asr(state, cfg)
    assert result2.status == "failed"
    assert "超时" in result2.note


def test_transcript_for_range():
    segments = [
        {"start": 0, "end": 2, "text": "A"},
        {"start": 2, "end": 4, "text": "B"},
        {"start": 10, "end": 12, "text": "C"},
    ]
    assert vc.transcript_for_range(segments, 1.5, 3.5) == "A B"
    assert vc.transcript_for_range(segments, 5, 9) == ""
    assert len(vc.transcript_for_range(segments, 0, 12, max_chars=3)) <= 3


def test_ocr_image_bytes_success_cleans_temp(tmp_path, monkeypatch):
    captured = {}
    temp_dir = tmp_path / "temp"

    def fake_ocr(exe, image_path, *, lang=None, timeout=20.0):
        captured["path"] = Path(image_path)
        captured["bytes"] = Path(image_path).read_bytes()
        captured["lang"] = lang
        captured["timeout"] = timeout
        return "HELLO"

    monkeypatch.setattr(vc, "ocr_image", fake_ocr)
    text = vc.ocr_image_bytes(
        "tesseract",
        b"image-bytes",
        lang="chi_sim",
        timeout=7,
        temp_dir=temp_dir,
    )
    assert text == "HELLO"
    assert captured["bytes"] == b"image-bytes"
    assert captured["lang"] == "chi_sim"
    assert captured["timeout"] == 7.0
    assert not captured["path"].exists()
    assert list(temp_dir.glob("*.jpg")) == []


def test_ocr_image_bytes_cleans_temp_on_channel_error(tmp_path, monkeypatch):
    captured = {}
    temp_dir = tmp_path / "temp"

    def fake_ocr(exe, image_path, *, lang=None, timeout=20.0):
        captured["path"] = Path(image_path)
        raise vc.ChannelError("boom")

    monkeypatch.setattr(vc, "ocr_image", fake_ocr)
    with pytest.raises(vc.ChannelError):
        vc.ocr_image_bytes("tesseract", b"image-bytes", temp_dir=temp_dir)
    assert not captured["path"].exists()
    assert list(temp_dir.glob("*.jpg")) == []


def test_ocr_image_bytes_cleans_temp_on_timeout(tmp_path, monkeypatch):
    temp_dir = tmp_path / "temp"

    def fake_run(cmd, timeout):
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(vc, "run_command", fake_run)
    with pytest.raises(vc.ChannelError):
        vc.ocr_image_bytes(
            "tesseract", b"image-bytes", timeout=1, temp_dir=temp_dir
        )
    assert list(temp_dir.glob("*.jpg")) == []
