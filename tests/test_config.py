import pytest

from vision_mcp.config import load_config
from vision_mcp.errors import VisionError


def _write(tmp_path, text):
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return str(p)


VALID = """
llm:
  active: local
  backends:
    local:
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
      model: qwen3-vl:4b
server:
  port: 9000
"""


def test_load_valid(tmp_path):
    cfg = load_config(_write(tmp_path, VALID))
    assert cfg.active == "local"
    assert cfg.backend.model == "qwen3-vl:4b"
    assert cfg.server.port == 9000
    assert cfg.security.allow_private_network is False


def test_multiple_backends(tmp_path):
    text = """
llm:
  active: cloud
  backends:
    local:
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
      model: qwen3-vl:4b
    cloud:
      base_url: https://api.example.com/v1
      api_key: secret
      model: some-vision-model
"""
    cfg = load_config(_write(tmp_path, text))
    assert cfg.active == "cloud"
    assert cfg.backend.model == "some-vision-model"


def test_missing_field(tmp_path):
    text = """
llm:
  active: local
  backends:
    local:
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
"""
    with pytest.raises(VisionError) as ei:
        load_config(_write(tmp_path, text))
    assert ei.value.code == "config_invalid"
    assert "model" in ei.value.message


def test_active_not_exist(tmp_path):
    text = """
llm:
  active: nope
  backends:
    local:
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
      model: qwen3-vl:4b
"""
    with pytest.raises(VisionError) as ei:
        load_config(_write(tmp_path, text))
    assert ei.value.code == "config_invalid"


def test_bad_scheme(tmp_path):
    text = """
llm:
  active: local
  backends:
    local:
      base_url: 127.0.0.1:11434/v1
      api_key: ollama
      model: qwen3-vl:4b
"""
    with pytest.raises(VisionError) as ei:
        load_config(_write(tmp_path, text))
    assert ei.value.code == "config_invalid"


def test_no_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(VisionError) as ei:
        load_config(None)
    assert ei.value.code == "config_invalid"


def test_video_index_smart_defaults(tmp_path):
    cfg = load_config(_write(tmp_path, VALID))
    index = cfg.video.index
    assert index.max_gap_seconds == 1.0
    assert index.diff_scale == 64
    assert index.dynamic_fps == 2.0
    assert index.diff_threshold is None
    assert index.diff_mad_k == 4.0
    assert index.candidate_budget == 0
    assert index.scan_timeout == 1200.0
    assert cfg.video.probe_timeout == 15.0
    assert cfg.video.frame_timeout == 30.0
    assert cfg.video.extract_timeout == 600.0
    smart = cfg.video.smart
    assert smart.batch_frames == 8
    assert smart.budget_frames == 16
    assert smart.frame_edge == 1024
    assert smart.max_output_tokens == 512
    assert smart.think is None
    assert smart.range_dense_fps == 4.0


def test_video_index_smart_overrides(tmp_path):
    text = (
        VALID
        + """
video:
  index:
    max_gap_seconds: 0.5
    diff_scale: 32
    dynamic_fps: 3.0
    diff_threshold: 0.2
    diff_mad_k: 5.0
    candidate_budget: 100
  smart:
    batch_frames: 4
    budget_frames: 8
    frame_edge: 768
    max_output_tokens: 256
    think: false
    range_dense_fps: 6.0
"""
    )
    cfg = load_config(_write(tmp_path, text))
    index = cfg.video.index
    assert index.max_gap_seconds == 0.5
    assert index.diff_scale == 32
    assert index.dynamic_fps == 3.0
    assert index.diff_threshold == 0.2
    assert index.diff_mad_k == 5.0
    assert index.candidate_budget == 100
    smart = cfg.video.smart
    assert smart.batch_frames == 4
    assert smart.budget_frames == 8
    assert smart.frame_edge == 768
    assert smart.max_output_tokens == 256
    assert smart.think is False
    assert smart.range_dense_fps == 6.0


def test_video_p0_p1_defaults(tmp_path):
    cfg = load_config(_write(tmp_path, VALID))
    smart = cfg.video.smart
    assert smart.auto_budget is True
    assert smart.auto_fps == 2.0
    assert smart.min_frames == 1
    assert smart.context_tokens == 32768
    assert smart.output_reserve_tokens == 4096
    assert smart.tokens_per_frame == 0
    assert smart.dedup is True
    assert smart.dedup_hamming == 0
    assert smart.dedup_color_delta == 2
    memory = smart.memory
    assert memory.enabled is True
    assert memory.top_k == 3
    assert memory.min_score == 0.08
    assert memory.dense_fps == 4.0
    assert memory.focus is True
    assert memory.focus_ratio == 0.5
    assert memory.context_chars == 600
    assert cfg.video.ocr.enabled is True
    assert cfg.video.ocr.exe is None
    assert cfg.video.ocr.lang is None
    assert cfg.video.ocr.timeout == 20.0
    assert cfg.video.ocr.max_chars == 600
    assert cfg.video.asr.enabled is True
    assert cfg.video.asr.exe is None
    assert cfg.video.asr.model is None
    assert cfg.video.asr.language is None
    assert cfg.video.asr.timeout == 600.0
    assert cfg.video.asr.max_chars == 1200


def test_video_p0_p1_overrides(tmp_path):
    text = (
        VALID
        + """
video:
  ocr:
    enabled: false
    exe: "C:/tools/tesseract.exe"
    lang: "chi_sim+eng"
    timeout: 30
    max_chars: 300
  asr:
    enabled: true
    exe: "C:/tools/whisper-cli.exe"
    model: "C:/models/ggml-base.bin"
    language: zh
    timeout: 300
    max_chars: 900
  smart:
    auto_budget: false
    auto_fps: 1.0
    min_frames: 2
    context_tokens: 16384
    output_reserve_tokens: 2048
    tokens_per_frame: 1200
    dedup: false
    dedup_hamming: 5
    dedup_color_delta: 30
    memory:
      enabled: false
      top_k: 5
      min_score: 0.2
      dense_fps: 6.0
      focus: false
      focus_ratio: 0.7
      context_chars: 900
"""
    )
    cfg = load_config(_write(tmp_path, text))
    assert cfg.video.ocr.enabled is False
    assert cfg.video.ocr.exe == "C:/tools/tesseract.exe"
    assert cfg.video.ocr.lang == "chi_sim+eng"
    assert cfg.video.ocr.timeout == 30.0
    assert cfg.video.ocr.max_chars == 300
    assert cfg.video.asr.enabled is True
    assert cfg.video.asr.exe == "C:/tools/whisper-cli.exe"
    assert cfg.video.asr.model == "C:/models/ggml-base.bin"
    assert cfg.video.asr.language == "zh"
    assert cfg.video.asr.timeout == 300.0
    assert cfg.video.asr.max_chars == 900
    smart = cfg.video.smart
    assert smart.auto_budget is False
    assert smart.auto_fps == 1.0
    assert smart.min_frames == 2
    assert smart.context_tokens == 16384
    assert smart.output_reserve_tokens == 2048
    assert smart.tokens_per_frame == 1200
    assert smart.dedup is False
    assert smart.dedup_hamming == 5
    assert smart.dedup_color_delta == 30
    memory = smart.memory
    assert memory.enabled is False
    assert memory.top_k == 5
    assert memory.min_score == 0.2
    assert memory.dense_fps == 6.0
    assert memory.focus is False
    assert memory.focus_ratio == 0.7
    assert memory.context_chars == 900


def test_video_output_limit_null_is_unlimited(tmp_path):
    text = (
        VALID
        + """
video:
  smart:
    max_output_tokens: null
"""
    )
    cfg = load_config(_write(tmp_path, text))
    assert cfg.video.smart.max_output_tokens is None


def test_video_output_limit_zero_is_unlimited(tmp_path):
    text = (
        VALID
        + """
video:
  smart:
    max_output_tokens: 0
"""
    )
    cfg = load_config(_write(tmp_path, text))
    assert cfg.video.smart.max_output_tokens is None


def test_backend_api_style_and_timeouts_override(tmp_path):
    text = """
llm:
  active: local
  backends:
    local:
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
      model: qwen3-vl:4b
    native:
      base_url: http://127.0.0.1:11434
      api_key: ollama
      model: qwen3-vl:4b
      api_style: ollama
      num_ctx: 4096
video:
  probe_timeout: 5
  frame_timeout: 6
  extract_timeout: 7
  index:
    scan_timeout: 60
  smart:
    max_output_tokens: 128
"""
    cfg = load_config(_write(tmp_path, text))
    assert cfg.video.probe_timeout == 5.0
    assert cfg.video.frame_timeout == 6.0
    assert cfg.video.extract_timeout == 7.0
    assert cfg.video.index.scan_timeout == 60.0
    assert cfg.video.smart.max_output_tokens == 128
    assert cfg.backends["native"].api_style == "ollama"
    assert cfg.backends["native"].num_ctx == 4096


def test_optional_total_timeouts_allow_zero_and_null(tmp_path):
    text = """
llm:
  active: local
  backends:
    local:
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
      model: qwen3-vl:4b
video:
  index:
    scan_timeout: 0
"""
    cfg = load_config(_write(tmp_path, text))
    assert cfg.video.index.scan_timeout is None


def test_bad_api_style_is_invalid(tmp_path):
    text = """
llm:
  active: local
  backends:
    local:
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
      model: qwen3-vl:4b
      api_style: unknown
"""
    with pytest.raises(VisionError) as ei:
        load_config(_write(tmp_path, text))
    assert ei.value.code == "config_invalid"
    assert "api_style" in ei.value.message
