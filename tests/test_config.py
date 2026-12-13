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
