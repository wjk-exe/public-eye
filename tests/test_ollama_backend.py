import io
import json
import socket
import urllib.error

import pytest

from vision_mcp import ollama_backend
from vision_mcp.config import Backend
from vision_mcp.errors import VisionError


class _FakeResponse:
    def __init__(self, payload: dict):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self._payload).encode("utf-8")


def _backend(**kwargs):
    return Backend(
        base_url="http://127.0.0.1:11434/v1",
        api_key="ollama",
        model="qwen3-vl:4b",
        api_style="ollama",
        num_ctx=4096,
        **kwargs,
    )


def test_ollama_payload_think_num_ctx_and_images(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "message": {"content": "ok", "thinking": ""},
                "done_reason": "stop",
            }
        )

    monkeypatch.setattr(ollama_backend.urllib.request, "urlopen", fake_urlopen)
    text, finish, has_reasoning = ollama_backend.ollama_chat(
        _backend(temperature=0.2),
        [
            {"type": "text", "text": "prompt"},
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,QUJD"},
            },
        ],
        max_tokens=64,
        think=False,
        timeout=5.0,
    )
    assert text == "ok"
    assert finish == "stop"
    assert has_reasoning is False
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["timeout"] == 5.0
    payload = captured["payload"]
    assert payload["think"] is False
    assert payload["options"]["num_ctx"] == 4096
    assert payload["options"]["num_predict"] == 64
    assert payload["options"]["temperature"] == 0.2
    assert payload["messages"][0]["images"] == ["QUJD"]


def test_ollama_done_reason_length_and_thinking(monkeypatch):
    def fake_urlopen(request, timeout):
        return _FakeResponse(
            {
                "message": {"content": "", "thinking": "still thinking"},
                "done_reason": "length",
            }
        )

    monkeypatch.setattr(ollama_backend.urllib.request, "urlopen", fake_urlopen)
    text, finish, has_reasoning = ollama_backend.ollama_chat(
        _backend(), [{"type": "text", "text": "prompt"}]
    )
    assert text == ""
    assert finish == "length"
    assert has_reasoning is True


def test_ollama_timeout_maps_to_vision_error(monkeypatch):
    def fake_urlopen(request, timeout):
        raise socket.timeout("timed out")

    monkeypatch.setattr(ollama_backend.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(VisionError) as ei:
        ollama_backend.ollama_chat(
            _backend(), [{"type": "text", "text": "prompt"}], timeout=1
        )
    assert ei.value.code == "timeout"


def test_ollama_http_error_maps_to_endpoint_unreachable(monkeypatch):
    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 500, "boom", hdrs=None, fp=io.BytesIO(b"server error")
        )

    monkeypatch.setattr(ollama_backend.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(VisionError) as ei:
        ollama_backend.ollama_chat(
            _backend(), [{"type": "text", "text": "prompt"}]
        )
    assert ei.value.code == "endpoint_unreachable"
