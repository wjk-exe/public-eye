import httpx
import openai
import pytest

from vision_mcp.config import Backend
from vision_mcp.errors import VisionError
from vision_mcp.vlm import call_vlm, encode_image_data_url


class _Msg:
    content = "hello"


class _Choice:
    message = _Msg()


class _Response:
    choices = [_Choice()]


class _Completions:
    def __init__(self, result=None, exc=None):
        self.result = result
        self.exc = exc

    def create(self, **kwargs):
        if self.exc:
            raise self.exc
        return self.result


class _Chat:
    def __init__(self, completions):
        self.completions = completions


class _FakeClient:
    def __init__(self, result=None, exc=None):
        self.chat = _Chat(_Completions(result, exc))


def _backend():
    return Backend(base_url="http://x/v1", api_key="k", model="m")


def test_encode_image_data_url():
    url = encode_image_data_url(b"abc")
    assert url.startswith("data:image/jpeg;base64,")


def test_call_vlm_ok(monkeypatch):
    monkeypatch.setattr(
        "vision_mcp.vlm.openai.OpenAI",
        lambda **kw: _FakeClient(result=_Response()),
    )
    assert call_vlm(_backend(), [b"img"], "prompt") == "hello"


def test_call_vlm_timeout(monkeypatch):
    exc = openai.APITimeoutError(request=httpx.Request("POST", "http://x"))
    monkeypatch.setattr(
        "vision_mcp.vlm.openai.OpenAI",
        lambda **kw: _FakeClient(exc=exc),
    )
    with pytest.raises(VisionError) as ei:
        call_vlm(_backend(), [b"img"], "prompt")
    assert ei.value.code == "timeout"


def test_call_vlm_connection_error(monkeypatch):
    exc = openai.APIConnectionError(request=httpx.Request("POST", "http://x"))
    monkeypatch.setattr(
        "vision_mcp.vlm.openai.OpenAI",
        lambda **kw: _FakeClient(exc=exc),
    )
    with pytest.raises(VisionError) as ei:
        call_vlm(_backend(), [b"img"], "prompt")
    assert ei.value.code == "endpoint_unreachable"


def test_call_vlm_empty_response(monkeypatch):
    class _EmptyMsg:
        content = ""

    class _EmptyChoice:
        message = _EmptyMsg()

    class _EmptyResponse:
        choices = [_EmptyChoice()]

    monkeypatch.setattr(
        "vision_mcp.vlm.openai.OpenAI",
        lambda **kw: _FakeClient(result=_EmptyResponse()),
    )
    with pytest.raises(VisionError) as ei:
        call_vlm(_backend(), [b"img"], "prompt")
    assert ei.value.code == "model_not_vision_capable"
