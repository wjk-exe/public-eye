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


def test_call_vlm_text_think_unsupported_falls_back(monkeypatch):
    import vision_mcp.vlm as vlm

    monkeypatch.setattr(vlm, "_THINK_SUPPORTED", {})
    seen = []

    class _ThinkCompletions:
        def create(self, **kwargs):
            seen.append(dict(kwargs))
            if kwargs.get("extra_body") is not None:
                raise openai.BadRequestError(
                    "unsupported parameter: think",
                    response=httpx.Response(
                        400, request=httpx.Request("POST", "http://x")
                    ),
                    body=None,
                )
            return _Response()

    class _ThinkChat:
        completions = _ThinkCompletions()

    class _ThinkClient:
        chat = _ThinkChat()

    monkeypatch.setattr(vlm.openai, "OpenAI", lambda **kw: _ThinkClient())

    assert vlm.call_vlm_text(_backend(), "prompt", think=False) == "hello"
    assert len(seen) == 2
    assert seen[0]["extra_body"] == {"think": False}
    assert "extra_body" not in seen[1]
    assert vlm.think_unsupported(_backend()) is True


def test_call_vlm_labeled_interleaves_labels(monkeypatch):
    import vision_mcp.vlm as vlm

    captured = {}

    class _CaptureCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _Response()

    class _CaptureChat:
        completions = _CaptureCompletions()

    class _CaptureClient:
        chat = _CaptureChat()

    monkeypatch.setattr(vlm.openai, "OpenAI", lambda **kw: _CaptureClient())

    text = vlm.call_vlm_labeled(
        _backend(), [("帧 1 t=00:01.0", b"img1"), ("帧 2 t=00:02.0", b"img2")], "prompt"
    )
    assert text == "hello"
    content = captured["messages"][0]["content"]
    types = [block["type"] for block in content]
    assert types == ["text", "text", "image_url", "text", "image_url"]
    assert content[1]["text"] == "帧 1 t=00:01.0"
    assert content[3]["text"] == "帧 2 t=00:02.0"
    assert "max_tokens" not in captured  # 未传时不设置


def _make_response(content: str, finish_reason: str | None):
    class _Msg:
        model_extra = {}

    _Msg.content = content
    reason = finish_reason

    class _Choice:
        message = _Msg()
        finish_reason = reason

    class _Resp:
        choices = [_Choice()]

    return _Resp()


def test_think_ignored_when_response_still_has_reasoning(monkeypatch):
    import vision_mcp.vlm as vlm

    monkeypatch.setattr(vlm, "_THINK_SUPPORTED", {})
    calls = []

    class _Msg:
        content = "ok"
        model_extra = {"reasoning": "still thinking"}

    class _Choice:
        message = _Msg()
        finish_reason = "stop"

    class _Resp:
        choices = [_Choice()]

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return _Resp()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr(vlm.openai, "OpenAI", lambda **kw: _Client())

    assert vlm.call_vlm_text(_backend(), "prompt", think=False) == "ok"
    assert calls[0]["extra_body"] == {"think": False}
    assert vlm.think_unsupported(_backend()) is True
    # 第二次请求不再附带 think（已确认被端点忽略）
    assert vlm.call_vlm_text(_backend(), "prompt", think=False) == "ok"
    assert "extra_body" not in calls[1]


def test_output_truncated_retries_with_higher_limit(monkeypatch):
    import vision_mcp.vlm as vlm

    monkeypatch.setattr(vlm, "_OUTPUT_BOOST_EVENTS", [])
    calls = []

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return _make_response("", "length")
            return _make_response("ok", "stop")

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr(vlm.openai, "OpenAI", lambda **kw: _Client())

    assert vlm.call_vlm_text(_backend(), "prompt", max_tokens=512) == "ok"
    assert len(calls) == 2
    assert calls[0]["max_tokens"] == 512
    assert calls[1]["max_tokens"] == 2048  # 思考型模型输出被截断时自动提升上限
    events = vlm.output_boost_events()
    assert events[-1]["from"] == 512
    assert events[-1]["to"] == 2048
    assert events[-1]["finish"] == "stop"


def test_output_truncated_empty_raises_explicit_error(monkeypatch):
    import vision_mcp.vlm as vlm

    monkeypatch.setattr(vlm, "_OUTPUT_BOOST_EVENTS", [])
    calls = []

    class _Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return _make_response("", "length")

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr(vlm.openai, "OpenAI", lambda **kw: _Client())

    with pytest.raises(VisionError) as ei:
        vlm.call_vlm_text(_backend(), "prompt", max_tokens=512)
    assert ei.value.code == "model_output_truncated"
    assert "max_output_tokens" in ei.value.message
    assert len(calls) == 6  # 512 → 2048 → 4096 → 8192 → 16384 → 32768
    assert [c["max_tokens"] for c in calls] == [512, 2048, 4096, 8192, 16384, 32768]
    events = vlm.output_boost_events()
    assert events[-1]["from"] == 512
    assert events[-1]["to"] == 32768
    assert events[-1]["finish"] == "length"


def test_unlimited_output_omits_max_tokens(monkeypatch):
    import vision_mcp.vlm as vlm

    captured = []

    class _Completions:
        def create(self, **kwargs):
            captured.append(kwargs)
            return _Response()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr(vlm.openai, "OpenAI", lambda **kw: _Client())
    assert (
        vlm.call_vlm_labeled(
            _backend(),
            [("帧 1 t=00:01.0", b"img")],
            "prompt",
            max_tokens=None,
        )
        == "hello"
    )
    assert "max_tokens" not in captured[0]


def test_unlimited_output_truncated_mentions_context(monkeypatch):
    import vision_mcp.vlm as vlm

    monkeypatch.setattr(vlm, "_OUTPUT_BOOST_EVENTS", [])

    class _Completions:
        def create(self, **kwargs):
            return _make_response("", "length")

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr(vlm.openai, "OpenAI", lambda **kw: _Client())
    with pytest.raises(VisionError) as ei:
        vlm.call_vlm_text(_backend(), "prompt", max_tokens=None)
    assert ei.value.code == "model_output_truncated"
    assert "不限制" in ei.value.message
    assert "上下文" in ei.value.message


def test_per_call_timeout_is_passed_to_openai_client(monkeypatch):
    import vision_mcp.vlm as vlm

    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return _FakeClient(result=_Response())

    monkeypatch.setattr(vlm.openai, "OpenAI", fake_openai)
    assert vlm.call_vlm_text(_backend(), "prompt", timeout=7.5) == "hello"
    assert captured["timeout"] == 7.5


def test_native_think_false_but_reasoning_is_detected(monkeypatch):
    import vision_mcp.vlm as vlm

    monkeypatch.setattr(vlm, "_THINK_SUPPORTED", {})

    def fake_ollama(backend, content, *, max_tokens=None, think=None, timeout=None):
        return "42", "stop", True

    monkeypatch.setattr(vlm, "ollama_chat", fake_ollama)
    backend = Backend(
        base_url="http://127.0.0.1:11434",
        api_key="ollama",
        model="qwen3-vl:4b",
        api_style="ollama",
        num_ctx=4096,
    )
    assert vlm.call_vlm_text(backend, "prompt", think=False) == "42"
    # think:false 仍然产生 reasoning：代码能检测到，但不能据此认为思考已关闭
    assert vlm.think_unsupported(backend) is True


def test_ollama_api_style_uses_native_transport(monkeypatch):
    import vision_mcp.vlm as vlm

    monkeypatch.setattr(vlm, "_THINK_SUPPORTED", {})
    captured = {}

    def fake_ollama(backend, content, *, max_tokens=None, think=None, timeout=None):
        captured.update(
            {
                "backend": backend,
                "content": content,
                "max_tokens": max_tokens,
                "think": think,
                "timeout": timeout,
            }
        )
        return "ok", "stop", False

    monkeypatch.setattr(vlm, "ollama_chat", fake_ollama)
    backend = Backend(
        base_url="http://127.0.0.1:11434",
        api_key="ollama",
        model="qwen3-vl:4b",
        api_style="ollama",
        num_ctx=4096,
    )
    text = vlm.call_vlm_text(
        backend,
        "prompt",
        max_tokens=256,
        think=False,
        auto_boost=False,
        timeout=5.0,
    )
    assert text == "ok"
    assert captured["backend"] is backend
    assert captured["max_tokens"] == 256
    assert captured["think"] is False
    assert captured["timeout"] == 5.0
