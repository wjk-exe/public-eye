"""Ollama 原生 ``/api/chat`` 调用。

仅在 ``Backend.api_style == "ollama"`` 时使用。与 OpenAI 兼容层相比，它能显式传
``think`` 与 ``options.num_ctx``；但 ``think`` 是否真正关闭思考取决于模型与
Ollama 版本（当前验证环境 Ollama 0.40.17 + qwen3-vl:4b 即使传 ``think=False``
仍会产生 thinking），不能据此保证选帧可用。

本模块只依赖标准库，不引入新的运行依赖。
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request

from .config import Backend
from .errors import VisionError


def _api_chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    if base.endswith("/api/chat"):
        return base
    if base.endswith("/api"):
        return base + "/chat"
    return base + "/api/chat"


def _split_content(content: list[dict]) -> tuple[str, list[str]]:
    """把 OpenAI 风格 content blocks 转成 Ollama 的 text + images。"""
    texts: list[str] = []
    images: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = str(block.get("text") or "")
            if text:
                texts.append(text)
        elif block.get("type") == "image_url":
            image_url = block.get("image_url") or {}
            url = image_url.get("url") if isinstance(image_url, dict) else None
            if not isinstance(url, str):
                continue
            if url.startswith("data:"):
                _, _, data = url.partition(",")
                if data:
                    images.append(data)
    return "\n".join(texts), images


def ollama_chat(
    backend: Backend,
    content: list[dict],
    *,
    max_tokens: int | None = None,
    think: bool | None = None,
    timeout: float | None = None,
) -> tuple[str, str | None, bool]:
    """调用 Ollama 原生 ``/api/chat``，返回 (文本, finish_reason, 是否含 thinking)。"""
    text, images = _split_content(content)
    message: dict = {"role": "user", "content": text}
    if images:
        message["images"] = images

    payload: dict = {
        "model": backend.model,
        "messages": [message],
        "stream": False,
    }
    if think is not None:
        payload["think"] = bool(think)
    options: dict = {"temperature": backend.temperature}
    if max_tokens:
        options["num_predict"] = int(max_tokens)
    if backend.num_ctx:
        options["num_ctx"] = int(backend.num_ctx)
    payload["options"] = options

    headers = {"Content-Type": "application/json"}
    if backend.api_key:
        headers["Authorization"] = f"Bearer {backend.api_key}"
    request = urllib.request.Request(
        _api_chat_url(backend.base_url),
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    request_timeout = float(timeout) if timeout and timeout > 0 else float(backend.timeout)
    try:
        with urllib.request.urlopen(request, timeout=request_timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:500]
        except OSError:
            pass
        raise VisionError(
            "endpoint_unreachable",
            f"模型端点返回错误（HTTP {exc.code}）: {detail or exc.reason}",
        )
    except (TimeoutError, socket.timeout) as exc:
        raise VisionError("timeout", f"模型调用超时（{request_timeout}s）: {exc}")
    except urllib.error.URLError as exc:
        reason = getattr(exc, "reason", exc)
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise VisionError("timeout", f"模型调用超时（{request_timeout}s）: {reason}")
        raise VisionError(
            "endpoint_unreachable",
            f"无法连接模型端点 {backend.base_url}: {exc}",
        )
    except OSError as exc:
        raise VisionError(
            "endpoint_unreachable",
            f"无法连接模型端点 {backend.base_url}: {exc}",
        )

    try:
        data = json.loads(raw.decode("utf-8", "replace"))
    except (json.JSONDecodeError, ValueError) as exc:
        raise VisionError("endpoint_unreachable", f"模型端点返回非 JSON 内容: {exc}")
    if not isinstance(data, dict):
        raise VisionError("endpoint_unreachable", "模型端点返回结构异常")

    response_message = data.get("message")
    if not isinstance(response_message, dict):
        response_message = {}
    result_text = str(response_message.get("content") or "").strip()
    has_reasoning = bool(str(response_message.get("thinking") or "").strip())
    done_reason = data.get("done_reason")
    if done_reason == "length":
        finish: str | None = "length"
    elif done_reason:
        finish = "stop"
    elif data.get("done"):
        finish = "stop"
    else:
        finish = None
    return result_text, finish, has_reasoning
