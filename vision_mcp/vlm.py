"""视觉模型调用。

默认走 OpenAI 兼容接口（openai SDK）；``Backend.api_style == "ollama"`` 时走
Ollama 原生 ``/api/chat``，可显式传 ``think`` 与 ``options.num_ctx``。注意：
``think`` 只是请求参数，是否真正停止思考取决于模型和 Ollama 版本，不能据此
保证选帧等短输出任务可用。

兼容性处理：
- ``think`` 开关：部分 Ollama 版本（0.40.x）的 OpenAI 兼容端点接受但没有效果
  （响应里仍有 reasoning 字段），或直接返回 400。这里会记录并安全跳过，不让请求失败；
- ``max_tokens``：思考型模型（如 qwen3-vl）会先消耗输出 token，较小的上限可能导致
  content 为空（finish_reason=length）。命中这种情况时自动把上限翻倍重试一次，
  并在 ``output_boost_events()`` 里记录，由调用方在结果中显式说明。
- 选帧等调用可用 ``auto_boost=False`` 关闭自动提升，并由调用方传入总超时与配置键提示。
"""

from __future__ import annotations

import base64
from typing import Sequence

import openai

from .config import Backend
from .errors import VisionError
from .ollama_backend import ollama_chat

# 记录各后端是否已确认不支持/忽略 think 参数
_THINK_SUPPORTED: dict[str, bool] = {}
# 记录每次输出上限自动提升的事件，供 smart 模式在返回中说明
_OUTPUT_BOOST_EVENTS: list[dict] = []

_MAX_BOOST_TOKENS = 32768


def encode_image_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _think_key(backend: Backend) -> str:
    return f"{getattr(backend, 'api_style', 'openai')}|{backend.base_url}|{backend.model}"


def think_unsupported(backend: Backend) -> bool:
    """该后端是否已确认不支持/忽略 ``think`` 参数。"""
    return _THINK_SUPPORTED.get(_think_key(backend)) is False


def output_boost_events() -> list[dict]:
    """输出上限自动提升事件的历史快照（调用方按调用前后长度差取本轮事件）。"""
    return list(_OUTPUT_BOOST_EVENTS)


def _extract_response(resp) -> tuple[str, str | None, bool]:
    """返回 (文本, finish_reason, 是否含 reasoning 内容)。"""
    try:
        choice = resp.choices[0]
    except (IndexError, AttributeError, TypeError):
        raise VisionError("model_not_vision_capable", "模型返回结构异常（缺少 choices/message）")
    message = getattr(choice, "message", None)
    raw_content = getattr(message, "content", None)
    text = raw_content.strip() if isinstance(raw_content, str) else ""
    finish = getattr(choice, "finish_reason", None)
    extra = getattr(message, "model_extra", None)
    has_reasoning = False
    if isinstance(extra, dict):
        reasoning = extra.get("reasoning")
        if reasoning:
            has_reasoning = bool(str(reasoning).strip())
    return text, finish, has_reasoning


def _request(
    backend: Backend,
    content: list[dict],
    *,
    max_tokens: int | None = None,
    think: bool | None = None,
    auto_boost: bool = True,
    timeout: float | None = None,
    config_hint: str | None = None,
) -> str:
    request_timeout = (
        float(timeout) if timeout and timeout > 0 else float(backend.timeout)
    )
    is_ollama = getattr(backend, "api_style", "openai") == "ollama"
    client = None
    if not is_ollama:
        client = openai.OpenAI(
            base_url=backend.base_url,
            api_key=backend.api_key,
            timeout=request_timeout,
        )
    key = _think_key(backend)
    use_think = think is not None and _THINK_SUPPORTED.get(key, True)

    def send(limit: int | None):
        if is_ollama:
            return ollama_chat(
                backend,
                content,
                max_tokens=limit,
                think=(think if use_think else None),
                timeout=request_timeout,
            )
        kwargs: dict = {
            "model": backend.model,
            "temperature": backend.temperature,
            "messages": [{"role": "user", "content": content}],
        }
        if limit:
            kwargs["max_tokens"] = int(limit)
        if use_think:
            return client.chat.completions.create(**kwargs, extra_body={"think": think})
        return client.chat.completions.create(**kwargs)

    def send_handling_think(limit: int | None):
        nonlocal use_think
        if is_ollama:
            return send(limit)
        try:
            return send(limit)
        except openai.APIStatusError as exc:
            if use_think and exc.status_code in (400, 422):
                # 端点不接受 think 参数：记录并安全跳过
                _THINK_SUPPORTED[key] = False
                use_think = False
                return send(limit)
            raise

    limit = int(max_tokens) if max_tokens else None
    initial_limit = limit
    boost_steps = 0
    text = ""
    finish = None
    try:
        while True:
            resp = send_handling_think(limit)
            if is_ollama:
                text, finish, has_reasoning = resp
            else:
                text, finish, has_reasoning = _extract_response(resp)
            if think is not None and use_think and has_reasoning:
                # 端点接受了参数但仍在思考：视为不支持/被忽略，后续不再发送
                _THINK_SUPPORTED[key] = False
                use_think = False
            if (
                auto_boost
                and finish == "length"
                and limit is not None
                and limit < _MAX_BOOST_TOKENS
            ):
                boosted = min(_MAX_BOOST_TOKENS, max(2048, limit * 2))
                if boosted > limit:
                    limit = boosted
                    boost_steps += 1
                    continue
            break
    except openai.APITimeoutError as exc:
        raise VisionError("timeout", f"模型调用超时（{request_timeout}s）: {exc}")
    except openai.APIConnectionError as exc:
        raise VisionError("endpoint_unreachable", f"无法连接模型端点 {backend.base_url}: {exc}")
    except openai.APIStatusError as exc:
        raise VisionError(
            "endpoint_unreachable",
            f"模型端点返回错误（HTTP {exc.status_code}）: {exc}",
        )

    if boost_steps and initial_limit is not None:
        _OUTPUT_BOOST_EVENTS.append(
            {
                "from": initial_limit,
                "to": int(limit or initial_limit),
                "finish": finish,
                "empty": not bool(text),
                "steps": boost_steps,
            }
        )
    elif (
        auto_boost
        and finish == "length"
        and text == ""
        and initial_limit is not None
    ):
        _OUTPUT_BOOST_EVENTS.append(
            {
                "from": initial_limit,
                "to": initial_limit,
                "finish": finish,
                "empty": True,
                "steps": 0,
            }
        )

    if not text:
        if finish == "length":
            if initial_limit is None:
                raise VisionError(
                    "model_output_truncated",
                    "模型输出被截断（finish_reason=length）且 content 为空：已不限制输出上限，"
                    "说明思考耗尽了模型上下文窗口；请增大模型上下文（num_ctx）或换模型",
                )
            hint = (
                f"请增大 config.yaml 的 {config_hint}（可设为 null 表示不限制）后重试"
                if config_hint
                else "请增大本次调用的输出上限后重试"
            )
            raise VisionError(
                "model_output_truncated",
                "模型输出被截断（finish_reason=length）：思考型模型会先消耗输出 token。"
                + hint,
            )
        raise VisionError("model_not_vision_capable", "模型返回空内容，可能不支持图像输入")
    return text


def call_vlm(backend: Backend, images: Sequence[bytes], prompt: str) -> str:
    """把一张或多张图片与 prompt 发送给模型，返回纯文本。"""
    if not images:
        raise VisionError("file_not_found", "没有可用的图片数据")

    content: list[dict] = [{"type": "text", "text": prompt}]
    for img in images:
        content.append(
            {"type": "image_url", "image_url": {"url": encode_image_data_url(img)}}
        )
    return _request(backend, content)


def call_vlm_labeled(
    backend: Backend,
    items: Sequence[tuple[str, bytes]],
    prompt: str,
    *,
    max_tokens: int | None = None,
    think: bool | None = None,
    auto_boost: bool = True,
    timeout: float | None = None,
    config_hint: str | None = "video.smart.max_output_tokens",
) -> str:
    """带标签的图文交错调用：每张图前插入一段文字标签。

    ``items`` 为 ``(label, image_bytes)`` 序列；标签用于把时间戳/编号与图片对应起来。
    ``auto_boost=False`` 时输出被截断不自动放大上限（用于选帧这类短输出任务）。
    ``timeout`` 覆盖单次调用的超时；``config_hint`` 用于输出截断时提示正确的配置键。
    """
    if not items:
        raise VisionError("file_not_found", "没有可用的图片数据")

    content: list[dict] = [{"type": "text", "text": prompt}]
    for label, img in items:
        if label:
            content.append({"type": "text", "text": label})
        content.append(
            {"type": "image_url", "image_url": {"url": encode_image_data_url(img)}}
        )
    return _request(
        backend,
        content,
        max_tokens=max_tokens,
        think=think,
        auto_boost=auto_boost,
        timeout=timeout,
        config_hint=config_hint,
    )


def call_vlm_text(
    backend: Backend,
    prompt: str,
    *,
    max_tokens: int | None = None,
    think: bool | None = None,
    auto_boost: bool = True,
    timeout: float | None = None,
    config_hint: str | None = "video.smart.max_output_tokens",
) -> str:
    """纯文本调用（用于汇总等不需要图片的场景）。"""
    content: list[dict] = [{"type": "text", "text": prompt}]
    return _request(
        backend,
        content,
        max_tokens=max_tokens,
        think=think,
        auto_boost=auto_boost,
        timeout=timeout,
        config_hint=config_hint,
    )
