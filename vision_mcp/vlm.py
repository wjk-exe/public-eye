"""OpenAI 兼容视觉模型调用。

只依赖 openai SDK，可对接任何 OpenAI 兼容的多模态服务。
"""

from __future__ import annotations

import base64
from typing import Sequence

import openai

from .config import Backend
from .errors import VisionError


def encode_image_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def call_vlm(backend: Backend, images: Sequence[bytes], prompt: str) -> str:
    """把一张或多张图片与 prompt 发送给模型，返回纯文本。"""
    if not images:
        raise VisionError("file_not_found", "没有可用的图片数据")

    content: list[dict] = [{"type": "text", "text": prompt}]
    for img in images:
        content.append(
            {"type": "image_url", "image_url": {"url": encode_image_data_url(img)}}
        )

    client = openai.OpenAI(
        base_url=backend.base_url,
        api_key=backend.api_key,
        timeout=backend.timeout,
    )
    try:
        resp = client.chat.completions.create(
            model=backend.model,
            temperature=backend.temperature,
            messages=[{"role": "user", "content": content}],
        )
    except openai.APITimeoutError as exc:
        raise VisionError("timeout", f"模型调用超时（{backend.timeout}s）: {exc}")
    except openai.APIConnectionError as exc:
        raise VisionError("endpoint_unreachable", f"无法连接模型端点 {backend.base_url}: {exc}")
    except openai.APIStatusError as exc:
        raise VisionError(
            "endpoint_unreachable",
            f"模型端点返回错误（HTTP {exc.status_code}）: {exc}",
        )

    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise VisionError("model_not_vision_capable", "模型返回空内容，可能不支持图像输入")
    return text
