"""统一错误定义。

所有面向调用方的错误一律以纯文本形式返回：
    错误[<code>]: <message>
"""

from __future__ import annotations


# 允许的错误码集合（与方案第 6 节一致）
ERROR_CODES = frozenset(
    {
        "config_invalid",
        "endpoint_unreachable",
        "model_not_vision_capable",
        "file_not_found",
        "unsupported_format",
        "file_too_large",
        "url_blocked",
        "download_failed",
        "timeout",
        "document_convert_failed",
        "soffice_unavailable",
        "video_scan_failed",
        "video_analysis_failed",
        "invalid_argument",
        "model_output_truncated",
    }
)


class VisionError(Exception):
    """业务异常，携带机器可读的错误码。"""

    def __init__(self, code: str, message: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"未知错误码: {code}")
        self.code = code
        self.message = message
        super().__init__(self.as_text())

    def as_text(self) -> str:
        return format_error(self.code, self.message)


def format_error(code: str, message: str) -> str:
    """格式化为对外返回的错误文本。"""
    return f"错误[{code}]: {message}"
