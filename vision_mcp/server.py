"""MCP server：三个工具（vision / vision_video / vision_document）+ Streamable HTTP。"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .config import Config
from .document_utils import extract_text, render_document
from .errors import VisionError
from .image_utils import load_and_prepare_many
from .prompts import build_document_prompt, build_video_prompt, build_vision_prompt
from .video_utils import extract_frames
from .vlm import call_vlm


def create_server(cfg: Config) -> FastMCP:
    mcp = FastMCP(
        "public-eye",
        host=cfg.server.host,
        port=cfg.server.port,
        streamable_http_path=cfg.server.mcp_path,
    )

    @mcp.tool()
    def vision(paths: list[str], question: str = "") -> str:
        """查看一张或多张图片（本地路径或公网 URL）。

        何时调用：对话中出现图片文件路径或图片 URL，且需要理解其视觉内容时。
        何时不调：纯文本任务，或无需理解图像内容时。
        典型耗时：5-30 秒。
        可对同一张图多次调用、每次聚焦一个子问题；也可传多张图对比（paths 数组）。
        """
        try:
            images = load_and_prepare_many(paths, cfg)
            return call_vlm(cfg.backend, images, build_vision_prompt(question, len(images)))
        except VisionError as exc:
            return exc.as_text()

    @mcp.tool()
    def vision_video(
        path: str,
        question: str = "",
        frames: int | None = None,
        strategy: str = "scene",
    ) -> str:
        """查看视频文件的内容。

        何时调用：出现视频文件路径且需要理解视频内容时。
        strategy: scene（默认，按画面变化抽帧）/ uniform（按固定频率均匀抽帧）/ all（全部帧，可能非常慢）。
        frames: 抽帧数量，不填则用配置默认值。
        典型耗时：1-5 分钟，取决于帧数与策略。
        """
        try:
            images = extract_frames(path, cfg, frames, strategy)
            return call_vlm(cfg.backend, images, build_video_prompt(question, len(images)))
        except VisionError as exc:
            return exc.as_text()

    @mcp.tool()
    def vision_document(
        path: str,
        question: str = "",
        pages: str = "all",
        mode: str = "render",
    ) -> str:
        """查看文档（pdf / docx / pptx）的排版、图表与图片内容。

        mode: render（默认，渲染成图后理解排版/图表）/ text（只提取文字，速度快）。
        pages: 页范围，如 "1-5"，或 "all"。
        何时调用：需要理解文档的视觉排版、图表或其中图片时。
        注意：处理 docx/pptx 需要本机安装 LibreOffice；PDF 不需要。
        典型耗时：render 每页数秒，text 很快。
        """
        try:
            if mode == "text":
                text, total = extract_text(path, cfg, pages)
                return text or f"文档共 {total} 页，未提取到文字。"
            images, total = render_document(path, cfg, pages)
            return call_vlm(
                cfg.backend,
                images,
                build_document_prompt(question, len(images), total),
            )
        except VisionError as exc:
            return exc.as_text()

    return mcp
