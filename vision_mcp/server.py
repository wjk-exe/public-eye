"""MCP server：三个工具（vision / vision_video / vision_document）+ Streamable HTTP。"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from .config import Config
from .document_utils import extract_text, render_document
from .errors import VisionError
from .image_utils import load_and_prepare_many
from .prompts import build_document_prompt, build_video_prompt, build_vision_prompt
from .video_index import build_index_report
from .video_smart import analyze_smart_video
from .video_utils import extract_frames
from .vlm import call_vlm

_FRAME_STRATEGIES = {"scene", "uniform", "all"}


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
        start_sec: float | None = None,
        end_sec: float | None = None,
        refresh: bool = False,
        dense_fps: float | None = None,
        crop: str | None = None,
        summarize: bool = False,
    ) -> str:
        """查看视频文件的内容。

        何时调用：出现视频文件路径且需要理解视频内容时。
        strategy 共 5 种：
        - scene（默认）：按画面变化抽帧，一次性送入模型（旧行为）；
        - uniform：按固定频率均匀抽帧，一次性送入模型（旧行为）；
        - all：尽量抽取全部帧，一次性送入模型（旧行为，可能非常慢）；
        - index：只扫描全视频变化并建立/复用索引与候选关键帧清单，不调用模型；
          耗时取决于视频时长、帧率与分辨率（本机约 5 分钟 1080p 为 1 分钟量级），
          可用 video.index.scan_timeout 调整总超时；适合长视频先探测覆盖，或给 smart
          预热缓存；
        - smart：自动建立/复用索引 → 算法候选/文本记忆 → 分组画面观察 → 返回证据。
          默认 summarize=false：不调用模型选帧、不做跨组总结或最终回答；每个分组返回
          时间段、画面观察、OCR/ASR 文本、帧时间和覆盖/候选统计。主模型应读取证据
          后自行回答，必要时用 start_sec/end_sec 指定下一段继续看。只有兼容模式
          summarize=true 才会让 VLM 额外生成最终回答。
        frames：scene/uniform/all 为抽帧数量；smart 为本轮最多分析帧数
          （不填时按视频时长 × video.smart.auto_fps 推导，再受 budget_frames 上限约束）；
          index 忽略。
        start_sec / end_sec：仅 smart 生效，限定分析的时间段（秒，要求
          0 <= start_sec < end_sec <= 视频时长）；索引仍覆盖全视频。主模型可基于上一轮
          证据选择时间段多次调用。
        refresh：仅 index/smart 生效，为 True 时强制重建索引与候选缓存。
        dense_fps：仅 smart 生效。微观重扫：按该 fps 从全帧索引重采样当前时间段
          （建议 5-12），用于快速动作/字幕闪现/界面瞬时变化；
          未填 frames 时预算按 dense_fps × 区间时长推导。
        crop：仅 smart 生效。分析帧局部裁剪，值为 "center"（中心 60% 区域）或
          "x0,y0,x1,y1"（0-1 比例或像素坐标），用于放大局部细节；OCR 也使用裁剪后帧。
        summarize：仅 smart 生效；默认 false 返回证据，true 兼容旧行为并额外生成
          VLM 跨组汇总（最终回答）。
        典型耗时：scene/uniform 1-5 分钟；index 取决于视频（长视频可能数分钟）；
        smart 1-10 分钟（取决于帧数与配置）。
        """
        try:
            mode = (strategy or cfg.video.strategy).strip().lower()
            if mode == "index":
                try:
                    return build_index_report(path, cfg, refresh=bool(refresh))
                except VisionError:
                    raise
                except Exception as exc:  # noqa: BLE001 - 新模式不裸奔
                    raise VisionError("video_scan_failed", f"建立视频索引失败: {exc!r}")
            if mode == "smart":
                try:
                    return analyze_smart_video(
                        path,
                        cfg,
                        question=question,
                        frames=frames,
                        start_sec=start_sec,
                        end_sec=end_sec,
                        refresh=bool(refresh),
                        dense_fps=dense_fps,
                        crop=crop,
                        summarize=bool(summarize),
                    )
                except VisionError:
                    raise
                except Exception as exc:  # noqa: BLE001 - 新模式不裸奔
                    raise VisionError(
                        "video_analysis_failed", f"smart 分析失败: {exc!r}"
                    )
            if mode not in _FRAME_STRATEGIES:
                raise VisionError(
                    "unsupported_format",
                    f"未知视频策略: {strategy}（可选 scene/uniform/all/index/smart）",
                )
            images = extract_frames(path, cfg, frames, mode)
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
