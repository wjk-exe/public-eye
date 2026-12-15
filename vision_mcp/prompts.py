"""三个工具的 prompt 模板。"""

from __future__ import annotations

_VISION_RULES = """你是图像理解助手。你会看到图片，需要回答用户针对图片提出的问题。

规则：
1. 只描述图片中确实存在的内容。不要猜测，不要补全看不到的部分。
2. 不确定的地方直接说「无法确定」，不要编造。
3. 回答要具体：提到某个元素时，说明它的大致位置（左上 / 右上 / 中间 / 底部等）和样子。
4. 如果问题涉及数量，先逐个列出你看到的每一个对象，最后再报总数。
5. 如果问题涉及状态（是否选中 / 是否报错 / 是否启用），直接点明状态。
6. 如果图中存在文字，如实转述文字内容；无法辨认的写「文字模糊无法辨认」。
7. 用简洁的中文、分点作答，不要堆砌形容词。"""


def build_vision_prompt(question: str, image_count: int = 1) -> str:
    parts = [_VISION_RULES]
    if image_count > 1:
        parts.append(f"本次共提供 {image_count} 张图片，请按顺序区分它们。")
    if question.strip():
        parts.append(f"用户的问题：{question.strip()}")
    else:
        parts.append("用户没有提出具体问题，请描述：画面里有什么、主要布局、明显的文字或异常点。")
    return "\n\n".join(parts)


_VIDEO_RULES = """你是视频理解助手。你会看到从一段视频中按时间顺序抽取的关键帧。

规则：
1. 只描述画面中确实存在的内容，不要推测未出现的事件。
2. 按帧的顺序描述画面变化，每帧用一句话概括。
3. 如果画面基本没有变化，说明这一点即可，不要重复。
4. 最后给出一句整体概括：这段视频主要展示了什么。
5. 用简洁的中文作答。"""


def build_video_prompt(question: str, frame_count: int) -> str:
    parts = [_VIDEO_RULES, f"本次共提供 {frame_count} 帧，按时间顺序排列。"]
    if question.strip():
        parts.append(f"用户的问题：{question.strip()}")
    else:
        parts.append("用户没有提出具体问题，请按时间线描述画面变化并给出整体概括。")
    return "\n\n".join(parts)


_DOCUMENT_RULES = """你是文档理解助手。你会看到文档按页渲染出的图片（每页一张）。

规则：
1. 只描述页面中确实存在的内容，不要编造。
2. 指出每页的排版结构（标题、正文、表格、图表、图片等）与主要内容。
3. 如果页面包含图表，描述图表的类型、坐标轴/图例和大致结论。
4. 若某一页内容无法辨认，明确说明。
5. 用简洁的中文、按页作答。"""


def build_document_prompt(question: str, page_count: int, total_pages: int) -> str:
    parts = [
        _DOCUMENT_RULES,
        f"本次共处理 {page_count} 页（文档共 {total_pages} 页）。",
    ]
    if question.strip():
        parts.append(f"用户的问题：{question.strip()}")
    else:
        parts.append("用户没有提出具体问题，请按页描述排版与主要内容。")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# video smart 模式 prompt
# ---------------------------------------------------------------------------

SMART_OBSERVATION_PROMPT_VERSION = "video-smart/observation/1"
SMART_SEGMENT_PROMPT_VERSION = "video-smart/segment/2"
SMART_SUMMARY_PROMPT_VERSION = "video-smart/summary/1"

_OBSERVATION_RULES = """你是视频画面观察员。你会看到同一段视频里按时间顺序排列的一组帧，
每张图前都有文字标签「帧 i t=<mm:ss.s>」，请严格按时间顺序理解。

你只负责观察画面事实，不负责规划、回答用户、做跨段总结或推测未出现的内容。

规则：
1. 按时间顺序逐帧描述画面中可见的对象、动作、状态、位置、颜色和屏幕文字；每帧一句话并带上时间戳（如 t=00:03.2）。
2. 如果画面基本没有变化，说明这一点，不要重复。
3. 看不清或无法确认的地方直接写「无法确认」，不要编造。
4. 不输出建议、结论或对用户问题的回答。
5. 用简洁的中文作答。"""


def build_observation_prompt(
    group_index: int,
    group_total: int,
    start_text: str,
    end_text: str,
    frame_count: int,
) -> str:
    """smart 默认模式：只让 VLM 观察画面事实，不做规划、回答或总结。"""
    return "\n\n".join(
        [
            _OBSERVATION_RULES,
            f"本组是第 {group_index}/{group_total} 组，时间范围 {start_text} - {end_text}，"
            f"共 {frame_count} 帧（按时间顺序）。",
        ]
    )


_SEGMENT_RULES = """你是视频理解助手。你会看到同一段视频里按时间顺序排列的一组帧，
每张图前都有文字标签「帧 i t=<mm:ss.s>」，请严格按时间顺序理解。
如果还提供了音频转写、屏幕文字（OCR）或历史分析记忆，它们只作辅助参考；
与当前画面冲突时以当前画面为准，不要编造未出现的内容。

规则：
1. 只描述画面中确实存在的内容，不要推测未出现的事件。
2. 按时间顺序描述本组帧的画面变化；每帧用一句话概括，并带上时间戳（如 t=00:03.2）。
3. 如果画面基本没有变化，说明这一点即可，不要重复。
4. 如果提供了用户问题，最后用 1-2 句回答与本组相关的问题；没有相关问题就只给本组小结。
5. 若辅助信息（转写/OCR）帮助确认了画面内容，可以简要提及，但不要整段复述。
6. 用简洁的中文作答，不要编造看不到的内容。"""


def build_segment_prompt(
    question: str,
    *,
    group_index: int,
    group_total: int,
    start_text: str,
    end_text: str,
    frame_count: int,
    transcript_text: str = "",
    ocr_text: str = "",
    memory_text: str = "",
) -> str:
    parts = [
        _SEGMENT_RULES,
        f"本组是第 {group_index}/{group_total} 组，时间范围 {start_text} - {end_text}，共 {frame_count} 帧（按时间顺序）。",
    ]
    if transcript_text.strip():
        parts.append("本段的音频转写（可能含识别错误，仅作辅助）：\n" + transcript_text.strip())
    if ocr_text.strip():
        parts.append("本段画面识别到的屏幕文字（OCR，可能有噪声）：\n" + ocr_text.strip())
    if memory_text.strip():
        parts.append(
            "历史分析记忆（来自其他问题的分析卡片，仅供参考；与当前画面冲突时以当前画面为准）：\n"
            + memory_text.strip()
        )
    if question.strip():
        parts.append(f"用户的问题：{question.strip()}")
    else:
        parts.append("用户没有提出具体问题：请描述本组画面变化，并给出一句本组小结。")
    return "\n\n".join(parts)


_SUMMARY_RULES = """你是视频理解助手。下面是同一段视频按时间分组分析得到的摘要，
每组摘要带有明确的时间范围。请把它们汇总成一个连贯的最终回答。

规则：
1. 只使用摘要中出现的信息，不要添加摘要里没有的内容。
2. 保留时间引用（如 t=00:03.2 或 00:00.0 - 00:05.0），让用户能对应到视频位置。
3. 如果用户有问题，先直接回答，再按时间线补充关键过程。
4. 如果用户没有提问，输出一段总体概览：整体展示了什么、主要变化与关键时刻。
5. 如果某段标记为分析失败/缺失，要如实说明，不要假装完整。
6. 用简洁的中文作答。"""


def build_summary_prompt(question: str, segments: list[dict]) -> str:
    """segments: [{"index": 1, "range": "00:00.0 - 00:05.0", "text": "..."}]"""
    parts = [_SUMMARY_RULES]
    lines = []
    for seg in segments:
        label = f"组 {seg.get('index')}（{seg.get('range')}）"
        if seg.get("failed"):
            lines.append(f"{label}：分析失败（{seg.get('error', '未知错误')}），本段缺失。")
        else:
            lines.append(f"{label}：\n{seg.get('text', '')}")
    parts.append("各组摘要：\n" + "\n\n".join(lines))
    if question.strip():
        parts.append(f"用户的问题：{question.strip()}")
    else:
        parts.append("用户没有提出具体问题：请输出总体概览。")
    return "\n\n".join(parts)
