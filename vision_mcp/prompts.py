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
