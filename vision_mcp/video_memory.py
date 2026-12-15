"""视频文本记忆：把分析结果与 ASR 段作为可检索卡片。

- 卡片来源：``results.jsonl`` 中成功分组分析（type=group）形成的视觉卡片，
  以及 ``asr.json`` 中独立于 VLM 的转写段。
- 检索：本地中文 bigram/trigram + 英文词 + 数字的 TF-IDF 余弦相似度，
  零模型调用；用于在后续问题中定位候选时间段。
- 帧指纹/去重：dHash + 平均颜色，只用于本轮送模型的帧去重，
  不删除索引与候选清单。
"""

from __future__ import annotations

import io
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

from PIL import Image

from .errors import VisionError

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_\-]{1,}")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

_STOP_EN = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "but", "not", "you", "have", "has", "had", "they", "their", "will",
        "would", "could", "should", "about", "into", "than", "then", "when",
        "what", "which", "while", "there", "here", "also", "just", "more", "most",
        "some", "such", "only", "very", "can", "may", "all", "any", "each",
        "other", "video", "frame", "frames", "image",
    }
)
_STOP_CJK = frozenset(
    {
        "这个", "那个", "视频", "画面", "什么", "怎么", "可以", "然后", "我们",
        "他们", "出现", "显示", "看到", "进行", "以及", "一个", "没有", "已经",
        "如果", "就是", "这里", "那里", "之后", "之前", "同时", "其中", "这种",
        "的话", "可能", "用户", "问题", "一下", "比较", "非常", "明显", "展示",
        "内容", "部分", "随后", "开始", "结束", "继续", "仍然", "还是", "所有",
        "一些", "这些", "那些", "每个", "通过", "关于", "对于", "由于", "因为",
        "所以", "但是", "不过", "而且", "并且", "或者", "不是", "不能", "需要",
        "应该", "正在", "时间", "范围", "主要", "整体", "描述", "回答", "背景",
        "变化", "保持", "继续", "仍然", "开始", "结束",
    }
)


def tokenize(text: str) -> list[str]:
    """把中英文混合文本切成可比较的 token（中文 bigram/trigram + 英文词 + 数字）。"""
    if not text:
        return []
    tokens: list[str] = []
    lowered = text.lower()
    for match in _WORD_RE.finditer(lowered):
        word = match.group(0)
        if len(word) >= 2 and word not in _STOP_EN:
            tokens.append(word)
    for match in _NUM_RE.finditer(lowered):
        tokens.append(match.group(0))
    for run in _CJK_RE.findall(text):
        if len(run) < 2:
            continue
        for i in range(len(run) - 1):
            bigram = run[i : i + 2]
            if bigram not in _STOP_CJK:
                tokens.append(bigram)
        if len(run) >= 3:
            for i in range(len(run) - 2):
                trigram = run[i : i + 3]
                if trigram not in _STOP_CJK:
                    tokens.append(trigram)
    return tokens


def extract_keywords(text: str, max_keywords: int = 8) -> list[str]:
    """从文本中提取高频关键词（用于卡片与检索）。"""
    if not text:
        return []
    counts = Counter(tokenize(text))
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [token for token, _ in ordered[:max_keywords]]


def merge_ranges(
    ranges: Sequence[tuple[float, float]], gap: float = 0.5
) -> list[tuple[float, float]]:
    """合并重叠或邻近的时间段。"""
    ordered = sorted(
        (float(a), float(b)) for a, b in ranges if float(b) > float(a)
    )
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def load_memory_cards(
    results_path: Path,
    *,
    exclude_question: str = "",
    asr_path: Path | None = None,
) -> list[dict]:
    """加载可检索卡片。

    视觉卡片来自 results.jsonl 的成功 group 记录；``exclude_question`` 用于排除
    「当前问题自己生成的卡片」，保证同一问题重复调用时的检索结果稳定、可命中缓存。
    ASR 段与问题无关，始终参与检索。
    """
    cards: list[dict] = []
    excluded = exclude_question.strip()
    raw = ""
    try:
        raw = results_path.read_text(encoding="utf-8")
    except OSError:
        raw = ""
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(record, dict):
            continue
        if record.get("type") != "group" or record.get("status") != "ok":
            continue
        question = str(record.get("question") or "").strip()
        if excluded and question == excluded:
            continue
        bounds = record.get("range")
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2):
            if "start" in record and "end" in record:
                bounds = [record.get("start"), record.get("end")]
            else:
                continue
        try:
            start, end = float(bounds[0]), float(bounds[1])
        except (TypeError, ValueError):
            continue
        text = str(record.get("text") or "").strip()
        if not text:
            continue
        ocr_text = str(record.get("ocr") or "")
        asr_text = str(record.get("asr") or "")
        keywords = record.get("keywords")
        if not isinstance(keywords, list) or not keywords:
            keywords = extract_keywords(" ".join([text, ocr_text, asr_text]))
        cards.append(
            {
                "kind": "visual",
                "start": start,
                "end": end,
                "text": text,
                "summary": text,
                "keywords": [str(k) for k in keywords],
                "ocr": ocr_text,
                "asr": asr_text,
                "question": question,
                "motion": record.get("motion"),
                "frames": record.get("frames") or [],
            }
        )

    if asr_path is not None and asr_path.is_file():
        try:
            payload = json.loads(asr_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            for segment in payload.get("segments") or []:
                if not isinstance(segment, dict):
                    continue
                try:
                    start = float(segment["start"])
                    end = float(segment["end"])
                except (KeyError, TypeError, ValueError):
                    continue
                text = str(segment.get("text") or "").strip()
                if not text or end <= start:
                    continue
                cards.append(
                    {
                        "kind": "asr",
                        "start": start,
                        "end": end,
                        "text": text,
                        "keywords": extract_keywords(text),
                        "ocr": "",
                        "asr": text,
                        "question": "",
                        "motion": None,
                        "frames": [],
                    }
                )
    return cards


def _card_text(card: dict) -> str:
    parts = [
        str(card.get("text") or ""),
        str(card.get("ocr") or ""),
        str(card.get("asr") or ""),
    ]
    return " ".join(p for p in parts if p)


def search_memory(
    cards: Sequence[dict],
    query: str,
    *,
    top_k: int = 3,
    min_score: float = 0.08,
) -> list[dict]:
    """本地 TF-IDF 检索：返回按相似度排序的卡片（带 score）。"""
    if not cards or not query.strip():
        return []
    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    docs = [tokenize(_card_text(card)) for card in cards]
    total = len(cards)
    df: Counter = Counter()
    for tokens in docs:
        for token in set(tokens):
            df[token] += 1

    def idf(token: str) -> float:
        return math.log((total + 1) / (df.get(token, 0) + 1)) + 1.0

    q_counts = Counter(query_tokens)
    q_vec = {token: count * idf(token) for token, count in q_counts.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

    scored: list[tuple[float, dict]] = []
    for card, tokens in zip(cards, docs):
        if not tokens:
            continue
        counts = Counter(tokens)
        doc_vec = {
            token: count * idf(token)
            for token, count in counts.items()
            if token in q_vec
        }
        if not doc_vec:
            continue
        dot = sum(q_vec[token] * value for token, value in doc_vec.items())
        doc_norm = math.sqrt(
            sum(
                (count * idf(token)) ** 2
                for token, count in counts.items()
                if token in q_vec
            )
        ) or 1.0
        score = dot / (q_norm * doc_norm)
        if score >= min_score:
            scored.append((score, card))
    scored.sort(key=lambda item: (-item[0], float(item[1].get("start", 0.0))))
    results: list[dict] = []
    for score, card in scored[: max(1, int(top_k))]:
        item = dict(card)
        item["score"] = round(float(score), 4)
        results.append(item)
    return results


# ---------------------------------------------------------------------------
# 帧指纹与去重
# ---------------------------------------------------------------------------


def frame_signature(image_bytes: bytes) -> tuple[int, tuple[int, int, int]]:
    """返回 (dHash 64bit, 平均 RGB)。"""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise VisionError("unsupported_format", f"无法计算帧指纹: {exc}")
    gray = img.resize((9, 8), Image.Resampling.LANCZOS).convert("L")
    pixels = list(gray.tobytes())
    bits = 0
    for row in range(8):
        base = row * 9
        for col in range(8):
            left = pixels[base + col]
            right = pixels[base + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    rgb = img.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    if isinstance(rgb, int):
        rgb = (rgb, rgb, rgb)
    return bits, (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def signatures_similar(
    first: tuple[int, tuple[int, int, int]],
    second: tuple[int, tuple[int, int, int]],
    *,
    hamming: int = 4,
    color_delta: int = 24,
) -> bool:
    """dHash 距离与平均颜色差同时够小才算近重复。"""
    hash_distance = (int(first[0]) ^ int(second[0])).bit_count()
    color_distance = sum(
        abs(int(a) - int(b)) for a, b in zip(first[1], second[1])
    )
    return hash_distance <= int(hamming) and color_distance <= int(color_delta)


def dedup_signatures(
    signatures: Sequence[tuple[int, tuple[int, int, int]]],
    *,
    hamming: int = 4,
    color_delta: int = 24,
    force_keep: Sequence[int] = (),
) -> list[int]:
    """返回保留帧的下标列表；与任一已保留帧近重复则跳过。

    ``force_keep`` 中的下标始终保留（用于文本记忆命中的聚焦帧，避免被去重删掉）。
    """
    forced = {int(i) for i in force_keep}
    kept: list[int] = []
    for idx, sig in enumerate(signatures):
        if idx in forced:
            kept.append(idx)
            continue
        duplicated = any(
            signatures_similar(
                sig, signatures[other], hamming=hamming, color_delta=color_delta
            )
            for other in kept
        )
        if not duplicated:
            kept.append(idx)
    return kept
