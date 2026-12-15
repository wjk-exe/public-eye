import io
import json

from PIL import Image

from vision_mcp.video_memory import (
    dedup_signatures,
    extract_keywords,
    frame_signature,
    load_memory_cards,
    merge_ranges,
    search_memory,
    signatures_similar,
    tokenize,
)


def _jpeg(color, size=(64, 48)):
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_tokenize_mixed_language():
    tokens = tokenize("出现红色方块 HELLO world 123")
    assert "红色" in tokens
    assert "方块" in tokens
    assert "hello" in tokens
    assert "world" in tokens
    assert "123" in tokens
    assert "出现" not in tokens  # 停用词被过滤
    assert all(len(t) >= 2 for t in tokens)


def test_extract_keywords():
    keywords = extract_keywords("红色方块出现，红色方块移动，红色方块停止")
    assert keywords
    assert keywords[0] in ("红色", "色方", "方块", "红色方", "色方块")
    assert any("红色" in k for k in keywords)
    assert extract_keywords("") == []


def test_merge_ranges():
    assert merge_ranges([(0, 2), (1.5, 3), (5, 6), (6.2, 7)]) == [(0, 3), (5, 7)]
    assert merge_ranges([(3, 2)]) == []
    assert merge_ranges([(0, 1), (10, 11)], gap=0.1) == [(0, 1), (10, 11)]


def test_search_memory_ranking():
    cards = [
        {
            "kind": "visual",
            "start": 0,
            "end": 5,
            "text": "开始是蓝色背景，没有其他内容",
            "ocr": "",
            "asr": "",
        },
        {
            "kind": "visual",
            "start": 5,
            "end": 10,
            "text": "出现红色方块并持续移动",
            "ocr": "",
            "asr": "",
        },
        {
            "kind": "asr",
            "start": 10,
            "end": 12,
            "text": "这里开始讲解红色方块",
            "ocr": "",
            "asr": "这里开始讲解红色方块",
        },
    ]
    hits = search_memory(cards, "红色方块在哪里", top_k=2, min_score=0.05)
    assert hits
    assert hits[0]["start"] in (5, 10)
    assert all("score" in hit for hit in hits)
    assert search_memory(cards, " ") == []
    assert search_memory([], "红色") == []
    assert search_memory(cards, "外星人跳舞", min_score=0.5) == []


def test_search_memory_asr_and_ocr_fields():
    cards = [
        {
            "kind": "asr",
            "start": 20,
            "end": 22,
            "text": "现在讲解红色方块",
            "ocr": "",
            "asr": "现在讲解红色方块",
        },
        {
            "kind": "visual",
            "start": 30,
            "end": 32,
            "text": "画面",
            "ocr": "LOGIN FAILED 红色方块",
            "asr": "",
        },
    ]
    assert search_memory(cards, "红色方块", min_score=0.05)
    hits = search_memory(cards, "login failed", min_score=0.05)
    assert hits and hits[0]["start"] == 30


def test_load_memory_cards_excludes_current_question(tmp_path):
    results = tmp_path / "results.jsonl"
    records = [
        {
            "type": "group",
            "status": "ok",
            "range": [0, 5],
            "text": "蓝色背景",
            "question": "第一问",
            "ocr": "HELLO",
        },
        {
            "type": "group",
            "status": "ok",
            "range": [5, 10],
            "text": "红色方块",
            "question": "当前问题",
            "keywords": ["红色", "方块"],
        },
        {
            "type": "group",
            "status": "error",
            "range": [10, 15],
            "text": "失败",
            "question": "第三问",
        },
        {"type": "summary", "status": "ok", "question": "x", "text": "汇总"},
    ]
    results.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8"
    )
    asr = tmp_path / "asr.json"
    asr.write_text(
        json.dumps(
            {"segments": [{"start": 20, "end": 22, "text": "讲解红色方块"}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    cards = load_memory_cards(results, exclude_question="当前问题", asr_path=asr)
    starts = [c["start"] for c in cards]
    assert 0 in starts
    assert 5 not in starts  # 当前问题自己的卡片被排除
    assert 10 not in starts  # 失败记录不进入卡片
    assert 20 in starts  # ASR 段始终参与
    assert any(c["kind"] == "asr" for c in cards)
    visual = [c for c in cards if c["start"] == 0][0]
    assert visual["ocr"] == "HELLO"
    assert visual["keywords"]

    cards_all = load_memory_cards(results, asr_path=None)
    assert 5 in [c["start"] for c in cards_all]


def test_frame_signature_and_dedup():
    red = frame_signature(_jpeg((255, 0, 0)))
    red2 = frame_signature(_jpeg((255, 0, 0)))
    blue = frame_signature(_jpeg((0, 0, 255)))
    assert signatures_similar(red, red2, hamming=0, color_delta=2)
    assert not signatures_similar(red, blue, hamming=0, color_delta=2)
    assert dedup_signatures([red, red2, blue], hamming=0, color_delta=2) == [0, 2]
    # force_keep 的下标强制保留
    assert dedup_signatures(
        [red, red2, blue], hamming=0, color_delta=2, force_keep=[1]
    ) == [0, 1, 2]
