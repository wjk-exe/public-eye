import asyncio

from vision_mcp import server as server_module
from vision_mcp.config import Backend, Config
from vision_mcp.server import create_server


def _cfg():
    return Config(
        active="local",
        backends={"local": Backend(base_url="http://x", api_key="k", model="m")},
    )


def test_create_server_keeps_three_tools_and_video_schema():
    mcp = create_server(_cfg())
    tools = asyncio.run(mcp.list_tools())
    by_name = {tool.name: tool for tool in tools}
    assert set(by_name) == {"vision", "vision_video", "vision_document"}

    video = by_name["vision_video"]
    description = video.description or ""
    for strategy in ("scene", "uniform", "all", "index", "smart"):
        assert strategy in description
    properties = video.inputSchema.get("properties", {})
    assert {
        "path",
        "question",
        "frames",
        "strategy",
        "start_sec",
        "end_sec",
        "refresh",
        "dense_fps",
        "crop",
        "summarize",
    } <= set(properties)


def test_smart_summarize_flag_is_passed_through(monkeypatch):
    mcp = create_server(_cfg())
    captured = {}

    def fake_analyze(path, cfg, **kwargs):
        captured.update(kwargs)
        return "evidence ok"

    monkeypatch.setattr(server_module, "analyze_smart_video", fake_analyze)
    result = asyncio.run(
        mcp.call_tool(
            "vision_video",
            {"path": "x.mp4", "strategy": "smart", "summarize": True},
        )
    )
    assert captured["summarize"] is True
    assert "evidence ok" in str(result)


def test_smart_unexpected_error_maps_to_video_analysis_failed(monkeypatch):
    mcp = create_server(_cfg())

    def boom(*args, **kwargs):
        raise RuntimeError("internal bug")

    monkeypatch.setattr(server_module, "analyze_smart_video", boom)
    result = asyncio.run(
        mcp.call_tool(
            "vision_video",
            {"path": "x.mp4", "strategy": "smart"},
        )
    )
    text = str(result)
    assert "错误[video_analysis_failed]" in text
    assert "internal bug" in text
