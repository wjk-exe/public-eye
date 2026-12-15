import vision_mcp.selfcheck as selfcheck
import vision_mcp.vlm as vlm
from vision_mcp.config import Backend, Config


class _Response:
    status_code = 200

    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def test_selfcheck_ollama_uses_api_tags(monkeypatch, tmp_path):
    cfg = Config(
        active="local",
        backends={
            "local": Backend(
                base_url="http://x/v1",
                api_key="k",
                model="m",
                api_style="ollama",
            )
        },
    )
    cfg.paths.temp_dir = str(tmp_path)
    urls = []

    def fake_get(url, **kwargs):
        urls.append(url)
        return _Response({"models": [{"name": "m"}]})

    monkeypatch.setattr(selfcheck.httpx, "get", fake_get)
    monkeypatch.setattr(vlm, "call_vlm", lambda *a, **k: "red")
    results = {name: (ok, detail) for name, ok, detail in selfcheck.run_checks(cfg)}
    assert urls == ["http://x/api/tags"]
    assert results["端点可达"][0] is True
    assert results["模型存在"][0] is True
    assert results["视觉能力"][0] is True
