"""自检：配置、端点、模型、视觉能力、temp 可写、ffmpeg、soffice。

用法: python -m vision_mcp.selfcheck [--config <path>]
"""

from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

import httpx
import imageio_ffmpeg

from .config import load_config
from .document_utils import find_soffice
from .errors import VisionError

# 1x1 像素 PNG（用于测试模型是否支持图像输入）
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def run_checks(cfg) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    checks.append(("配置加载", True, "ok"))

    # 端点可达 + 模型列表
    try:
        base = cfg.backend.base_url.rstrip("/")
        if getattr(cfg.backend, "api_style", "openai") == "ollama":
            if base.endswith("/v1"):
                base = base[:-3]
            url = base + "/api/tags"
        else:
            url = base + "/models"
        resp = httpx.get(
            url,
            headers={"Authorization": f"Bearer {cfg.backend.api_key}"},
            timeout=10,
        )
        if resp.status_code == 200:
            data = resp.json()
            if getattr(cfg.backend, "api_style", "openai") == "ollama":
                models = [m.get("name") for m in data.get("models", [])]
            else:
                models = [m.get("id") for m in data.get("data", [])]
            checks.append(("端点可达", True, f"共 {len(models)} 个模型"))
            exists = cfg.backend.model in models
            checks.append(
                ("模型存在", exists, "ok" if exists else f"{cfg.backend.model} 不在模型列表中")
            )
        else:
            checks.append(("端点可达", False, f"HTTP {resp.status_code}"))
    except Exception as exc:  # noqa: BLE001
        checks.append(("端点可达", False, str(exc)))

    # 视觉能力
    try:
        from .vlm import call_vlm

        text = call_vlm(cfg.backend, [_TINY_PNG], "这张图是什么颜色？只回答一个词。")
        checks.append(("视觉能力", True, f"模型回复: {text[:50]}"))
    except VisionError as exc:
        checks.append(("视觉能力", False, exc.as_text()))

    # temp 目录可写
    try:
        p = Path(cfg.paths.temp_dir)
        p.mkdir(parents=True, exist_ok=True)
        probe = p / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        checks.append(("temp 可写", True, str(p)))
    except Exception as exc:  # noqa: BLE001
        checks.append(("temp 可写", False, str(exc)))

    # ffmpeg
    try:
        exe = cfg.paths.ffmpeg_exe or imageio_ffmpeg.get_ffmpeg_exe()
        checks.append(("ffmpeg", True, exe))
    except Exception as exc:  # noqa: BLE001
        checks.append(("ffmpeg", False, str(exc)))

    # soffice（缺失不致命：仅 docx/pptx 需要）
    try:
        checks.append(("soffice", True, find_soffice(cfg)))
    except VisionError as exc:
        checks.append(("soffice", False, exc.as_text()))

    return checks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="public-eye-selfcheck", description="public-eye 自检"
    )
    parser.add_argument("--config", default=None, help="配置文件路径（默认 ./config.yaml）")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except VisionError as exc:
        print(exc.as_text())
        print("提示：请先填写 config.yaml 中的 llm.backends（base_url / api_key / model）后再运行自检。")
        return 1

    results = run_checks(cfg)
    ok = True
    for name, passed, detail in results:
        mark = "OK  " if passed else "FAIL"
        print(f"[{mark}] {name}: {detail}")
        if not passed and name != "soffice":
            ok = False

    print("\n自检结果:", "通过" if ok else "存在失败项（见上）")
    if not ok:
        print("提示：请检查 config.yaml 中的 llm.backends（base_url / api_key / model）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
