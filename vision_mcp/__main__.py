"""入口：public-eye [--config <path>] [serve|init|selfcheck]

不带子命令时等价于 serve，兼容 `python -m vision_mcp` 的旧用法。
"""

from __future__ import annotations

import argparse
import sys

from .config import load_config
from .errors import VisionError
from .server import create_server

COMMANDS = ("serve", "init", "selfcheck")


def _parser(prog: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument(
        "--config",
        default=None,
        help="配置文件路径（默认 ./config.yaml）",
    )
    return parser


def cmd_serve(argv: list[str]) -> int:
    args = _parser("public-eye serve", "启动 public-eye MCP 服务").parse_args(argv)

    try:
        cfg = load_config(args.config)
    except VisionError as exc:
        print(exc.as_text(), file=sys.stderr)
        return 1

    print(
        f"public-eye 启动: http://{cfg.server.host}:{cfg.server.port}{cfg.server.mcp_path}",
        file=sys.stderr,
    )
    print(f"  后端: {cfg.active} -> {cfg.backend.base_url} / {cfg.backend.model}", file=sys.stderr)
    print(f"  配置: {cfg.config_path}", file=sys.stderr)

    server = create_server(cfg)
    server.run(transport="streamable-http")
    return 0


def cmd_init(argv: list[str]) -> int:
    args = _parser("public-eye init", "生成 config.yaml 并创建运行时目录").parse_args(argv)

    from .init import init_project

    try:
        created, skipped = init_project(args.config)
    except (OSError, ValueError) as exc:
        print(f"[错误] 初始化失败: {exc}", file=sys.stderr)
        return 1

    for message in created:
        print(f"  + {message}")
    for message in skipped:
        print(f"  = {message}")
    print("初始化完成。请填写 config.yaml 中的 llm.backends（base_url / api_key / model）。")
    return 0


def cmd_selfcheck(argv: list[str]) -> int:
    from .selfcheck import main as selfcheck_main

    return selfcheck_main(argv)


_HANDLERS = {
    "serve": cmd_serve,
    "init": cmd_init,
    "selfcheck": cmd_selfcheck,
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    # 首个参数不是选项时视为子命令；否则按 serve 处理（旧用法）。
    if args and not args[0].startswith("-"):
        handler = _HANDLERS.get(args[0])
        if handler is None:
            available = " / ".join(COMMANDS)
            print(f"[错误] 未知子命令: {args[0]}\n可用子命令: {available}", file=sys.stderr)
            return 2
        return handler(args[1:])

    return cmd_serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
