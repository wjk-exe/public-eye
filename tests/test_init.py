"""init 子命令与 init_project 的行为。"""

from __future__ import annotations

from vision_mcp.__main__ import main
from vision_mcp.init import init_project, read_paths_lenient


def test_creates_config_and_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    created, _ = init_project()

    assert (tmp_path / "config.yaml").is_file()
    for name in ("temp", "logs", "data"):
        assert (tmp_path / ".public-eye" / name).is_dir()
    assert any("已生成配置文件" in m for m in created)


def test_idempotent_keeps_existing_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    init_project()

    marker = "llm:\n  active: keep\n"
    (tmp_path / "config.yaml").write_text(marker, encoding="utf-8")

    _, skipped = init_project()
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == marker
    assert any("配置文件已存在" in m for m in skipped)


def test_custom_config_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "sub" / "custom.yaml"
    init_project(str(target))
    assert target.is_file()


def test_read_paths_lenient_falls_back_on_bad_shape(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("paths: [not, a, mapping]", encoding="utf-8")
    cfg = read_paths_lenient(path)
    assert cfg.temp_dir == ".public-eye/temp"
    assert cfg.log_dir == ".public-eye/logs"


def test_read_paths_lenient_reads_custom_dirs(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text('paths:\n  temp_dir: "mytmp"\n  log_dir: "mylogs"\n', encoding="utf-8")
    cfg = read_paths_lenient(path)
    assert cfg.temp_dir == "mytmp"
    assert cfg.log_dir == "mylogs"
    assert cfg.data_dir == ".public-eye/data"


def test_cli_init_returns_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0


def test_cli_unknown_command_returns_two():
    assert main(["bogus"]) == 2
