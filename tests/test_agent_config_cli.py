"""Offline agent configuration CLI preserves documents and validates filters."""

import json
import tomllib

import pytest

from msgflux.cli import main

pytest.importorskip("tomlkit")


def _config(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        "# keep this comment\n"
        "[defaults]\nagent = 'coding'\nmodel = 'openai/test'\n"
        "[agents.coding]\npreset = 'coding' # keep field comment\n"
        "description = 'existing'\n"
        "[agents.coding.mcp.files]\ninclude_tools = ['read']\n"
    )

    return path


def _invoke(capsys, *args, ok=True):
    if ok:
        main(["agents", *args, "--json"])
    else:
        with pytest.raises(SystemExit) as error:
            main(["agents", *args, "--json"])
        assert error.value.code == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    return json.loads(captured.out)


def test_add_agent_json_and_duplicate_error_preserve_config(tmp_path, capsys):
    path = _config(tmp_path)
    result = _invoke(
        capsys,
        "add",
        "researcher",
        "--preset",
        "explorer",
        "--description",
        "search",
        "--config",
        str(path),
    )
    assert result == {
        "config_path": str(path.resolve()),
        "agent": "researcher",
        "changed": True,
    }
    data = tomllib.loads(path.read_text())
    assert data["agents"]["researcher"] == {
        "preset": "explorer",
        "description": "search",
    }
    assert "keep this comment" in path.read_text()
    assert data["agents"]["coding"]["description"] == "existing"
    before = path.read_bytes()
    error = _invoke(
        capsys,
        "add",
        "researcher",
        "--preset",
        "bot",
        "--config",
        str(path),
        ok=False,
    )
    assert "already exists" in error["error"]
    assert path.read_bytes() == before


def test_mcp_add_list_tools_replace_and_remove(tmp_path, capsys):
    path = _config(tmp_path)
    added = _invoke(
        capsys,
        "mcp",
        "add",
        "coding",
        "web",
        "--include",
        "tool1",
        "--include",
        "tool2",
        "--config",
        str(path),
    )
    assert added["changed"] is True
    listing = _invoke(capsys, "mcp", "list", "coding", "--config", str(path))
    assert listing["servers"] == {
        "files": {"include_tools": ["read"]},
        "web": {"include_tools": ["tool1", "tool2"]},
    }
    shown = _invoke(capsys, "mcp", "tools", "coding", "web", "--config", str(path))
    assert shown["changed"] is False
    assert shown["filters"] == {"include_tools": ["tool1", "tool2"]}
    replaced = _invoke(
        capsys,
        "mcp",
        "tools",
        "coding",
        "web",
        "--exclude",
        "bad",
        "--config",
        str(path),
    )
    assert replaced["changed"] is True
    assert replaced["filters"] == {"exclude_tools": ["bad"]}
    text = path.read_text()
    assert "tool1" not in text and "include_tools" in text
    assert "[agents.coding.mcp.files]" in text
    assert "# keep field comment" in text
    removed = _invoke(capsys, "mcp", "remove", "coding", "web", "--config", str(path))
    assert removed["changed"] is True
    assert "web" not in tomllib.loads(path.read_text())["agents"]["coding"]["mcp"]


def test_invalid_filters_and_unknown_targets_do_not_publish(tmp_path, capsys):
    path = _config(tmp_path)
    before = path.read_bytes()
    error = _invoke(
        capsys,
        "mcp",
        "add",
        "coding",
        "web",
        "--include",
        " ",
        "--config",
        str(path),
        ok=False,
    )
    assert "non-empty" in error["error"]
    with pytest.raises(SystemExit) as mixed:
        main(
            [
                "agents",
                "mcp",
                "add",
                "coding",
                "web",
                "--include",
                "a",
                "--exclude",
                "b",
                "--config",
                str(path),
                "--json",
            ]
        )
    assert mixed.value.code == 2
    capsys.readouterr()
    error = _invoke(
        capsys, "mcp", "tools", "coding", "missing", "--config", str(path), ok=False
    )
    assert "not configured" in error["error"]
    assert path.read_bytes() == before
