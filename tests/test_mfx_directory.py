"""Directory browsing and current-turn workspace activity in MFX."""

from io import StringIO
from json import dumps
from unittest.mock import AsyncMock

import pytest

from msgflux.runtime.service.records import EventRecord, ServiceThread, SnapshotRecord

NOW = "2026-12-06T12:00:00Z"
SOURCE = ("agent:root",)


def event(kind, data, run="root", source=SOURCE):
    return EventRecord(kind, NOW, data, run, source)


def tool(name, arguments, result, **extra):
    return event(
        "tool.end",
        {
            "tool_name": name,
            "arguments": arguments,
            "result": result,
            **extra,
        },
    )


@pytest.mark.parametrize(
    ("command", "code", "expected"),
    [
        ("cat -- 'docs/User guide.md'", 0, (("docs/User guide.md", "Read"),)),
        ("sed -n '1,20p' src/util.py", 0, (("src/util.py", "Read"),)),
        ("sed -i 's/foo/bar/g' a.txt", 0, (("a.txt", "Edit command"),)),
        ("grep -rn -e 'needle' src", 1, (("src", "Searched"),)),
        ("rg -n -A 3 needle src", 1, (("src", "Searched"),)),
        ("grep -rn -B 2 -m3 -e needle src", 1, (("src", "Searched"),)),
        ("rg -n -A needle src", 0, ()),
        ("rg --context= needle src", 0, ()),
        ("rg -A", 0, ()),
        ("rg --files src", 0, (("src", "Listed"),)),
        ("rg -n 'needle' ./src", 0, (("src", "Searched"),)),
        ("tail -n 20 /workspace/src/util.py", 0, (("src/util.py", "Read"),)),
        ("wc -l src/util.py", 0, (("src/util.py", "Read"),)),
        ("stat -c '%s' src/util.py", 0, (("src/util.py", "Metadata"),)),
        ("find src -type f -name '*.py'", 0, (("src", "Listed"),)),
        ("find src -delete", 0, ()),
        ("grep -c needle src/util.py", 1, (("src/util.py", "Searched"),)),
        ("cat /workspace/../outside.txt", 0, ()),
        ("cat missing.txt", 1, ()),
        ("cat a.txt | sed -n '1p'", 0, ()),
        ("cat a.txt # unrelated.txt", 0, ()),
        ("cat *.py", 0, ()),
        ("python read.py", 0, ()),
    ],
)
def test_shell_attribution_is_limited_to_supported_commands(command, code, expected):
    from msgflux.tui.workspace_activity import _shell_entries

    assert _shell_entries(command, code, "/workspace") == expected


@pytest.mark.parametrize(
    ("command", "stdout"),
    [
        (
            "rg -n needle src",
            "src/a.py:1:needle\nsrc/a.py:2:needle\nsrc/b.py:3:needle\n",
        ),
        (
            "rg -n -A3 needle src",
            "src/a.py:1:needle\nsrc/a.py-2-context\n--\nsrc/b.py:3:needle\n",
        ),
        (
            "grep -rnC 2 -m1 -e needle src",
            "src/a.py-1-context\nsrc/a.py:2:needle\n--\nsrc/b.py:3:needle\n",
        ),
        (
            "rg -n --stats --before-context=2 --max-count 2 needle src",
            "src/a.py:1:needle\n--\nsrc/b.py:3:needle\n\n2 matches\n",
        ),
        (
            "rg -nA=3 --context 2 needle src",
            "src/a.py:1:needle\nsrc/a.py-2-context\n--\nsrc/b.py:3:needle\n",
        ),
        ("grep -rl needle src", "src/a.py\nsrc/b.py\n"),
        ("grep -rc needle src", "src/a.py:2\nsrc/zero.py:0\nsrc/b.py:1\n"),
        ("rg needle src", "src/a.py:needle\nsrc/b.py:needle\n"),
        (
            "rg --json needle src",
            "\n".join(
                dumps({"type": "match", "data": {"path": {"text": path}}})
                for path in ("src/a.py", "src/b.py", "outside.txt")
            ),
        ),
    ],
)
def test_shell_search_reports_each_matching_file(command, stdout):
    from msgflux.tui.workspace_activity import _shell_entries

    assert _shell_entries(command, 0, "/workspace", stdout=stdout) == (
        ("src", "Searched"),
        ("src/a.py", "Searched"),
        ("src/b.py", "Searched"),
    )


def test_find_reports_listed_root_and_paths_returned_by_the_command():
    from msgflux.tui.workspace_activity import _shell_entries

    assert _shell_entries(
        "find src -maxdepth 2 -type f -name '*.py' -print0",
        0,
        "/workspace",
        stdout="src/a.py\0src/b.py\0outside.py\0",
    ) == (
        ("src", "Listed"),
        ("src/a.py", "Found"),
        ("src/b.py", "Found"),
    )


def test_directory_displays_unattributed_bash_outcomes_as_distinct_counts():
    from types import SimpleNamespace

    from msgflux.tui.builtin.directory import DirectoryView

    session = SimpleNamespace(local=False, thread=ServiceThread("thread", "root"))
    view = DirectoryView(session, pytest.fail)
    view.observe(event("run.start", {}))
    view.observe(
        tool(
            "bash",
            {"command": ["cat a.py", "cat b.py", "cat missing.py", "true", "cat c.py"]},
            {
                "results": [
                    {"status": "timed_out"},
                    {"status": "not_executed"},
                    {"status": "exited", "returncode": 3},
                    {"status": "exited", "returncode": 0},
                    {"status": "exited", "returncode": -15},
                ],
            },
        )
    )
    assert not view.activity.paths
    assert view.render(80, "").rows == (
        "Timeout \u00d71",
        "Signal \u00d71",
        "Skipped \u00d71",
        "Nonzero exit \u00d71",
        "Shell \u00d71",
    )


@pytest.mark.asyncio
async def test_files_activity_and_lazy_directory_preserve_the_preview(tmp_path):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering.surface import Surface

    dirname = tmp_path / "utils"
    dirname.mkdir()
    observed = dirname / "util.py"
    observed.write_text("print('visible')\n")
    (dirname / "other.py").write_text("untouched\n")
    surface = Surface(StringIO(), "#ffc300")
    thread = ServiceThread("thread", "root", str(tmp_path))
    app = App(TerminalSession(AsyncMock(), thread, local=True), surface)
    app.snapshot(SnapshotRecord("thread"))
    app.select_panel_area("files")

    def paint():
        surface.paint(
            app.transcript, app.draft, thread, "Ready", (100, 24), panel=app.panel
        )
        return [surface.previous.row_text(y) for y in range(24)]

    def click_option(key):
        paint()
        y = next(y for y, option in surface.panel_options.items() if option == key)
        app.panel_mouse(0, surface.panel_rect.x + 3, y)

    app.event(event("run.start", {}))
    app.event(tool("read", {"path": "utils/util.py"}, "first"))
    app.event(
        tool(
            "bash",
            {"command": dumps(["cat utils/util.py", "python anything.py"])},
            {
                "results": [{"status": "exited", "returncode": 0}] * 2,
            },
        )
    )
    app.event(
        tool("grep", {"path": "utils"}, {"matches": [{"path": "/utils/util.py"}]})
    )
    app.event(
        tool(
            "edit",
            {},
            {"status": "completed"},
            workspace_change={
                "path": "/utils/util.py",
                "operation": "update",
                "diff": "",
            },
        )
    )
    app.event(event("run.end", {}))
    rows = paint()
    assert any("util.py" in row and "Read" in row for row in rows)
    assert all("other.py" not in row for row in rows)
    assert app.panel.current is app.directory.tab
    assert app.directory.activity.paths["utils/util.py"] == {
        "Read": 2,
        "Searched": 1,
        "Edited": 1,
    }
    assert app.directory.activity.shell_outcomes == {"unattributed": 1}

    x, _, y = surface.directory_button
    app.panel_mouse(0, x, y)
    await app.refresh_directory()
    assert set(app.directory.directories) == {"."}
    click_option("dir:utils")
    await app.refresh_directory()
    assert any("other.py" in row for row in paint())
    click_option("file:utils/util.py")
    await app.submission
    assert app.panel.current.key == observed.as_uri()
    app.event(tool("read", {"path": "utils/other.py"}, "second"))
    assert app.panel.current.key == observed.as_uri()
    assert any("visible" in row for row in paint())

    app.event(
        event("run.start", {"root_run_id": "root"}, "child", (*SOURCE, "agent:child"))
    )
    app.event(event("run.resume", {}))
    assert app.directory.activity.paths
    app.event(event("run.start", {}, "next"))
    app.event(tool("read", {"path": "utils/old.py"}, "late previous run"))
    assert not app.directory.activity.paths
