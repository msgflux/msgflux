"""Side-panel review of completed tool calls and recorded workspace changes."""

import asyncio
from io import StringIO
from itertools import count
from shutil import which
from subprocess import run
from unittest.mock import AsyncMock, Mock

import pytest

from msgflux.runtime.service.records import EventRecord, ServiceThread, SnapshotRecord
from msgflux.tools.shell import ShellCommandResult, ShellResult

NOW = "2026-12-04T22:00:00Z"


@pytest.fixture
def app():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering.surface import Surface

    return App(
        TerminalSession(AsyncMock(), ServiceThread("thread", "root")),
        Surface(StringIO(), "#ffc300"),
    )


def paint(app, *, width=100, height=24):
    app.surface.paint(
        app.transcript,
        app.draft,
        app.session.thread,
        "Ready",
        (width, height),
        panel=app.panel,
    )
    return [app.surface.previous.row_text(y) for y in range(height)]


def click_text(app, label):
    y, row = next((y, row) for y, row in enumerate(paint(app)) if label in row)
    app.click(row.index(label), y)


def visible_rows(content):
    from termflow.ansi.utils import visible

    return [visible(row) for row in content.rows]


@pytest.mark.asyncio
async def test_live_sections_follow_independently_of_the_workspace(app, tmp_path):
    app.session = type(app.session)(
        app.session.client,
        ServiceThread("thread", "root", cwd=str(tmp_path)),
        local=True,
    )
    app.reset_panel()
    (tmp_path / "manual.txt").write_text("Inspect manually")
    (tmp_path / "readme.txt").write_text("Inspect through the agent")
    (tmp_path / "another.txt").write_text("Another file")
    app.snapshot(SnapshotRecord("thread"))
    panel = app.registry.commands["panel"].handler
    panel("workspace", app.context)
    tree = app.panel.current
    assert await tree.refresh()
    assert {"manual.txt", "readme.txt"} <= {
        entry.label for entry in tree.render(48, "#ffc300").options
    }
    app.key("ctrl-f", "")
    app.key("paste", "manual")
    assert len(tree.render(48, "#ffc300").options) == 1
    app.key("escape", "")
    tree.select_option("file:manual.txt")
    await app.submission
    assert "Inspect manually" in "\n".join(paint(app))
    manual_file = app.panel.current

    def event(kind, **data):
        app.event(EventRecord(kind, NOW, data, "run", ("agent:root",)))

    event("run.start")
    event(
        "tool.end",
        tool_name="apply_patch",
        tool_call_id="create",
        workspace_change={
            "path": "/changed.txt",
            "operation": "create",
            "diff": "@@ -0,0 +1 @@\n" + "\n".join(f"+change {i}" for i in range(40)),
        },
    )
    event(
        "tool.end",
        tool_name="read",
        tool_call_id="read",
        arguments={"path": "readme.txt"},
        result="Latest read content",
    )
    assert app.panel.current is manual_file
    panel("live", app.context)
    event(
        "tool.start",
        tool_name="bash",
        tool_call_id="shell",
        arguments={"command": "echo ping"},
    )
    rows = "\n".join(paint(app, height=42))
    assert "◌ echo" in rows
    assert "echo ping" not in "\n".join(
        row[app.surface.panel_rect.x :] for row in rows.splitlines()
    )
    assert "Latest read content" in rows
    assert "change 0" in rows
    execution, exploration, changes = app.panel.current.sections
    app.key("down", "")
    app.key("down", "")
    app.key("pagedown", "")
    assert app.panel.focused_section is changes
    assert changes.tab.scroll > 0
    assert execution.tab.scroll == exploration.tab.scroll == 0
    app.key("left", "")
    assert changes.collapsed
    app.key("right", "")
    assert not changes.collapsed
    paint(app, height=42)
    view = app.surface.panel_view_for(exploration.tab.key)
    assert not view.options
    app.panel_mouse(0, view.rect.x + 4, view.rect.y)
    assert exploration.collapsed
    assert app.panel.focused_section is exploration
    app.panel_mouse(0, view.rect.x + 4, view.rect.y)
    assert not exploration.collapsed
    app.key("down", "")
    panel("workspace", app.context)
    assert app.panel.current is manual_file
    panel("live", app.context)
    assert app.panel.focused_section is changes
    assert changes.tab.scroll > 0
    event(
        "tool.end",
        tool_name="apply_patch",
        tool_call_id="next-edit",
        workspace_change={
            "path": "/another.txt",
            "operation": "update",
            "diff": "@@ -1 +1 @@\n-before\n+after",
        },
    )
    assert changes.tab.render(60, "#ffc300").selected_option == "changed.txt"
    changes.tab.choose("follow-latest")
    assert changes.tab.render(60, "#ffc300").selected_option == "another.txt"


@pytest.mark.asyncio
async def test_exploration_queues_two_events_and_delays_eviction(app, monkeypatch):
    from msgflux.tui.builtin import workspace

    now = 10
    monkeypatch.setattr(workspace, "monotonic", lambda: now)
    app.select_panel_area("live")
    source = ("agent:root",)
    app.event(EventRecord("run.start", NOW, {}, "run", source))
    exploration = app.panel.current.sections[1].tab

    def read(path):
        app.event(
            EventRecord(
                "tool.end",
                NOW,
                {
                    "tool_name": "read",
                    "tool_call_id": path,
                    "arguments": {"path": path},
                    "result": "Read contents",
                },
                "run",
                source,
            )
        )

    def headings():
        return [
            row
            for row in visible_rows(exploration.render(60, "#ffc300"))
            if row.startswith("Read ·")
        ]

    read("first.txt")
    assert headings() == ["Read · first.txt"]
    read("second.txt")
    assert headings() == ["Read · second.txt", "Read · first.txt"]
    read("third.txt")
    now = 10.5
    assert not await exploration.refresh()
    assert headings() == ["Read · second.txt", "Read · first.txt"]
    now = 11
    assert await exploration.refresh()
    assert headings() == ["Read · third.txt", "Read · second.txt"]
    assert not exploration.render(60, "#ffc300").options

    app.event(EventRecord("run.start", NOW, {}, "next-run", source))
    assert not headings()


def test_short_live_panel_prioritizes_the_selected_section(app):
    app.select_panel_area("live")
    source = ("agent:root",)
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "edit",
                "tool_call_id": "edit",
                "workspace_change": {
                    "path": "/compact.txt",
                    "operation": "create",
                    "diff": "@@ -0,0 +1,20 @@\n"
                    + "\n".join(f"+line {i}" for i in range(20)),
                },
            },
            "run",
            source,
        )
    )
    execution, exploration, changes = app.panel.current.sections
    paint(app, height=7)
    view = app.surface.panel_view_for(changes.tab.key)
    assert view.rect.height == 1
    app.panel_mouse(0, view.rect.x + 4, view.rect.y)
    assert app.panel.focused_section is changes
    assert not changes.collapsed
    paint(app, height=7)
    before = app.surface.panel_view_for(changes.tab.key)
    assert before.page > 0
    assert app.surface.panel_view_for(execution.tab.key).rect.height == 1
    app.key("pagedown", "")
    assert changes.tab.scroll > 0
    paint(app, height=7)
    assert (
        "follow-latest" in app.surface.panel_view_for(changes.tab.key).options.values()
    )
    paint(app, height=24)
    assert app.surface.panel_view_for(changes.tab.key).rect.height > before.rect.height
    paint(app, height=3)
    assert app.surface.panel_view_for(changes.tab.key) is not None
    app.key("up", "")
    paint(app, height=3)
    assert app.surface.panel_view_for(exploration.tab.key) is not None


def test_live_uses_more_space_for_sections_with_previews(app):
    app.select_panel_area("live")
    source = ("agent:root",)
    app.event(EventRecord("run.start", NOW, {}, "run", source))
    execution, exploration, changes = (
        section.tab for section in app.panel.current.sections
    )

    def heights():
        paint(app, height=30)
        return tuple(
            app.surface.panel_view_for(tab.key).rect.height
            for tab in (execution, exploration, changes)
        )

    idle, empty_exploration, empty_changes = heights()
    assert idle == 2
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "read",
                "tool_call_id": "read",
                "arguments": {"path": "guide.txt"},
                "result": "Guide contents",
            },
            "run",
            source,
        )
    )
    _, only_exploration, still_empty = heights()
    assert only_exploration > empty_exploration
    assert still_empty == empty_changes
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "edit",
                "tool_call_id": "edit",
                "workspace_change": {
                    "path": "/guide.txt",
                    "operation": "create",
                    "diff": "@@ -0,0 +1 @@\n+hi",
                },
            },
            "run",
            source,
        )
    )
    _, exploration_height, changes_height = heights()
    assert abs(exploration_height - changes_height) <= 1
    for i in range(10):
        app.event(
            EventRecord(
                "tool.start",
                NOW,
                {"tool_name": "test", "tool_call_id": str(i)},
                "run",
                source,
            )
        )
    assert heights()[0] == 5
    assert app.surface.panel_view_for(execution.key).scrollbar is not None


def test_live_exploration_previews_bash_and_reports_unattributed_activity(
    app, tmp_path, monkeypatch
):
    from msgflux.tui.builtin import workspace

    clock = count(10, 2)
    monkeypatch.setattr(workspace, "monotonic", lambda: next(clock))
    app.session.thread = ServiceThread("thread", "root", cwd=str(tmp_path))
    app.reset_panel()
    app.registry.commands["panel"].handler("live", app.context)

    def event(kind, **data):
        app.event(EventRecord(kind, NOW, data, "run", ("agent:root",)))

    def bash(command, stdout, returncode=0):
        event(
            "tool.end",
            tool_name="bash",
            arguments={"command": command},
            result={
                "results": [
                    {"status": "exited", "stdout": stdout, "returncode": returncode}
                ]
            },
        )

    def screen():
        return "\n".join(paint(app, height=42))

    event("run.start")
    bash("cat *.md", "Unknown attribution")
    assert "Shell \u00d71" in screen()
    assert "No workspace activity" not in screen()

    bash("sed -n '1,3p' README.md", "Project overview")
    assert "Read · README.md" in screen()
    assert "Project overview" in screen()

    bash(
        f"cd '{tmp_path}' && rg -n 'PanelTab' src | head -15",
        "src/panels.py:7:class PanelTab\n"
        "src/panels.py-8-    pass\n"
        "src/panels.py:30:class Other\n"
        "src/app.py:10:class App",
    )
    exploration = app.panel.current.sections[1].tab
    content = exploration.render(60, "#ffc300")
    assert visible_rows(content)[:10] == [
        "Searched · src",
        "src/panels.py  L7-8",
        "class PanelTab",
        "    pass",
        "",
        "src/panels.py  L30",
        "class Other",
        "",
        "src/app.py  L10",
        "class App",
    ]
    assert not content.status

    bash("rg -n 'missing' src", "", returncode=1)
    assert "No matches" in screen()

    bash("rg --files src", "src/panels.py\nsrc/app.py\n")
    assert "Listed · src" in screen()
    assert "src/app.py" in screen()
    assert "explored" not in screen()
    bash("cd src && sed -n '1,4p' panels.py", "class PanelTab:")
    assert "Read · src/panels.py" in screen()
    bash(
        """grep -nE --color=never "class|def" -A 12 src/panels.py | sed -n '1,50p' 2>/dev/null""",
        "7:class PanelTab",
    )
    content = exploration.render(60, "#ffc300")
    assert visible_rows(content)[:3] == [
        "Searched",
        "src/panels.py  L7",
        "class PanelTab",
    ]
    search_rows = content.rows
    from termflow.ansi import fg_color

    from msgflux.tui.rendering.palette import SEARCH

    assert any(f"{fg_color(SEARCH)}src/panels.py  L7" in row for row in search_rows)
    bash("head -5 src/panels.py", "def render():\n    return 1")
    assert "Read · src/panels.py" in screen()
    assert any("\x1b[" in row for row in exploration.render(60, "#ffc300").rows[1:])
    event(
        "tool.end",
        tool_name="grep",
        arguments={"path": "src"},
        result={
            "matches": [
                {"path": "src/app.py", "line": 23, "text": "def render():"},
                {"path": "src/app.py", "line": 24, "text": "    return 1"},
            ]
        },
    )
    assert visible_rows(exploration.render(60, "#ffc300"))[1:4] == [
        "src/app.py  L23-24",
        "def render():",
        "    return 1",
    ]
    bash("cd .. && sed -n '1,4p' panels.py", "outside the workspace")
    assert (
        "outside the workspace"
        not in app.panel.current.sections[1].tab.render(60, "#ffc300").rows
    )


def test_live_execution_keeps_inspectable_history_across_turns(app):
    app.select_panel_area("live")
    execution, exploration, _ = (section.tab for section in app.panel.current.sections)

    def event(kind, data, run="run"):
        app.event(EventRecord(kind, NOW, data, run, ("agent:root",)))

    event("run.start", {})
    data = {
        "tool_name": "bash",
        "tool_call_id": "steps",
        "arguments": {
            "command": [
                "cd . && git -C src -c color.ui=never --no-pager diff; python test.py",
                "pytest -q",
                "cat README.md",
            ]
        },
    }
    event("tool.start", data)
    assert visible_rows(execution.render(60, "#ffc300")) == [
        "◌ cd, git diff, python, pytest, cat"
    ]
    event(
        "tool.end",
        {
            **data,
            "result": {
                "results": [
                    *({"status": "exited", "returncode": 0} for _ in range(2)),
                    {"status": "exited", "returncode": 0, "stdout": "README contents"},
                ]
            },
        },
    )
    event(
        "tool.end",
        {
            "tool_name": "read",
            "tool_call_id": "read",
            "arguments": {"path": "guide.md"},
            "result": "Guide contents",
        },
    )
    assert visible_rows(execution.render(60, "#ffc300")) == [
        "✓ read",
        "✓ cd, git diff, python, pytest, cat",
    ]

    for tool_id, command, returncode in (
        ("status", "git status --short", 0),
        ("checkout", "git checkout main", 1),
        ("checkout", "git checkout main", 1),
        ("log", "git log --oneline", 0),
    ):
        event(
            "tool.end",
            {
                "tool_name": "bash",
                "tool_call_id": tool_id,
                "arguments": {"command": command},
                "result": {
                    "results": [
                        {
                            "status": "exited",
                            "returncode": returncode,
                            "stdout": tool_id,
                        }
                    ]
                },
            },
        )
    event("run.end", {})
    assert visible_rows(execution.render(60, "#ffc300")) == [
        "  ▸ History · 1",
        "✓ git log",
        "\u00d7 git checkout",
        "✓ git status",
        "✓ read",
    ]

    def render():
        return exploration.render(60, "#ffc300")

    assert "Guide contents" in "\n".join(paint(app, height=42))
    assert "README contents" in "\n".join(paint(app, height=42))
    viewport = app.surface.panel_view_for(execution.key)
    app.panel_mouse(0, viewport.rect.x + 4, min(viewport.actions))
    expanded = execution.render(60, "#ffc300")
    assert visible_rows(expanded)[-1] == "✓ cd, git diff, python, pytest, cat"
    narrow = execution.render(10, "#ffc300")
    assert visible_rows(narrow)[-1].endswith("…")
    assert narrow.row_actions[-2] == narrow.row_actions[-1]
    app.transcript.recent_tools.clear()
    execution.choose(expanded.row_actions[-1])
    assert app.panel.inspecting
    rows = visible_rows(app.panel.current.render(60, "#ffc300"))
    assert "git -C src" in "\n".join(rows)
    assert "README contents" in rows
    app.key("escape", "")

    event("run.start", {}, "next-run")
    assert visible_rows(execution.render(60, "#ffc300"))[0] == "  ▾ History · 1"
    assert render().rows == ("No workspace activity this turn.",)
    assert not render().options


@pytest.mark.asyncio
async def test_live_read_preview_links_to_full_workspace_file(app, tmp_path):
    app.session = type(app.session)(
        app.session.client,
        ServiceThread("thread", "root", cwd=str(tmp_path)),
        local=True,
    )
    app.reset_panel()
    source = "\n".join(f"line {i}" for i in range(1, 12))
    (tmp_path / "notes.txt").write_text(source)
    app.select_panel_area("live")
    app.event(EventRecord("run.start", NOW, {}, "run", ("agent:root",)))
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {"tool_name": "read", "arguments": {"path": "notes.txt"}, "result": source},
            "run",
            ("agent:root",),
        )
    )
    exploration = app.panel.current.sections[1].tab
    rows = visible_rows(exploration.render(60, "#ffc300"))
    assert rows[0] == "Read · notes.txt  ↗ Open file"
    compact = visible_rows(exploration.render(22, "#ffc300"))
    assert compact[:2] == ["Read · notes.txt", "↗ Open file"]
    assert rows[1:] == [
        "line 1",
        "line 2",
        "line 3",
        "line 4",
        "line 5",
        "…",
    ]
    frame = paint(app, height=42)
    y, row = next((y, row) for y, row in enumerate(frame) if "Open file" in row)
    app.panel_mouse(0, row.index("Open file"), y)
    await app.submission
    assert app.panel.display_area == "workspace"
    assert "line 11" in "\n".join(paint(app, height=42))


def test_shortened_path_keeps_the_filename():
    pytest.importorskip("termflow")
    from msgflux.tui.rendering.markdown import shorten_path

    path = "/users/vilson/docs/agi/runtime/providers/model.py"
    assert shorten_path(path, 33) == "/users/vilson/docs/agi/…/model.py"
    assert shorten_path(path, 10).endswith("model.py")


def test_live_changes_keyboard_navigation_stays_inside_file_list(app):
    app.select_panel_area("live")
    live = app.panel.current
    changes = live.sections[-1]
    app.panel.focus_section(changes)
    source = ("agent:root",)
    app.event(EventRecord("run.start", NOW, {}, "run", source))
    for path in ("first.py", "second.py", "third.py"):
        app.event(
            EventRecord(
                "tool.end",
                NOW,
                {
                    "tool_name": "write",
                    "tool_call_id": path,
                    "workspace_change": {
                        "path": path,
                        "operation": "create",
                        "diff": f"@@ -0,0 +1 @@\n+{path}",
                    },
                },
                "run",
                source,
            )
        )
    assert changes.tab.render(60, "").selected_option == "third.py"
    app.request_interrupt = Mock()
    app.key("enter", "")
    assert changes.tab.render(60, "").selected_option == "follow-latest"
    app.key("down", "")
    content = changes.tab.render(60, "")
    assert content.selected_option == next(
        option.key for option in content.options if option.label == "All files"
    )
    assert all(
        path in visible_rows(content) for path in ("first.py", "second.py", "third.py")
    )
    app.key("up", "")
    assert changes.tab.render(60, "").selected_option == "follow-latest"
    app.key("down", "")
    app.key("down", "")
    app.key("down", "")
    content = changes.tab.render(60, "")
    assert content.selected_option == "second.py"
    assert "Esc back" in content.status
    assert app.panel.focused_section is changes
    app.key("escape", "")
    app.request_interrupt.assert_not_called()
    assert changes.tab.render(60, "").selected_option == "second.py"
    app.key("up", "")
    assert app.panel.focused_section is live.sections[1]


def test_live_identifies_workspace_mutations_and_explored_has_its_own_empty_state(app):
    app.select_panel_area("workspace")
    content = app.panel.current.render(60, "#ffc300")
    assert content.rows == ("No files explored this turn.",)
    assert [choice.label for choice in content.menu_choices] == ["Changed", "Explored"]
    app.select_panel_area("live")
    execution, exploration, _ = (section.tab for section in app.panel.current.sections)
    app.event(EventRecord("run.start", NOW, {}, "run", ("agent:root",)))
    data = {
        "tool_name": "bash",
        "tool_call_id": "mutations",
        "arguments": {
            "command": [
                "rm -rf build",
                "rmdir old",
                "sed -i 's/a/b/g' a.py",
                "sed --in-place 's/a/b/g' b.py",
                "find . -delete",
                "cat > log.txt",
                "sed -n '1,5p' a.py",
            ]
        },
    }
    app.event(EventRecord("tool.start", NOW, data, "run", ("agent:root",)))
    assert visible_rows(execution.render(60, "#ffc300")) == [
        "◌ rm, rmdir, sed, find, cat"
    ]
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                **data,
                "result": {
                    "results": [
                        {"status": "exited", "returncode": 0}
                        for _ in data["arguments"]["command"]
                    ]
                },
            },
            "run",
            ("agent:root",),
        )
    )
    assert visible_rows(execution.render(60, "#ffc300")) == [
        "✓ rm, rmdir, sed, find, cat"
    ]
    assert "Edit command · b.py" in exploration.render(80, "#ffc300").status


@pytest.mark.parametrize("light", [False, True])
def test_live_marks_a_failed_shell_operation_with_a_theme_color(app, light):
    from termflow.ansi import fg_color

    from msgflux.tui.rendering.palette import ERROR, semantic_color

    app.directory.light = light
    app.select_panel_area("live")
    execution = app.panel.current.sections[0].tab
    source = ("agent:root",)
    app.event(EventRecord("run.start", NOW, {}, "run", source))
    data = {
        "tool_name": "bash",
        "tool_call_id": "checks",
        "arguments": {"command": "pytest"},
    }
    app.event(EventRecord("tool.start", NOW, data, "run", source))
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                **data,
                "result": {"results": [{"status": "exited", "returncode": 1}]},
            },
            "run",
            source,
        )
    )
    content = execution.render(60, "#ffc300")
    assert visible_rows(content) == ["\u00d7 pytest"]
    assert content.rows[0].startswith(fg_color(semantic_color(ERROR, light=light)))


@pytest.mark.asyncio
async def test_workspace_switches_tree_sources_and_file_views(app, tmp_path):
    app.session = type(app.session)(
        app.session.client,
        ServiceThread("thread", "root", cwd=str(tmp_path)),
        local=True,
    )
    app.reset_panel()
    (tmp_path / "guide.txt").write_text("Current file contents")
    (tmp_path / "unrelated.txt").write_text("Unrelated file")
    app.event(EventRecord("run.start", NOW, {}, "run", ("agent:root",)))
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "read",
                "arguments": {"path": "guide.txt"},
                "result": "Read content",
            },
            "run",
            ("agent:root",),
        )
    )
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "edit",
                "workspace_change": {
                    "path": "/guide.txt",
                    "operation": "update",
                    "diff": "@@ -1 +1 @@\n-before edit\n+after edit",
                },
            },
            "run",
            ("agent:root",),
        )
    )
    app.select_panel_area("workspace")
    tree = app.panel.current
    assert await tree.refresh()
    assert {option.key for option in tree.render(60, "#ffc300").options} == {
        "file:guide.txt",
        "file:unrelated.txt",
    }
    assert "All files Changed Explored" in "\n".join(paint(app))
    view = app.surface.panel_view
    x, y = next(
        point for point, key in view.menu_choices.items() if key == "mode:Changed"
    )
    app.panel_mouse(0, x, y)
    assert tree.render(60, "#ffc300").selected_choice == "mode:Changed"
    assert [option.key for option in tree.render(60, "#ffc300").options] == [
        "file:guide.txt"
    ]
    tree.select_option("file:guide.txt")
    await app.submission
    inspector = app.panel.current
    frame = paint(app)
    assert "after edit" in "\n".join(frame)
    surface = app.surface
    assert "▸ Directory" in frame[surface.area_directory_row]
    assert "Content Diff Activity" in "\n".join(frame)
    assert "guide.txt" in frame[-1]
    assert surface.directory_button is None
    content = next(
        point
        for point, key in surface.panel_view.menu_choices.items()
        if key == "Content"
    )
    app.panel_mouse(0, *content)
    assert "Current file contents" in "\n".join(paint(app))
    inspector.select_option("Activity")
    assert "Read · 1" in "\n".join(paint(app, height=42))
    view = app.surface.panel_view
    app.panel_mouse(0, view.content_rect.x, max(view.actions))
    assert "Read content" in app.panel.current.render(60, "").rows
    app.key("escape", "")
    assert app.panel.current is inspector
    paint(app)
    right = surface.panel_rect.x + surface.panel_rect.width
    app.panel_mouse(0, right - 4, max(surface.panel_tabs))
    assert app.panel.current is tree
    frame = paint(app)
    assert "▾ Directory" in frame[surface.area_directory_row]
    app.panel_mouse(0, right - 4, max(surface.panel_tabs))
    assert app.panel.current is inspector
    paint(app)
    app.panel_mouse(0, surface.panel_rect.x + 2, surface.area_directory_row)
    assert app.panel.current is tree
    app.key("right", "")
    assert tree.render(60, "#ffc300").selected_choice == "mode:Explored"
    assert [option.key for option in tree.render(60, "#ffc300").options] == [
        "file:guide.txt"
    ]
    assert "All Chg Expl" in "\n".join(paint(app, width=52, height=6))
    view = app.surface.panel_view
    x, y = next(
        point for point, key in view.menu_choices.items() if key == "mode:All files"
    )
    app.panel_mouse(0, x, y)
    assert tree.render(60, "#ffc300").selected_choice == "mode:All files"
    tree.choose("file:unrelated.txt")
    await app.submission
    frame = paint(app)
    assert "guide.txt" in frame[-2]
    assert "unrelated.txt" in frame[-1]
    app.panel_mouse(0, right - 2, max(surface.panel_tabs))
    assert app.panel.current is inspector
    app.key("left", "")
    assert inspector.render(60, "#ffc300").selected_choice == "Diff"


@pytest.mark.asyncio
async def test_workspace_explored_attributes_calls_and_marks_source(app, tmp_path):
    from msgflux.tui.rendering.palette import READ, SEARCH, activity_background

    app.session = type(app.session)(
        app.session.client,
        ServiceThread("thread", "root", cwd=str(tmp_path)),
        local=True,
    )
    app.reset_panel()
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "guide.txt").write_text(
        "\n".join(f"content {i}" for i in range(1, 81))
    )
    app.select_panel_area("workspace")
    tree = app.panel.current
    tree.choose("mode:Explored")
    source = ("agent:root",)
    app.event(EventRecord("run.start", NOW, {}, "run", source))

    def command(call_id, command, stdout):
        data = {"tool_name": "bash", "tool_call_id": call_id}
        app.event(
            EventRecord(
                "tool.start",
                NOW,
                {**data, "arguments": {"command": command}},
                "run",
                source,
            )
        )
        data["result"] = ShellResult(
            results=(ShellCommandResult(status="exited", returncode=0, stdout=stdout),)
        )
        app.event(EventRecord("tool.end", NOW, data, "run", source))

    command("unattributed", "echo hello", "hello")
    assert tree.render(60, "#ffc300").rows == ("No files explored this turn.",)
    command("read", "sed -n '2,3p' src/guide.txt", "content 2\ncontent 3")
    command("search", "grep -n 'content 40' src/guide.txt", "40:content 40")
    content = tree.render(60, "#ffc300")
    assert [option.key for option in content.options] == [
        "dir:src",
        "file:src/guide.txt",
    ]
    assert not content.status

    tree.choose("file:src/guide.txt")
    await app.submission
    file_tab = app.panel.current
    content = file_tab.render(60, "#ffc300")
    assert content.activity_spans == ((range(39, 40), SEARCH), (range(1, 3), READ))
    screen = paint(app, height=35)
    surface = app.surface
    frame = surface.previous
    x = surface.panel_view.content_rect.x
    read_row = next(
        y for y, row in enumerate(screen) if row[x:].startswith("content 2 ")
    )
    assert frame.bg[read_row * frame.width + x] == activity_background(READ)

    bar = surface.panel_view.scrollbar
    track = [y * frame.width + bar.x for y in range(bar.top, bar.top + bar.height)]
    for color in (READ, SEARCH):
        marker = int(color[1:], 16)
        assert any(frame.bg[i] == marker or frame.fg[i] == marker for i in track)
    file_tab.scroll = 35
    screen = paint(app, height=35)
    search_row = next(
        y for y, row in enumerate(screen) if row[x:].startswith("content 40 ")
    )
    frame = surface.previous
    assert frame.bg[search_row * frame.width + x] == activity_background(SEARCH)

    app.panel_mouse(0, surface.panel_rect.x + 2, surface.area_directory_row)
    (tmp_path / "short.txt").write_text("first\nsecond\nthird\nlast\n")
    command("head", "head -n 2 short.txt", "first\nsecond")
    command("tail", "tail -n 1 short.txt", "last")
    command("plain-search", "grep third short.txt", "third")
    tree.choose("file:short.txt")
    await app.submission
    file_tab = app.panel.current
    assert file_tab.render(60, "#ffc300").activity_spans == (
        (range(2, 3), SEARCH),
        (range(0, 2), READ),
        (range(3, 4), READ),
    )
    screen = paint(app, height=35)
    assert surface.panel_view.scrollbar is None
    line = next(y for y, row in enumerate(screen) if row[x:].startswith("third "))
    frame = surface.previous
    right_edge = surface.panel_rect.x + surface.panel_rect.width - 1
    for column in (x - 1, right_edge):
        assert frame.fg[line * frame.width + column] == int(SEARCH[1:], 16)


@pytest.mark.parametrize("numbered", [False, True])
@pytest.mark.parametrize("width", [18, 80])
def test_diff_wrap_fast_path_preserves_the_full_renderer(monkeypatch, numbered, width):
    pytest.importorskip("termflow")
    from msgflux.tui.rendering import approval_diff

    diff = (
        "--- a/demo.py\n+++ b/demo.py\n@@ -1,2 +1,5 @@\n"
        " unchanged\n-old = 1\n+new = 2\n"
        "+\n+word = '日本語 👩‍💻 é 🇧🇷'\n+" + "long_text" * 12 + "\n"
    )
    wrap = approval_diff.wrap_ansi
    slow_wrap = Mock(wraps=wrap)
    monkeypatch.setattr(approval_diff, "wrap_ansi", slow_wrap)
    actual = tuple(approval_diff._diff_rows(diff, width, numbered=numbered))
    assert any("👩‍💻" in text for (text, _), _kwargs in slow_wrap.call_args_list)
    assert not any("new" in text for (text, _), _kwargs in slow_wrap.call_args_list)

    monkeypatch.setattr(
        approval_diff,
        "_wrap_diff_line",
        lambda text, width: wrap(text, width, break_words=True),
    )
    assert actual == tuple(approval_diff._diff_rows(diff, width, numbered=numbered))


@pytest.mark.asyncio
async def test_approval_diff_keeps_rendering_across_idle_frames(app, monkeypatch):
    from msgflux.tui.builtin.approvals import ApprovalTarget, _show_diff
    from msgflux.tui.rendering import approval_diff

    ticks = count()
    monkeypatch.setattr(approval_diff, "monotonic", lambda: next(ticks) / 1000)
    monkeypatch.setattr(app.surface, "dimensions", lambda: (100, 24))
    diff = "--- /dev/null\n+++ b/demo.py\n@@ -0,0 +1,60 @@\n" + "".join(
        f"+value_{line} = {line}\n" for line in range(60)
    )
    _show_diff(app, ApprovalTarget("run", "request", "root", "write"), diff)
    tab = app.panel.current
    first_frame = paint(app)
    first_width = app.surface.panel_rect.width - 3
    assert tab.rendering
    assert any("Rendering diff" in row for row in first_frame)

    painter = asyncio.create_task(app.paint())
    try:
        async with asyncio.timeout(2):
            while tab.rendering:
                await asyncio.sleep(0.01)
        tab.scroll = 10_000
        assert any("value_59" in row for row in paint(app))
    finally:
        app.closed.set()
        await painter

    # After both widths finish, returning to the first reuses those rows.
    first_rows = tab.render(first_width, "").rows
    width = 50
    for _ in range(60):
        content = tab.render(width, "")
        if not tab.rendering:
            break
    assert tuple(content.rows) == approval_diff.approval_diff_rows(diff, width)
    before = next(ticks)
    assert tab.render(width, "").rows is content.rows
    assert tab.render(first_width, "").rows is first_rows
    assert next(ticks) == before + 1


@pytest.mark.asyncio
async def test_applied_change_card_opens_colored_diff_and_lists_restored_files(app):
    first = {
        "path": "/config.py",
        "operation": "update",
        "diff": "--- a/config.py\n+++ b/config.py\n@@ -1 +1 @@\n-old = 1\n+new = 2\n",
    }
    second = {
        "path": "/README.md",
        "operation": "create",
        "diff": "--- /dev/null\n+++ b/README.md\n@@ -0,0 +1 @@\n+# Hello\n",
    }
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "apply_patch",
                "tool_call_id": "edit",
                "workspace_change": first,
                "result": {"status": "completed"},
            },
            "run",
            ("agent:root", "tool:apply_patch"),
        )
    )
    assert any("Added 1 line · Removed 1 line" in row for row in paint(app))
    click_text(app, "Update path=config.py")
    assert app.panel.tabs[0].title == "config.py"
    assert any("old = 1" in row for row in paint(app))
    assert any("48;2;64;30;38" in row for row in app.panel.current.render(50, "").rows)

    app.snapshot(
        SnapshotRecord(
            thread_id="thread",
            messages=tuple(
                {
                    "role": "tool",
                    "tool_call_id": key,
                    "workspace_change": change,
                    "content": '{"status":"completed"}',
                }
                for key, change in (("edit", first), ("create", second))
            ),
        )
    )
    assert len(app.transcript.changes) == 2
    command = app.registry.commands["diff"]
    assert await command.handler("session", app.context) is None
    assert [tab.title for tab in app.panel.tabs] == ["config.py", "Changes"]
    paint(app)
    y = next(y for y, path in app.surface.panel_options.items() if path == "README.md")
    app.panel_mouse(0, app.surface.panel_rect.x + 3, y)
    assert any("# Hello" in row for row in paint(app))


@pytest.mark.asyncio
async def test_workspace_change_ids_are_scoped_to_runs_and_survive_snapshots(app):
    def change(old, new):
        return {
            "path": "/config.py",
            "operation": "update",
            "diff": f"--- a/config.py\n+++ b/config.py\n@@ -1 +1 @@\n-{old}\n+{new}\n",
        }

    first = change("old", "first edit")
    second = change("first edit", "second edit")

    def finish(run_id, delta):
        app.event(
            EventRecord(
                "tool.end",
                NOW,
                {
                    "tool_name": "edit",
                    "tool_call_id": "reused",
                    "workspace_change": delta,
                },
                run_id,
                ("agent:root", "tool:edit"),
            )
        )

    finish("first-run", first)
    finish("second-run", second)
    finish("second-run", second)
    assert not app.transcript.run_turns
    assert [entry.diff for entry in app.transcript.changes.values()] == [
        first["diff"],
        second["diff"],
    ]

    snapshot = SnapshotRecord(
        thread_id="thread",
        messages=tuple(
            message
            for delta in (first, second)
            for message in (
                {"role": "user", "content": "Edit config.py"},
                {
                    "role": "tool",
                    "tool_call_id": "reused",
                    "workspace_change": delta,
                },
            )
        ),
    )
    app.snapshot(snapshot)
    finish("second-run", second)
    app.snapshot(snapshot)
    assert len(app.transcript.changes) == 2
    command = app.registry.commands["diff"]
    assert await command.handler("session", app.context) is None
    rows = paint(app)
    assert any("old" in row for row in rows)
    assert any("second edit" in row for row in rows)


def test_click_bash_result_shows_stdout_and_stderr_beyond_preview(app):
    result = ShellResult(
        results=(
            ShellCommandResult(
                status="exited",
                returncode=0,
                stdout="first line\n" * 700 + "last stdout line",
                stderr="last stderr line",
            ),
        )
    )
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {"tool_name": "bash", "display_name": "Bash", "result": result},
            "run",
            ("agent:root", "tool:bash"),
        )
    )
    assert all("last stdout line" not in row for row in paint(app))
    click_text(app, "● Bash")
    original = app.panel.current
    content = app.panel.current.render(60, "")
    while original.rendering:
        content = original.render(60, "")
    assert list(content.rows[-3:]) == ["last stdout line", "stderr", "last stderr line"]
    app.key("escape", "")
    assert not app.panel
    app.registry.commands["panel"].handler("outputs", app.context)
    assert app.panel.current is original
    assert app.panel.inspecting
    app.key("escape", "")
    assert not app.panel


@pytest.mark.asyncio
async def test_output_inspector_renders_across_idle_frames_and_keeps_warm_width(
    app, monkeypatch
):
    from msgflux.tui.builtin.review import open_tool_card
    from msgflux.tui.rendering import progressive

    ticks = count()
    monkeypatch.setattr(progressive, "monotonic", lambda: next(ticks) / 1000)
    monkeypatch.setattr(app.surface, "dimensions", lambda: (100, 24))
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "bash",
                "display_name": "Bash",
                "result": ShellResult(
                    results=(
                        ShellCommandResult(
                            status="exited",
                            returncode=0,
                            stdout="x" * 3000 + "\n\x1b[31m日本語 END",
                        ),
                    )
                ),
            },
            "run",
            ("agent:root", "tool:bash"),
        )
    )
    open_tool_card(app, next(iter(app.transcript.recent_tools.values())))
    tab = app.panel.current
    frame = paint(app)
    width = app.surface.panel_rect.width - 3
    assert tab.rendering
    assert any("Rendering output" in row for row in frame)
    painter = asyncio.create_task(app.paint())
    try:
        async with asyncio.timeout(3):
            while tab.rendering:
                await asyncio.sleep(0.01)
        warm = tuple(tab.render(width, "").rows)
        assert warm[-1] == "�[31m日本語 END"
        assert warm[:3] == ("Output", "Command 1", "stdout")
        assert sum(map(len, warm[3:-1])) == 3000
        tab.render(width + 5, "")
        assert tab.rendering
        assert tuple(tab.render(width, "").rows) == warm
        assert not tab.rendering
    finally:
        app.closed.set()
        await painter


def test_inspector_follows_the_selected_operation_and_restores_live(app):
    app.select_panel_area("live")
    live = app.panel.current
    execution, exploration, changes = live.sections
    app.panel.focus_section(changes)
    source = ("agent:root",)
    app.event(EventRecord("run.start", NOW, {}, "run", source))
    first = {
        "tool_name": "bash",
        "tool_call_id": "first",
        "arguments": {"command": "pytest -q"},
    }
    other = {**first, "tool_call_id": "other", "arguments": {"command": "pytest -v"}}
    app.event(EventRecord("tool.start", NOW, first, "run", source))
    app.event(EventRecord("tool.start", NOW, other, "run", source))
    paint(app, height=42)
    viewport = app.surface.panel_view_for(execution.tab.key)
    app.panel_mouse(0, viewport.rect.x + 5, min(viewport.actions))
    assert app.panel.inspecting
    assert "pytest -q" in "\n".join(app.panel.current.render(60, "").rows)
    app.event(
        EventRecord(
            "tool.end", NOW, {**other, "result": "Unrelated output"}, "run", source
        )
    )
    assert "Unrelated output" not in app.panel.current.render(60, "").rows
    app.event(
        EventRecord(
            "tool.end", NOW, {**first, "result": "Selected output"}, "run", source
        )
    )
    assert "Selected output" in app.panel.current.render(60, "").rows
    app.key("escape", "")
    assert app.panel.current is live
    assert app.panel.focused_section is changes
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "read",
                "tool_call_id": "read",
                "arguments": {"path": "guide.txt"},
                "result": "Guide excerpt",
            },
            "run",
            source,
        )
    )
    paint(app, height=42)
    viewport = app.surface.panel_view_for(exploration.tab.key)
    app.panel_mouse(0, viewport.rect.x + 5, min(viewport.actions))
    assert "Guide excerpt" in app.panel.current.render(60, "").rows


@pytest.mark.asyncio
async def test_git_diff_shows_all_sources_and_refreshes_the_selected_file(
    app, tmp_path, monkeypatch
):
    import msgspec

    from msgflux.tui.builtin import review

    git = which("git")
    if git is None:
        pytest.skip("Git is required")

    def execute(*args):
        run(  # noqa: S603 - fixed test commands in a temporary repository
            [git, "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    execute("init", "-q")
    (tmp_path / ".gitignore").write_text("ignored.txt\n")
    (tmp_path / "staged.txt").write_text("old staged\n")
    (tmp_path / "working.txt").write_text("old working\n")
    execute("add", ".")
    execute(
        "-c",
        "user.name=MFX",
        "-c",
        "user.email=mfx@example.com",
        "commit",
        "-qm",
        "Initial",
    )
    (tmp_path / "staged.txt").write_text("new staged\n")
    execute("add", "staged.txt")
    (tmp_path / "working.txt").write_text("new working\n")
    (tmp_path / "untracked file.txt").write_text("untracked\n")
    (tmp_path / "ignored.txt").write_text("ignored\n")
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    app.session.thread = msgspec.structs.replace(app.session.thread, cwd=str(subdir))
    app.session.local = True
    app.live_diff = review.LiveDiff(app.session, app.transcript)
    app.snapshot(SnapshotRecord("thread"))
    now = 0
    monkeypatch.setattr(review, "monotonic", lambda: now)
    command = app.registry.commands["diff"]
    await command.handler("", app.context)
    tab = app.panel.current
    content = tab.render(70, "#ffc300")
    assert [item.label for item in content.options] == [
        "All files",
        "staged.txt",
        "untracked file.txt",
        "working.txt",
    ]
    assert all(
        any(fragment in row for row in content.rows)
        for fragment in ("new staged", "new working", "untracked")
    )
    assert all("ignored" not in row for row in content.rows)
    paint(app)
    y = next(
        y for y, path in app.surface.panel_options.items() if path == "working.txt"
    )
    app.panel_mouse(0, app.surface.panel_rect.x + 3, y)
    (tmp_path / "working.txt").write_text("more recent\n")
    assert not await tab.refresh()
    now = 4
    assert await tab.refresh()
    content = tab.render(70, "#ffc300")
    assert content.selected_option == "working.txt"
    assert any("more recent" in row for row in content.rows)
    assert not any("new staged" in row for row in content.rows)

    app.auto_open_live = False
    (tmp_path / "zz_examples").mkdir()
    (tmp_path / "zz_examples/hello_world.py").write_text("print('Hello, world!')\n")
    app.event(EventRecord("run.end", NOW, {}, "run", ("agent:root",)))
    await app.live_diff.poll(app)
    content = tab.render(70, "#ffc300")
    assert content.selected_option == "zz_examples/hello_world.py"
    assert any("Hello, world!" in row for row in content.rows)
    paint(app, height=14)
    assert "zz_examples/hello_world.py" in app.surface.panel_options.values()

    await command.handler("", app.context)
    assert not app.panel


@pytest.mark.asyncio
async def test_live_opens_for_activity_and_settings_disable_it(app, tmp_path):
    from msgflux.tui.config import load_config

    app.mfx_config = tmp_path / "mfx.toml"
    app.mfx_config.write_text("auto_open_diff = true\n")
    app.snapshot(SnapshotRecord("thread"))

    def edit(path, call):
        app.event(
            EventRecord(
                "tool.end",
                NOW,
                {
                    "tool_name": "apply_patch",
                    "tool_call_id": call,
                    "workspace_change": {
                        "path": path,
                        "operation": "create",
                        "diff": "@@ -0,0 +1 @@\n+new",
                    },
                    "result": {"status": "completed"},
                },
                "run",
                ("agent:root", "tool:apply_patch"),
            )
        )

    app.event(EventRecord("run.start", NOW, {}, "run", ("agent:root",)))
    assert app.panel.area == "live"
    assert app.panel
    assert not app.panel.focused
    edit("/first.py", "first")
    await app.live_diff.poll(app)
    changes = app.panel.current.sections[-1].tab
    assert changes.render(60, "").selected_option == "first.py"
    assert not app.panel.focused
    changes.select_option("first.py")
    edit("/second.py", "second")
    await app.live_diff.poll(app)
    assert changes.render(60, "").selected_option == "first.py"
    changes.select_option("follow-latest")
    assert changes.render(60, "").selected_option == "second.py"
    toggle = app.registry.commands["panel"].handler
    toggle("", app.context)
    edit("/third.py", "third")
    await app.live_diff.poll(app)
    assert not app.panel
    app.event(EventRecord("run.start", NOW, {}, "new-run", ("agent:root",)))
    edit("/fourth.py", "fourth")
    await app.live_diff.poll(app)
    assert changes.render(60, "").selected_option == "fourth.py"
    toggle("", app.context)
    app.select_panel_area("workspace")
    app.event(EventRecord("run.start", NOW, {}, "workspace-run", ("agent:root",)))
    edit("/workspace.py", "workspace")
    await app.live_diff.poll(app)
    assert app.panel.area == "workspace"
    toggle("", app.context)
    app.event(EventRecord("run.start", NOW, {}, "following-run", ("agent:root",)))
    assert app.panel.area == "live"
    assert app.panel
    toggle("", app.context)

    app.registry.commands["config"].handler("", app.context)
    label, value = app.picker.matches[-1]
    assert "Auto-open Live" in label
    await app.picker.handler(value)
    app.close_picker()
    assert not load_config(app.mfx_config).auto_open_live
    app.event(EventRecord("run.start", NOW, {}, "disabled-run", ("agent:root",)))
    edit("/fifth.py", "fifth")
    await app.live_diff.poll(app)
    assert not app.panel


def test_live_auto_open_migrates_legacy_preference_and_defaults_on(tmp_path):
    from msgflux.tui.config import load_config

    config = tmp_path / "mfx.toml"
    config.write_text("")
    assert load_config(config).auto_open_live
    config.write_text("auto_open_diff = false\n")
    assert not load_config(config).auto_open_live


@pytest.mark.asyncio
async def test_live_diff_baselines_git_before_detecting_shell_changes(app, monkeypatch):
    from msgflux.tui.activity import WorkspaceChange
    from msgflux.tui.builtin import review

    app.snapshot(SnapshotRecord("thread"))
    app.live_diff.review.cwd = "/workspace"
    original = WorkspaceChange.from_data(
        {"path": "existing.txt", "operation": "create", "diff": "@@ -0,0 +1 @@\n+old"}
    )
    updated = WorkspaceChange.from_data(
        {"path": "script.txt", "operation": "create", "diff": "@@ -0,0 +1 @@\n+new"}
    )
    reads = iter([(original,), (original, updated)])
    monkeypatch.setattr(review, "read_workspace_diff", lambda cwd: next(reads))
    await app.live_diff.poll(app)
    assert not app.panel
    app.event(EventRecord("run.end", NOW, {}, "run", ("agent:root",)))
    await app.live_diff.poll(app)
    assert app.panel.area == "live"
    assert (
        app.panel.current.sections[-1].tab.render(60, "").selected_option
        == "script.txt"
    )


@pytest.mark.asyncio
async def test_panel_groups_content_and_live_edits_respect_the_selected_area(
    app, tmp_path
):
    from msgflux.tui.panels import PanelContent, PanelTab

    path = tmp_path / "guide.txt"
    path.write_text("Guide")
    app.snapshot(SnapshotRecord("thread"))
    panel = app.registry.commands["panel"]
    panel.handler("", app.context)
    assert app.panel.display_area == "live"
    assert [area.key for area in app.panel.header_areas] == ["live", "workspace"]
    panel.handler("changes", app.context)
    assert app.panel.current.key == app.live_diff.key
    await app.open_panel(app.panel_opener(path.as_uri()), path.as_uri())
    assert app.panel.area == "files"
    app.panel.current.scroll = 20

    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {
                "tool_name": "apply_patch",
                "tool_call_id": "create",
                "workspace_change": {
                    "path": "/edited.txt",
                    "operation": "create",
                    "diff": "@@ -0,0 +1 @@\n+updated",
                },
            },
            "run",
            ("agent:root", "tool:apply_patch"),
        )
    )
    await app.live_diff.poll(app)
    assert app.panel.current.key == path.as_uri()
    assert app.panel.current.scroll == 20

    app.key("tab", "\t")
    assert app.panel.area == "live"
    panel.handler("changes", app.context)
    await app.live_diff.poll(app)
    assert app.panel.area == "changes"
    assert app.panel.current.render(60, "#ffc300").selected_option == "edited.txt"
    app.key("tab", "\t")
    assert app.panel.area == "live"
    app.panel.open(
        PanelTab(
            "tool-result", "Bash", lambda *_: PanelContent(("Output",)), area="outputs"
        )
    )
    paint(app)
    assert app.registry.panel_areas["outputs"] in app.surface.panel_header.values()
    assert [app.panel.tabs[index].key for index in app.surface.panel_tabs.values()] == [
        "tool-result"
    ]
    app.key("backtab", "")
    assert app.panel.area == "workspace"
    panel.handler("files", app.context)
    assert app.panel.current.key == path.as_uri()
    assert app.panel.current.scroll == 20

    app.key("ctrl-p", "")
    await app.submission
    assert not app.panel
    app.key("ctrl-p", "")
    await app.submission
    assert app.panel.current.key == path.as_uri()
    paint(app)
    close = next(
        x for x, action in app.surface.panel_header.items() if action == "close"
    )
    app.panel_mouse(0, close, 0)
    assert not app.panel
    panel.handler("outputs", app.context)
    assert app.panel.current.key == "tool-result"
