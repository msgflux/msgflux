"""Nested live subagent activity and local display preferences."""

from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from msgflux.runtime.service.records import EventRecord, ServiceThread, SnapshotRecord
from msgflux.tui.config import load_config, save_subagent_display
from msgflux.tui.transcript import Transcript

ROOT = ("agent:root",)
CHILD = (*ROOT, "tool:agent", "agent:reviewer")
GRANDCHILD = (*CHILD, "tool:agent", "agent:check")
NOW = "2026-12-04T22:00:00Z"


def test_saving_subagent_preferences_preserves_other_toml(tmp_path: Path):
    config = tmp_path / "mfx.toml"
    config.write_text('# keep this\naccent = "#abcdef"\n')
    save_subagent_display(config, "hidden")
    assert load_config(config).subagents == "hidden"
    assert load_config(config).accent == "#abcdef"
    assert config.read_text().startswith("# keep this\n")
    save_subagent_display(config, "expanded")
    assert load_config(config).subagents == "expanded"


def test_nested_subagents_have_separate_tools_and_restore_live_parents():
    transcript = Transcript()
    transcript.event(EventRecord("run.start", NOW, {}, "root", ROOT))
    for run_id, parent, path in (
        ("first", "root", CHILD),
        ("second", "root", CHILD),
        ("nested", "first", GRANDCHILD),
    ):
        transcript.event(
            EventRecord(
                "run.start",
                NOW,
                {"root_run_id": "root", "parent_run_id": parent},
                run_id,
                path,
            )
        )
        tool = {"tool_name": "read", "tool_call_id": "same-id"}
        transcript.event(
            EventRecord("tool.start", NOW, tool, run_id, (*path, "tool:read"))
        )
        transcript.event(
            EventRecord(
                "tool.end",
                NOW,
                {**tool, "result": run_id},
                run_id,
                (*path, "tool:read"),
            )
        )
    first, second = transcript.visible_messages()
    assert first.run_id == "first" and second.run_id == "second"
    first_tool, child = first.entries
    assert first_tool.text == "first"
    assert second.entries[0].text == "second"
    assert child.entries[0].text == "nested"
    assert all(card.tool_count == 1 for card in (first, second, child))
    transcript.event(
        EventRecord("run.end", "2026-12-04T22:00:08Z", {}, "second", CHILD)
    )
    assert "8.0s" in second.title("collapsed")
    transcript.toggle_subagent("first")

    transcript.snapshot(
        SnapshotRecord(
            "thread",
            active_runs=(
                {"run_id": "root", "source_path": ROOT},
                {
                    "run_id": "nested",
                    "source_path": GRANDCHILD,
                    "parent_run_id": "first",
                    "root_run_id": "root",
                },
                {
                    "run_id": "first",
                    "source_path": CHILD,
                    "parent_run_id": "root",
                    "root_run_id": "root",
                },
            ),
            running_tools=(
                {
                    "run_id": "nested",
                    "source_path": (*GRANDCHILD, "tool:read"),
                    "tool_call_id": "next",
                    "tool_name": "read",
                },
            ),
        )
    )
    (restored,) = transcript.visible_messages()
    assert restored.expanded_in("collapsed")
    assert restored.entries[0].run_id == "nested"
    assert restored.entries[0].entries[0].status == "Running"
    transcript.subagent_display = "hidden"
    assert list(transcript.visible_messages()) == []


@pytest.mark.asyncio
async def test_subagent_card_and_tool_result_expand_with_clicks():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering.surface import Surface

    thread = ServiceThread("thread", "root")
    surface = Surface(StringIO(), "#ffc300")
    app = App(TerminalSession(AsyncMock(), thread), surface)
    app.event(EventRecord("run.start", NOW, {"parent_run_id": "root"}, "child", CHILD))
    app.event(
        EventRecord(
            "tool.end",
            NOW,
            {"tool_name": "read", "result": "file contents"},
            "child",
            (*CHILD, "tool:read"),
        )
    )

    def paint():
        surface.paint(
            app.transcript, app.draft, thread, "Running", (80, 18), panel=app.panel
        )
        return [surface.previous.row_text(y) for y in range(18)]

    rows = paint()
    assert not any("↳ read" in row for row in rows)
    card_y, card_row = next((y, row) for y, row in enumerate(rows) if "reviewer" in row)
    app.click(card_row.index("reviewer"), card_y)
    rows = paint()
    tool_y, tool_row = next((y, row) for y, row in enumerate(rows) if "↳ read" in row)
    assert "│" in tool_row
    app.click(tool_row.index("read"), tool_y)
    assert any("file contents" in row for row in paint())


def test_background_task_updates_one_line_and_yields_to_its_subagent_card():
    transcript = Transcript()
    transcript.event(
        EventRecord(
            "task.start",
            NOW,
            {"task_id": "job", "tool_name": "agent", "status": "queued"},
            "root",
            ROOT,
        )
    )
    transcript.event(
        EventRecord(
            "task.update",
            NOW,
            {
                "task_id": "job",
                "tool_name": "agent",
                "status": "running",
                "progress": {"message": "Reading files"},
            },
            "root",
            ROOT,
        )
    )
    assert [message.text for message in transcript.visible_messages()] == [
        "agent · running · Reading files",
    ]
    transcript.event(
        EventRecord("run.start", NOW, {"parent_run_id": "root"}, "job", CHILD)
    )
    transcript.event(
        EventRecord(
            "task.end", NOW, {"task_id": "job", "status": "completed"}, "root", ROOT
        )
    )
    (card,) = transcript.visible_messages()
    assert card.role == "subagent"


@pytest.mark.asyncio
async def test_config_applies_display_mode_and_saves_to_selected_file(tmp_path):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession

    path = tmp_path / "picked.toml"
    app = App(
        TerminalSession(AsyncMock(), ServiceThread("thread", "root")),
        None,
        mfx_config=path,
    )
    app.event(EventRecord("run.start", NOW, {"parent_run_id": "root"}, "child", CHILD))
    app.draft.text = "/config"
    app.send_draft()
    await app.submission
    app.key("down", "")
    app.key("down", "")
    app.key("enter", "")
    await app.submission
    assert load_config(path).subagents == "hidden"
    assert all(item.role != "subagent" for item in app.transcript.visible_messages())


def test_background_agent_can_have_lineage_with_only_one_agent_in_source_path():
    transcript = Transcript()
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            active_runs=(
                {"run_id": "root", "source_path": ROOT},
                {
                    "run_id": "worker",
                    "root_run_id": "root",
                    "parent_run_id": "root",
                    "source_path": ("background:agent", "agent:reviewer"),
                },
            ),
        )
    )
    assert transcript.active_run_id == "root"
    (card,) = transcript.visible_messages()
    assert card.name == "reviewer" and card.parent_id == "root"

    path = ("agent:reviewer",)
    transcript.event(
        EventRecord("commentary.delta", NOW, {"delta": "Checking"}, "worker", path)
    )
    transcript.event(
        EventRecord(
            "message.end",
            NOW,
            {"content": "Checking", "phase": "commentary"},
            "worker",
            path,
        )
    )
    assert [item.text for item in card.entries] == ["Checking"]
    transcript.event(
        EventRecord(
            "model.response", NOW, {"usage": {"input_tokens": 30}}, "worker", path
        )
    )
    assert transcript.context_usage is None
    assert transcript.reported_usage.input_tokens == 30


@pytest.mark.asyncio
async def test_approval_notice_opens_above_prompt_with_diff_and_can_be_deferred():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.runtime.service.records import ApprovalReview
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.builtin.approvals import ApprovalPicker
    from msgflux.tui.rendering.surface import Surface

    thread = ServiceThread("thread", "root")
    surface = Surface(StringIO(), "#ffc300")
    client = AsyncMock()
    diff = "--- a/review.py\n+++ b/review.py\n@@ -1 +1 @@\n-return 1\n+return 2\n"
    client.approval_reviews.return_value = (
        ApprovalReview("request", "tool-call", "apply_patch", "pending", 1, 1234, diff),
    )
    client.decide_approval.return_value = ApprovalReview(
        "request", "tool-call", "apply_patch", "approved", 2, 1234, diff
    )
    app = App(TerminalSession(client, thread), surface)
    app.draft.text = "Keep my draft"
    event = EventRecord(
        "tool.approval_required",
        NOW,
        {"request_id": "request", "tool_name": "apply_patch"},
        "worker",
        CHILD,
    )
    app.event(event)
    assert isinstance(app.picker, ApprovalPicker)
    await app.submission
    assert app.picker.selected[0] == "Approve"
    assert app.panel.current.title == "Approval diff"
    surface.paint(
        app.transcript,
        app.draft,
        thread,
        "Running",
        (80, 20),
        picker=app.picker,
        panel=app.panel,
    )
    rows = [surface.previous.row_text(y) for y in range(20)]
    assert any("reviewer · apply_patch" in row for row in rows)
    assert surface.approval_rect.x + surface.approval_rect.width <= surface.panel_rect.x
    prompt_row = next(y for y, row in enumerate(rows) if "Keep my draft" in row)
    assert surface.approval_rect.y + surface.approval_rect.height == prompt_row - 1
    assert any("+ return 2" in row for row in rows)
    assert any("- return 1" in row for row in rows)
    assert 0x183721 in surface.previous.bg
    assert 0x401E26 in surface.previous.bg
    y = next(iter(surface.picker_rows))
    app.click(surface.panel_rect.x + 1, y)
    assert app.submission is None

    app.key("escape", "")
    assert app.picker is None
    assert not app.panel
    assert app.draft.text == "Keep my draft"
    app.event(event)
    assert app.picker is None
    assert "request" in app.approvals.requests
    app.draft.text = "/approvals"
    app.send_draft()
    await app.submission
    assert isinstance(app.picker, ApprovalPicker)
    assert app.picker.selected[0].startswith("Review reviewer")
    app.key("enter", "")
    await app.submission
    assert app.panel
    app.key("enter", "")
    await app.submission
    assert not app.panel
    assert app.picker is None
    client.resume_checkpoint.assert_awaited_once_with("thread", "worker")


@pytest.mark.asyncio
async def test_approvals_offers_explicit_recovery_without_pending_requests():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.runtime.service.records import RunResult
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession

    thread = ServiceThread("thread", "root")
    client = AsyncMock()
    client.thread_result.return_value = RunResult("thread", "run", "paused")
    app = App(TerminalSession(client, thread), None)
    app.draft.text = "/approvals"
    app.send_draft()
    await app.submission
    assert app.picker.selected == ("Continue run", True)
    client.resume_checkpoint.assert_not_awaited()

    app.key("enter", "")
    await app.submission
    client.resume_checkpoint.assert_awaited_once_with("thread", "run")


@pytest.mark.parametrize("status", ["failed", "paused", "approval", "idle"])
@pytest.mark.asyncio
async def test_continue_prompt_recovers_only_when_required(status):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.runtime.service import ServiceRecoveryRequiredError
    from msgflux.runtime.service.records import AdmissionReceipt, RunResult
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.builtin.approvals import ApprovalTarget

    client = AsyncMock()
    app = App(TerminalSession(client, ServiceThread("thread", "root")), None)
    app.ready = True
    app.surface = SimpleNamespace(scroll=0)
    if status == "idle":
        client.prompt.return_value = AdmissionReceipt(
            "thread", "request", "new-run", "accepted"
        )
    else:
        client.prompt.side_effect = ServiceRecoveryRequiredError("Recovery required")
        client.thread_result.return_value = RunResult(
            "thread", "saved-run", "paused" if status == "approval" else status
        )
        if status == "approval":
            app.approvals.requests["request"] = ApprovalTarget(
                "child-run", "request", "child", "edit", nested=True
            )

    app.draft.text = "continue"
    app.send_draft()
    await app.submission

    client.prompt.assert_awaited_once()
    if status == "idle":
        client.thread_result.assert_not_awaited()
        client.resume_checkpoint.assert_not_awaited()
        assert [entry.text for entry in app.transcript.messages] == ["continue"]
        assert app.draft.text == ""
    elif status == "approval":
        client.resume_checkpoint.assert_not_awaited()
        assert "/approvals" in app.notice
        assert app.draft.text == "continue"
        assert not app.transcript.messages
    else:
        client.resume_checkpoint.assert_awaited_once_with("thread", "saved-run")
        assert app.draft.text == ""
        assert not app.transcript.messages


@pytest.mark.asyncio
async def test_approval_batch_waits_for_all_decisions_then_resumes_once():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgspec.structs import replace

    from msgflux.runtime.service.records import ApprovalReview
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession

    thread = ServiceThread("thread", "root")
    client = AsyncMock()
    first = ApprovalReview("first", "call-1", "read", "pending", 1, 1234)
    second = ApprovalReview("second", "call-2", "edit", "pending", 1, 1234)
    first_decided = replace(first, status="approved", revision=2)
    second_decided = replace(second, status="denied", revision=2)
    client.approval_reviews.side_effect = [(first, second), (first_decided, second)]
    client.decide_approval.side_effect = [first_decided, second_decided]
    app = App(TerminalSession(client, thread), None)
    app.event(
        EventRecord(
            "tool.approval_required",
            NOW,
            {"request_id": "first", "tool_name": "read"},
            "run",
            ROOT,
        )
    )
    await app.submission

    app.key("enter", "")
    await app.submission
    client.resume_checkpoint.assert_not_awaited()
    assert app.picker.title.endswith("edit")
    app.key("down", "")
    app.key("down", "")
    app.key("enter", "")
    await app.submission
    client.resume_checkpoint.assert_awaited_once_with("thread", "run")


@pytest.mark.asyncio
async def test_external_approval_resolution_closes_only_its_preview_and_redraws():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")

    from msgflux.runtime.service.records import ApprovalReview
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.panels import PanelContent, PanelTab
    from msgflux.tui.rendering.surface import Surface

    terminal = StringIO()
    surface = Surface(terminal, "#ffc300")
    thread = ServiceThread("thread", "root")
    client = AsyncMock()
    diff = "--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-print(1)\n+print(2)\n"
    client.approval_reviews.return_value = (
        ApprovalReview("request", "call", "apply_patch", "pending", 1, 1234, diff),
    )
    app = App(TerminalSession(client, thread), surface)
    app.panel.open(
        PanelTab(
            "file:///demo.py", "Source", lambda *_: PanelContent(("Existing tab",))
        )
    )
    app.event(
        EventRecord(
            "tool.approval_required",
            NOW,
            {"request_id": "request", "tool_name": "apply_patch"},
            "run",
            ROOT,
        )
    )
    await app.submission
    surface.paint(
        app.transcript,
        app.draft,
        thread,
        "Ready",
        (100, 22),
        picker=app.picker,
        panel=app.panel,
    )
    assert app.panel.current.title == "Approval diff"

    app.approvals.continuation_presented.add("run")
    app.event(
        EventRecord(
            "tool.approval_resolved",
            NOW,
            {"request_id": "request", "status": "approved"},
            "run",
            ROOT,
        )
    )
    assert app.picker is None
    assert [tab.title for tab in app.panel.tabs] == ["Source"]
    assert app.panel.display_area == "files"
    assert app.panel.current.title == "Source"
    assert surface.previous is None
    start = len(terminal.getvalue())
    surface.paint(
        app.transcript, app.draft, thread, "Ready", (100, 22), panel=app.panel
    )
    repaint = terminal.getvalue()[start:]
    assert "\x1b[2J" in repaint
    assert "Approval diff" not in repaint
    assert "Existing tab" in repaint
