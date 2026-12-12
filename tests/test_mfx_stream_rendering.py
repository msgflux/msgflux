"""Wrapping and caching behavior for the MFX transcript."""

import asyncio
from io import StringIO
from itertools import count
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.mark.parametrize("width", [0, 1, 8, 80])
def test_plain_rows_match_ansi_wrapping(width):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from termflow.ansi.utils import wrap_ansi

    from msgflux.tui.rendering.markdown import safe
    from msgflux.tui.rendering.surface import _plain_rows

    for text in (
        "",
        "\n",
        "\n\n",
        "abc def\n\tvalue\n\n",
        "ends in whitespace  ",
        "coração e ação " * 100,
        "abcdefgh\n\nabcdefghijk\n",
        "".join(map(chr, range(160, 256))),
        "a long ASCII line " * 12,
        "日本語 👩‍💻 e\u0301 🇧🇷\n",
        "a\x1b\x00\r\nb",
    ):
        assert _plain_rows(text, width) == wrap_ansi(
            safe(text).expandtabs(), width, break_words=True
        )


@pytest.mark.parametrize("kind", ["message", "tool", "change"])
def test_transcript_reuses_rows_when_returning_to_a_width(kind):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.activity import WorkspaceChange
    from msgflux.tui.rendering.surface import _change_rows, _message_rows, _tool_rows
    from msgflux.tui.transcript import Transcript

    capacity = Transcript().messages.maxlen
    match kind:
        case "tool":
            renderer = _tool_rows
            entries = [
                ("Read", (f"path=example-{i}.py",), "Result", "Done")
                for i in range(capacity)
            ]
        case "change":
            renderer = _change_rows
            entries = [
                (WorkspaceChange(f"example-{i}.py", "update", "", 1, 1), "Done")
                for i in range(capacity)
            ]
        case _:
            renderer = _message_rows
            entries = [("user", f"Resize example {i}") for i in range(capacity)]

    def render(width):
        return [renderer(*entry, width, "#ffc300") for entry in entries]

    expected = render(100)
    render(80)
    before = renderer.cache_info()
    assert render(100) == expected
    after = renderer.cache_info()
    assert after.hits - before.hits == capacity
    assert after.misses == before.misses


@pytest.mark.parametrize("width", [1, 4, 12])
def test_streaming_rows_match_plain_word_wrapping(width):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.rendering.surface import _plain_rows, _streaming_rows

    text = "A\t界\n\nemoji 🌋\ne\u0301\t\x1b\x00\n"
    for end in range(len(text) + 1):
        part = text[:end]
        assert _streaming_rows(part, width) == (*_plain_rows(part, width), "")


def test_older_pages_preserve_live_turns_and_keep_changes_in_order():
    from msgflux.runtime.service.records import EventRecord, SnapshotRecord
    from msgflux.tui.transcript import Transcript

    def saved(label):
        return (
            {"role": "user", "content": f"Prompt {label}"},
            {
                "role": "tool",
                "tool_call_id": "reused",
                "workspace_change": {
                    "path": f"{label}.py",
                    "operation": "update",
                    "diff": f"+{label}",
                },
            },
            {"role": "assistant", "content": f"Answer {label}"},
        )

    transcript = Transcript()
    transcript.snapshot(
        SnapshotRecord("thread", messages=saved("recent"), at_item_id="cursor")
    )
    live = transcript.add("user", "Live prompt")
    transcript.bind_run("run", live.turn)
    source = ("agent:root",)
    transcript.event(EventRecord("message.delta", "", {"delta": "Live"}, "run", source))
    transcript.prepend_history(saved("older"))
    transcript.prepend_history(saved("oldest"))
    assert transcript.run_turns["run"] == live.turn
    assert [
        entry.text for entry in transcript.visible_messages() if entry.role == "user"
    ] == ["Prompt oldest", "Prompt older", "Prompt recent", "Live prompt"]
    assert [
        entry.text for entry in transcript.visible_messages() if entry.role == "fold"
    ] == [
        "▾ Turn 1 · 2 events",
        "▾ Turn 2 · 2 events",
        "▾ Turn 3 · 2 events",
        "▾ Turn 4 · 1 event",
    ]
    assert [change.path for change in transcript.changes.values()] == [
        "oldest.py",
        "older.py",
        "recent.py",
    ]
    transcript.event(
        EventRecord("message.end", "", {"content": "Live answer"}, "run", source)
    )
    assert transcript.latest_answer() == "Live answer"

    transcript.clear(preserve_changes=True)
    transcript.prepend_history(saved("archived"))
    assert not transcript.messages
    assert len(transcript.changes) == 4


@pytest.mark.asyncio
async def test_resume_backfills_history_without_moving_the_scroll_anchor(monkeypatch):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.runtime.service.records import ServiceThread, SnapshotRecord
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering import surface

    ticks = count()
    monkeypatch.setattr(surface, "monotonic", lambda: next(ticks) / 100)
    message_rows = Mock(wraps=surface._message_rows)
    monkeypatch.setattr(surface, "_message_rows", message_rows)
    terminal = surface.Surface(StringIO(), "#ffc300")
    monkeypatch.setattr(terminal, "dimensions", lambda: (100, 14))
    thread = ServiceThread("thread", "root")
    app = App(TerminalSession(AsyncMock(), thread), terminal)
    app.snapshot(
        SnapshotRecord(
            "thread",
            messages=tuple(
                {"role": "assistant", "content": f"Saved answer {i:02d}"}
                for i in range(24)
            ),
        )
    )

    def visible_rows():
        rect = terminal.history_rect
        return tuple(
            terminal.previous.row_text(y) for y in range(rect.y, rect.y + rect.height)
        )

    def paint():
        terminal.paint(
            app.transcript, app.draft, thread, "Ready", terminal.dimensions()
        )
        return visible_rows()

    assert any("Saved answer 23" in line for line in paint())
    assert terminal.history_pending
    assert not any(
        "Saved answer 00" in call.args for call in message_rows.call_args_list
    )

    terminal.scroll = 4
    scrolled = paint()
    assert terminal.history_pending
    painter = asyncio.create_task(app.paint())
    try:
        async with asyncio.timeout(2):
            while terminal.history_pending:
                await asyncio.sleep(0.01)
        assert terminal.scroll == 4
        assert visible_rows() == scrolled
        terminal.scroll = 999
        assert any("Saved answer 00" in line for line in paint())
    finally:
        app.closed.set()
        await painter


@pytest.mark.asyncio
async def test_resume_prefers_live_content_and_restarts_on_thread_switch(monkeypatch):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.runtime.service.records import (
        EventRecord,
        ServiceThread,
        SnapshotRecord,
    )
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering import surface

    ticks = count()
    monkeypatch.setattr(surface, "monotonic", lambda: next(ticks) / 100)
    terminal = surface.Surface(StringIO(), "#ffc300")
    thread = ServiceThread("thread", "root")
    client = AsyncMock()
    client.open_thread.return_value = ServiceThread("other", "root")
    app = App(TerminalSession(client, thread), terminal)

    def saved(thread_id, label):
        return SnapshotRecord(
            thread_id,
            messages=tuple(
                {"role": "assistant", "content": f"{label} {i:02d}"} for i in range(24)
            ),
        )

    def paint(width):
        terminal.paint(
            app.transcript, app.draft, app.session.thread, "Ready", (width, 14)
        )
        return "\n".join(terminal.previous.row_text(y) for y in range(14))

    app.snapshot(saved("thread", "First thread"))
    assert "First thread 23" in paint(100)
    assert terminal.history_pending
    app.event(
        EventRecord(
            "message.delta", "", {"delta": "Live answer"}, "run", ("agent:root",)
        )
    )
    assert "Live answer" in paint(80)
    assert terminal.history_pending

    await app.open_thread(thread_id="other")
    assert "First thread" not in paint(80)
    app.snapshot(saved("other", "Second thread"))
    frame = paint(80)
    assert "Second thread 23" in frame
    assert "First thread" not in frame
    assert "Live answer" not in frame
    assert terminal.history_pending
