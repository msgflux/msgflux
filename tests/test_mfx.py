"""Regression coverage for mfx's service-facing state."""

from unittest.mock import AsyncMock

import httpx2
import pytest

from msgflux.runtime.service.records import (
    AdmissionReceipt,
    EventRecord,
    ServiceThread,
    SnapshotRecord,
)
from msgflux.tui.backend import TerminalSession
from msgflux.tui.transcript import Transcript


def test_snapshot_replaces_live_preview_and_final_message_appears_once():
    transcript = Transcript()
    source = ("main",)
    transcript.event(
        EventRecord("message.delta", "", {"delta": "stale"}, "run", source)
    )
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=({"role": "user", "content": "Question"},),
            active_runs=(
                {
                    "run_id": "run",
                    "source_path": source,
                    "streaming_message": "First",
                },
            ),
        )
    )
    transcript.event(
        EventRecord("message.delta", "", {"delta": " second"}, "run", source)
    )
    assert [(item.role, item.text) for item in transcript.visible_messages()][-1] == (
        "streaming",
        "First second",
    )

    transcript.event(
        EventRecord("message.end", "", {"content": "First second"}, "run", source)
    )
    transcript.event(EventRecord("run.end", "", {}, "run", source))
    assert [(item.role, item.text) for item in transcript.messages] == [
        ("user", "Question"),
        ("assistant", "First second"),
    ]
    assert not transcript.streaming


def test_snapshot_stream_reclassifies_text_and_keeps_the_next_message():
    transcript = Transcript()
    source = ("agent:main",)
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=({"role": "user", "content": "Question"},),
            active_runs=(
                {
                    "run_id": "run",
                    "source_path": source,
                    "message_id": "first",
                    "streaming_message": "Checking",
                },
            ),
        )
    )
    for kind, data in (
        ("message.delta", {"message_id": "first", "delta": " files"}),
        ("message.delta", {"message_id": "second", "delta": "Found it"}),
        ("message.end", {"message_id": "first", "phase": "commentary"}),
    ):
        transcript.event(EventRecord(kind, "", data, "run", source))
    assert [(item.role, item.text) for item in transcript.visible_messages()][-2:] == [
        ("commentary", "Checking files"),
        ("streaming", "Found it"),
    ]
    assert transcript.latest_answer() == ""

    transcript.event(
        EventRecord("message.end", "", {"message_id": "second"}, "run", source)
    )
    assert transcript.latest_answer() == "Found it"
    assert not transcript.streaming


def test_interrupted_message_keeps_visible_text_without_settling_an_answer():
    transcript = Transcript()
    source = ("agent:main",)
    transcript.event(
        EventRecord(
            "message.delta",
            "",
            {"message_id": "first", "delta": "Partial text"},
            "run",
            source,
        )
    )
    transcript.event(EventRecord("run.interrupted", "", {}, "run", source))
    assert [item.text for item in transcript.visible_messages()] == [
        "Partial text",
        "⏸ Run interrupted",
    ]
    assert not transcript.run_status
    assert transcript.latest_answer() == ""
    assert not transcript.streaming


def test_snapshot_prefers_saved_message_with_matching_live_id():
    transcript = Transcript()
    source = ("agent:main",)
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=({"role": "assistant", "content": "Saved", "message_id": "same"},),
            active_runs=(
                {
                    "run_id": "run",
                    "source_path": source,
                    "message_id": "same",
                    "streaming_message": "Partial",
                },
            ),
        )
    )
    for kind, data in (
        ("message.delta", {"message_id": "same", "delta": " update"}),
        ("message.end", {"message_id": "same", "content": "Saved"}),
    ):
        transcript.event(EventRecord(kind, "", data, "run", source))
    assert [item.text for item in transcript.visible_messages()] == ["Saved"]
    assert not transcript.streaming


def test_identified_stream_keeps_its_turn_when_steering_is_consumed():
    transcript = Transcript()
    source = ("agent:main",)
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=({"role": "user", "content": "Question"},),
            active_runs=({"run_id": "run", "source_path": source},),
        )
    )
    transcript.event(
        EventRecord(
            "message.delta",
            "",
            {"message_id": "first", "delta": "Answer"},
            "run",
            source,
        )
    )
    transcript.insert_steer("run", "Repeat that")
    for kind, data in (
        ("message.delta", {"message_id": "second", "delta": "Answer"}),
        ("message.end", {"message_id": "first", "phase": "final", "content": "Answer"}),
        (
            "message.end",
            {"message_id": "second", "phase": "final", "content": "Answer"},
        ),
    ):
        transcript.event(EventRecord(kind, "", data, "run", source))
    assert [
        (item.role, item.text, item.turn)
        for item in transcript.visible_messages()
        if item.role != "fold"
    ] == [
        ("user", "Question", 1),
        ("assistant", "Answer", 1),
        ("user", "Repeat that", 2),
        ("assistant", "Answer", 2),
    ]


def test_reasoning_resumes_and_keeps_separate_model_calls_in_the_transcript():
    transcript = Transcript()
    source = ("agent:main",)
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=({"role": "user", "content": "Question"},),
            active_runs=(
                {
                    "run_id": "run",
                    "source_path": source,
                    "reasoning_summary": "Checking",
                },
            ),
        )
    )
    for kind, data in (
        ("reasoning_summary.delta", {"delta": " files"}),
        ("model.response", {}),
        ("reasoning.delta", {"delta": "Comparing results"}),
        ("run.end", {}),
    ):
        transcript.event(EventRecord(kind, "", data, "run", source))

    assert [
        (item.text, item.turn)
        for item in transcript.messages
        if item.role == "reasoning"
    ] == [
        ("Checking files", 1),
        ("Comparing results", 1),
    ]
    assert not transcript.reasoning
    assert transcript.latest_answer() == ""


def test_commentary_is_shown_once_live_and_from_the_service_snapshot():
    import msgspec

    from msgflux.chat_messages import ChatMessages
    from msgflux.runtime.event_hub import ThreadSnapshot
    from msgflux.runtime.service.serialization import encode_snapshot
    from msgflux.tools.builtin.send_user_message import SEND_USER_MESSAGE_ACK
    from msgflux.tui.builtin.progress import setup
    from msgflux.tui.extensions import ExtensionAPI

    extensions = ExtensionAPI()
    setup(extensions)
    transcript = Transcript(tool_presenters=extensions.tool_presenters)
    source = ("agent:main",)
    tool_source = (*source, "tool:send_user_message")
    arguments = {"message": "I found the config."}
    call = {
        "tool_name": "send_user_message",
        "tool_call_id": "progress",
        "arguments": arguments,
    }
    transcript.pending_turn = transcript.add("user", "Find it").turn
    for kind, data, path in (
        ("run.start", {}, source),
        ("commentary.delta", {"delta": "Checking "}, source),
        ("commentary.delta", {"delta": "the workspace."}, source),
        ("model.response", {}, source),
        ("tool.start", call, tool_source),
        ("tool.end", {**call, "result": SEND_USER_MESSAGE_ACK}, tool_source),
        ("message.end", {"content": "Done."}, source),
        ("run.end", {}, source),
    ):
        transcript.event(EventRecord(kind, "", data, "run", path))

    expected = [
        ("user", "Find it", 1),
        ("commentary", "Checking the workspace.", 1),
        ("commentary", "I found the config.", 1),
        ("assistant", "Done.", 1),
    ]
    assert [
        (item.role, item.text, item.turn) for item in transcript.messages
    ] == expected
    assert transcript.latest_answer() == "Done."

    history = ChatMessages()
    history.add_user("Find it")
    history.append(
        {
            "type": "message",
            "role": "assistant",
            "phase": "commentary",
            "visibility": "commentary",
            "content": "Checking the workspace.",
        }
    )
    history.append(
        {
            "type": "function_call",
            "call_id": "progress",
            "name": call["tool_name"],
            "arguments": msgspec.json.encode(arguments).decode(),
        }
    )
    history.add_tool("progress", SEND_USER_MESSAGE_ACK)
    history.add_assistant("Done.")
    assert all("phase" not in message for message in history.to_chatml())
    encoded = encode_snapshot(ThreadSnapshot("thread", messages=history))
    snapshot = msgspec.json.decode(encoded, type=SnapshotRecord)
    transcript.snapshot(snapshot)
    assert [
        (item.role, item.text, item.turn) for item in transcript.messages
    ] == expected


def test_tool_formatters_use_tool_names_live_and_in_snapshots():
    from msgflux.tui.extensions import ExtensionAPI

    registry = ExtensionAPI()
    registry.register_tool_formatter(
        "read", arguments=lambda args: args["path"], result=lambda value: value.upper()
    )
    transcript = Transcript(registry.tool_formatters)
    call = {"tool_name": "read", "tool_call_id": "call", "arguments": {"path": "a.py"}}
    transcript.event(EventRecord("tool.start", "", {**call, "display_name": "Read"}))
    transcript.event(EventRecord("tool.end", "", {**call, "result": "source"}))
    (card,) = transcript.messages
    assert (card.title, card.text, card.status) == ("Read a.py", "SOURCE", "Done")

    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call",
                            "function": {
                                "name": "read",
                                "arguments": '{"path":"a.py"}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call", "content": "source"},
            ),
        )
    )
    (card,) = transcript.messages
    assert (card.title, card.text, card.status) == ("read a.py", "SOURCE", "Done")


@pytest.mark.parametrize("show_pending", [True, False])
def test_tool_presenters_replace_or_hide_calls_live_and_in_snapshots(show_pending):
    from msgflux.tui.extensions import ExtensionAPI, ToolMessage

    extensions = ExtensionAPI()

    def present(outcome):
        if outcome.error is not None:
            return None
        if outcome.result == "ok":
            return ToolMessage(outcome.arguments.get("text"))
        return None

    extensions.register_tool_presenter("report", present, show_pending=show_pending)
    transcript = Transcript(tool_presenters=extensions.tool_presenters)
    call = {"tool_name": "report", "tool_call_id": "call"}
    transcript.event(
        EventRecord("tool.start", "", {**call, "arguments": {"text": "Found it"}})
    )
    assert bool(transcript.messages) is show_pending
    transcript.event(EventRecord("tool.end", "", {**call, "result": "ok"}))
    hidden = {**call, "tool_call_id": "hidden", "arguments": {}}
    transcript.event(EventRecord("tool.start", "", hidden))
    transcript.event(EventRecord("tool.end", "", {**hidden, "result": "ok"}))
    transcript.event(
        EventRecord(
            "tool.end", "", {**call, "tool_call_id": "failed", "error": "Unavailable"}
        )
    )
    assert [(entry.role, entry.text) for entry in transcript.messages] == [
        ("commentary", "Found it"),
        ("tool", "Error: Unavailable"),
    ]
    assert transcript.latest_answer() == ""

    messages = (
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call",
                    "function": {"name": "report", "arguments": '{"text":"Found it"}'},
                },
                {"id": "hidden", "function": {"name": "report", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call", "content": "ok"},
        {"role": "tool", "tool_call_id": "hidden", "content": "ok"},
    )
    transcript.snapshot(SnapshotRecord("thread", messages=messages))
    assert [(entry.role, entry.text) for entry in transcript.messages] == [
        ("commentary", "Found it"),
    ]


def test_resumed_transcript_distinguishes_zero_cache_from_missing_usage():
    from msgflux.tui.commands import _usage_text

    transcript = Transcript()
    messages = (
        {"role": "user", "content": "Question"},
        {
            "role": "assistant",
            "content": "First answer",
            "usage": {"input_tokens": 5056, "cached_input_tokens": 4096},
        },
        {"role": "user", "content": "Follow-up"},
        {
            "role": "assistant",
            "content": "Second answer",
            "usage": {"input_tokens": 5339, "cached_input_tokens": 0},
        },
    )
    snapshot = SnapshotRecord("thread", messages=messages)
    transcript.snapshot(snapshot)
    transcript.snapshot(snapshot)
    assert [row.text for row in transcript.messages if row.role == "usage"] == [
        "In 5,056 · Cache 81.01%",
        "In 5,339 · Cache 0.0%",
    ]
    assert "Cache 0.0% · Cached input 0" in _usage_text(transcript.usage)

    transcript.event(
        EventRecord(
            "model.response",
            "",
            {"usage": {"input_tokens": 1000, "cached_input_tokens": 1}},
        )
    )
    assert "Cache 0.1% · Cached input 1" in _usage_text(transcript.usage)

    transcript.event(
        EventRecord(
            "model.response",
            "",
            {"usage": {"input_tokens": 100_000, "cached_input_tokens": 1}},
        )
    )
    assert "Cache <0.01% · Cached input 1" in _usage_text(transcript.usage)

    transcript.event(EventRecord("model.response", "", {"usage": {"input_tokens": 3}}))
    assert "Cache unavailable" in _usage_text(transcript.usage)


@pytest.mark.asyncio
async def test_lost_admission_response_reads_original_receipt():
    receipt = AdmissionReceipt("thread", "request", "run", "running")
    client = AsyncMock()
    client.prompt.side_effect = httpx2.ReadError("connection closed")
    client.receipt.return_value = receipt
    session = TerminalSession(client, ServiceThread("thread", "main"))

    assert await session.submit("Question", "request") == receipt
    client.prompt.assert_awaited_once_with(
        "thread", "Question", request_id="request", account_name=None
    )
    client.receipt.assert_awaited_once_with("thread", "request")


@pytest.mark.asyncio
async def test_escape_interrupts_the_root_run_and_preserves_the_draft():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App

    client = AsyncMock()
    client.interrupt.return_value = True
    app = App(TerminalSession(client, ServiceThread("thread", "main")), None)
    source = ("agent:main",)
    child = (*source, "agent:child")
    app.snapshot(
        SnapshotRecord(
            "thread",
            active_runs=(
                {"run_id": "root", "source_path": source},
                {"run_id": "child", "source_path": child},
            ),
        )
    )
    app.draft.text = "/"
    app.update_menu()
    app.key("escape", "")
    assert not app.matches and app.interrupt_task is None

    app.draft.text = "Keep this draft"
    app.key("escape", "")
    await app.interrupt_task
    app.key("escape", "")
    client.interrupt.assert_awaited_once_with("thread", "root")
    assert app.status(0) == "Interrupting"
    app.event(EventRecord("run.interrupted", "", {}, "child", child))
    assert app.status(0) == "Interrupting"
    app.event(
        EventRecord(
            "run.interrupted", "", {"error": "Service run interrupted"}, "root", source
        )
    )
    assert app.status(0) == "Ready"
    assert [(item.role, item.text) for item in app.transcript.messages] == [
        ("subagent", "▸ — child · Cancelled"),
        ("interruption", "⏸ Run interrupted"),
    ]
    assert app.draft.text == "Keep this draft"
    assert not app.closed.is_set()


@pytest.mark.asyncio
async def test_escape_before_admission_response_targets_the_admitted_run():
    from types import SimpleNamespace

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App

    client = AsyncMock()
    client.prompt.return_value = AdmissionReceipt(
        "thread", "request", "run", "accepted"
    )
    client.interrupt.return_value = True
    app = App(
        TerminalSession(client, ServiceThread("thread", "main")),
        SimpleNamespace(scroll=0),
    )
    app.snapshot(SnapshotRecord("thread"))
    app.draft.text = "Start"
    app.key("enter", "")
    app.key("escape", "")
    await app.submission
    if task := app.interrupt_task:
        await task
    client.interrupt.assert_awaited_once_with("thread", "run")


@pytest.mark.asyncio
@pytest.mark.parametrize("delivery", ["drain", "early drain", "snapshot"])
async def test_steer_becomes_a_user_message_only_when_consumed(delivery):
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    client = AsyncMock()
    app = App(
        TerminalSession(client, ServiceThread("thread", "main")),
        Surface(StringIO(), "#ffc300"),
    )
    source = ("agent:main",)
    initial = {"role": "user", "content": "Original prompt"}
    active = ({"run_id": "run", "source_path": source},)
    app.snapshot(SnapshotRecord("thread", messages=(initial,), active_runs=active))
    assert app.panel and app.panel.display_area == "live"
    assert not app.panel.focused
    drain = EventRecord(
        "notification.drain", "", {"notification_ids": ["receipt"]}, "run", source
    )

    async def send(*_args):
        if delivery == "early drain":
            app.event(drain)
            app.event(
                EventRecord(
                    "message.end", "", {"content": "Including both"}, "run", source
                )
            )
        return {"notification_id": "receipt"}

    client.steer.side_effect = send
    app.draft.text = "Include <tests> & docs"
    app.key("enter", "")
    await app.submission
    client.steer.assert_awaited_once_with("thread", "run", "Include <tests> & docs")
    client.prompt.assert_not_awaited()
    assert not app.draft.text
    if delivery != "early drain":
        assert [item.text for item in app.transcript.messages] == ["Original prompt"]
        assert app.widget_rows(80) == ["Queued steer · Include <tests> & docs"]
        if delivery == "snapshot":
            consumed = {
                "role": "user",
                "content": "<incoming_user_message>\nInclude &lt;tests&gt; &amp; docs\n</incoming_user_message>",
                "inbox_receipts": ["receipt"],
            }
            app.snapshot(
                SnapshotRecord(
                    "thread", messages=(initial, consumed), active_runs=active
                )
            )
        else:
            app.event(drain)
    app.event(drain)
    assert not app.widget_rows(80)
    expected = [
        ("user", "Original prompt"),
        ("user", "Include <tests> & docs"),
    ]
    if delivery == "early drain":
        expected.append(("assistant", "Including both"))
        assert app.transcript.messages[-1].turn == 2
    assert [(item.role, item.text) for item in app.transcript.messages] == expected
    assert app.transcript.run_turns["run"] == 2


@pytest.mark.asyncio
async def test_steer_transport_failure_is_not_retried_and_keeps_the_draft():
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    client = AsyncMock()
    client.steer.side_effect = httpx2.ReadError("connection closed")
    app = App(
        TerminalSession(client, ServiceThread("thread", "main")),
        Surface(StringIO(), "#ffc300"),
    )
    app.snapshot(SnapshotRecord("thread", active_runs=({"run_id": "run"},)))
    app.draft.text = "Consider the other case"
    app.key("enter", "")
    await app.submission
    client.steer.assert_awaited_once_with("thread", "run", "Consider the other case")
    client.prompt.assert_not_awaited()
    assert app.draft.text == "Consider the other case"
    assert not app.transcript.messages
    assert "unconfirmed" in app.status(0)


def test_reopened_thread_displays_steering_without_legacy_envelopes():
    transcript = Transcript()
    literal = "Render <incoming_user_message> as Markdown"
    wrapped = (
        "<incoming_user_message>\nok pode pausar\n</incoming_user_message>\n"
        "<incoming_user_message>\nUse &lt;tests&gt; &amp; docs\n</incoming_user_message>"
    )
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=(
                {"role": "user", "content": literal},
                {"role": "system", "content": "A background task finished"},
                {"role": "user", "content": wrapped},
            ),
        )
    )
    assert [(entry.role, entry.text) for entry in transcript.messages] == [
        ("user", literal),
        ("user", "ok pode pausar"),
        ("user", "Use <tests> & docs"),
    ]
    assert not transcript.inbox_receipts


def test_command_registration_rejects_collisions_and_completes_arguments():
    from msgflux.tui.commands import suggestions
    from msgflux.tui.extensions import Context, ExtensionAPI

    registry = ExtensionAPI()
    context = Context(ServiceThread("thread", "main"), None, None, pytest.fail)
    registry.register_command(
        "project",
        lambda arg, context: arg,
        description="Show project",
        complete=lambda prefix, context: ["work", "home"],
    )
    assert suggestions("/pro", registry, context) == (("/project ", "Show project"),)
    assert suggestions("/project h", registry, context) == (("/project home", ""),)
    assert not suggestions("//pro", registry, context)
    with pytest.raises(ValueError, match="Duplicate"):
        registry.register_command("project", lambda arg, context: arg, description="")
    with pytest.raises(ValueError, match="Unavailable"):
        registry.register_shortcut("ctrl-q", lambda context: None)


@pytest.mark.asyncio
async def test_configured_extension_loads_factory_options(tmp_path, monkeypatch):
    from msgflux.tui.config import load_config
    from msgflux.tui.extensions import ExtensionAPI, load_extensions

    (tmp_path / "example_mfx.py").write_text("""
async def setup(mfx, *, label):
    mfx.register_widget("example", lambda ctx, width: [label])
""")
    config_path = tmp_path / "mfx.toml"
    config_path.write_text(
        '[extensions.sample]\nfactory = "example_mfx:setup"\n'
        'options = { label = "Example" }\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    config = load_config(config_path)
    registry = ExtensionAPI()

    await load_extensions(registry, config.extensions)

    assert config.accent == "#ffc300"
    assert registry.widgets["example"](None, 60) == ["Example"]


@pytest.mark.asyncio
async def test_enter_executes_selected_commands_with_optional_or_no_arguments():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.runtime.service.http.records import ThreadPreviewsResponse

    client = AsyncMock()
    client.open_thread.return_value = ServiceThread("new-thread", "main")
    app = App(TerminalSession(client, ServiceThread("thread", "main")), AsyncMock())
    assert {"thread", "threads"}.isdisjoint(app.registry.commands)
    app.transcript.add("assistant", "previous message")

    app.key("/", "/")
    app.key("down", "")
    app.key("down", "")
    app.key("enter", "")
    await app.submission
    assert not app.transcript.messages
    assert app.draft.text == ""

    app.transcript.add("assistant", "old thread output")
    for key in "/ne":
        app.key(key, key)
    app.key("enter", "")
    await app.submission
    assert app.session.thread.thread_id == "new-thread"
    assert not app.transcript.messages
    client.open_thread.assert_awaited_once_with(agent_id="main", cwd=None, model=None)

    client.thread_previews.return_value = ThreadPreviewsResponse((app.session.thread,))
    for key in "/resume":
        app.key(key, key)
    app.key("enter", "")
    await app.submission
    assert app.picker.selected.threads == (app.session.thread,)
    app.key("enter", "")
    assert app.picker.selected is app.session.thread
    app.key("escape", "")
    assert app.picker.directory is None
    app.key("escape", "")
    assert app.picker is None


@pytest.mark.asyncio
@pytest.mark.parametrize("path_kind", ["relative", "absolute", "quoted", "file"])
async def test_new_opens_thread_in_the_requested_directory(tmp_path, path_kind):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App

    current = tmp_path / "current-worktree"
    current.mkdir()
    target = tmp_path / "new project"
    target.mkdir()
    file = target / "README.md"
    file.touch()
    arguments = {
        "relative": "../new project",
        "absolute": str(target),
        "quoted": '"../new project"',
        "file": "../new project/README.md",
    }
    model = "openai/gpt-4.1"
    original = ServiceThread("thread", "main", str(current), model=model)
    opened = ServiceThread("new-thread", "main", str(target), model=model)
    client = AsyncMock()
    client.open_thread.return_value = opened
    app = App(TerminalSession(client, original, account_name="work"), AsyncMock())
    app.transcript.add("assistant", "old thread output")

    app.key("paste", f"/new {arguments[path_kind]}")
    app.key("enter", "")
    await app.submission

    if path_kind == "file":
        client.open_thread.assert_not_awaited()
        assert app.session.thread == original
        assert app.transcript.latest_answer() == "old thread output"
        assert f"Not a directory: {file}" in app.notice
    else:
        client.open_thread.assert_awaited_once_with(
            agent_id="main", cwd=target, model=model, account_name="work"
        )
        assert app.session.thread == opened
        assert app.session.account_name == "work"
        assert not app.transcript.messages


@pytest.mark.asyncio
async def test_configured_extension_opens_a_panel_with_shared_navigation(
    tmp_path, monkeypatch
):
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.config import load_config
    from msgflux.tui.extensions import load_extensions
    from msgflux.tui.rendering.surface import Surface

    (tmp_path / "notes_extension.py").write_text("""
from msgflux.tui.panels import PanelArea, PanelContent, PanelTab

def setup(mfx):
    mfx.register_panel_area(PanelArea("notes", "Notes", "注", "No notes opened."))

    async def open_note(uri, context):
        assert context.thread.thread_id == "thread"
        return PanelTab(
            uri, "Notes",
            lambda width, accent: PanelContent(tuple(f"Note {i}" for i in range(30))),
            area="notes",
        )
    mfx.register_panel("note", open_note)
""")
    config_path = tmp_path / "mfx.toml"
    config_path.write_text('[extensions.notes]\nfactory = "notes_extension:setup"\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    thread = ServiceThread("thread", "main")
    surface = Surface(StringIO(), "#ffc300")
    client = AsyncMock()
    app = App(TerminalSession(client, thread), surface)
    await load_extensions(app.registry, load_config(config_path).extensions)
    app.transcript.add("assistant", "[Open notes](note://current)")
    clipboard = AsyncMock(return_value=True)
    monkeypatch.setattr("msgflux.tui.commands.copy_to_system", clipboard)

    def paint(width=90):
        surface.paint(
            app.transcript,
            app.draft.document,
            app.session.thread,
            "Ready",
            (width, 20),
            panel=app.panel,
        )

    def mouse(button, x, y, suffix="M"):
        app.key("mouse", f"\x1b[<{button};{x + 1};{y + 1}{suffix}")

    async def command(text):
        app.key("paste", text)
        app.key("enter", "")
        await app.submission

    assert tuple(app.panel.areas) == (
        "files",
        "changes",
        "outputs",
        "live",
        "workspace",
        "notes",
    )
    assert app.registry.commands["panel"].handler("unknown", app.context) == (
        "Usage: /panel [files|changes|outputs|live|workspace|notes]"
    )
    await command("/panel notes")
    assert app.panel.display_area == "notes"
    assert app.panel.current.render(20, "").rows == ("No notes opened.",)
    paint(140)
    assert "Live Workspace Notes" in surface.previous.row_text(0)
    paint(60)
    assert "Live Work 注" in surface.previous.row_text(0)
    notes = app.registry.panel_areas["notes"]
    columns = [x for x, action in surface.panel_header.items() if action is notes]
    assert len(columns) == 2
    app.key("tab", "")
    assert app.panel.display_area == "live"
    app.key("backtab", "")
    assert app.panel.display_area == "notes"
    app.key("backtab", "")
    assert app.panel.display_area == "workspace"
    paint(60)
    mouse(0, columns[-1], 0)
    assert app.panel.display_area == "notes"
    await command("/panel")

    paint()
    x, y = next((links[0][0], row) for row, links in surface.link_rows.items() if links)
    mouse(0, x, y)
    mouse(0, x, y, "m")
    await app.submission
    paint()
    assert app.panel.display_area == "notes"
    assert app.panel.current.title == "Notes"
    assert surface.panel_scrollbar is not None
    rect = surface.panel_content_rect
    mouse(0, rect.x, rect.y)
    mouse(32, rect.x + 5, rect.y)
    mouse(0, rect.x + 5, rect.y, "m")
    mouse(2, rect.x + 5, rect.y)
    await app.submission
    clipboard.assert_awaited_once_with("Note 0")
    app.key("pagedown", "")
    assert app.panel.current.scroll == surface.panel_page
    mouse(
        0, surface.panel_rect.x + surface.panel_rect.width - 2, min(surface.panel_tabs)
    )
    paint()
    assert surface.panel_rect is None
    client.open_thread.return_value = ServiceThread("next", "main")
    await app.open_thread(thread_id="next")
    await command("/panel notes")
    assert app.panel.display_area == "notes"
    assert app.panel.current.render(20, "").rows == ("No notes opened.",)


def test_thread_picker_groups_by_cwd_and_keeps_recent_order_with_prompt_previews():
    from msgflux.tui.dialogs.thread_picker import ThreadPicker

    newest = ServiceThread("new", "coding", "/work/msgflux")
    different = ServiceThread("other", "coding", "/work/another")
    older = ServiceThread("old", "explorer", "/work/msgflux")
    no_workspace = ServiceThread("legacy", "coding")
    picker = ThreadPicker(
        (newest, different, older, no_workspace),
        newest.thread_id,
        {"new": "Inspect\n the stream", "old": "Audit cache usage"},
    )
    assert [item.cwd for item in picker.matches] == [newest.cwd, different.cwd, None]
    picker.filter("cache")
    assert picker.selected.cwd == newest.cwd
    picker.enter()
    assert picker.matches == (newest, older)
    assert picker.previews["new"] == "Inspect the stream"
    picker.filter("explorer")
    assert picker.selected is older
    picker.back()
    assert picker.query == "cache"
    assert picker.selected.cwd == newest.cwd


@pytest.mark.asyncio
async def test_slash_output_uses_command_label_and_masks_managed_login(
    monkeypatch, tmp_path
):
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.accounts import Accounts
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface, _message_rows

    accounts = Accounts(tmp_path / "accounts")
    accounts.account_dir("work")
    monkeypatch.setattr("msgflux.tui.app.Accounts", lambda _root: accounts)
    output = StringIO()
    app = App(
        TerminalSession(
            AsyncMock(),
            ServiceThread("thread", "main", model="openai/gpt-4.1"),
        ),
        Surface(output, "#ffc300"),
    )

    for text in ("/status", "/login"):
        app.draft.text = text
        app.send_draft()
        await app.submission

    (status,) = app.transcript.messages
    assert status.role == "/status"
    assert "/status" in _message_rows(status.role, status.text, 70, "#ffc300")[0]

    dialog = app.login_dialog
    assert dialog.choices == ("default", "work")
    assert dialog.selected == "default"

    def render_login(size=(80, 24)):
        app.surface.paint(
            app.transcript, app.draft, app.session.thread, "Ready", size, login=dialog
        )
        frame = app.surface.previous
        return "\n".join(frame.row_text(row) for row in range(frame.height))

    hint = "Type a new account name"
    assert hint in render_login((80, 3))
    assert hint in render_login()
    row, column = app.surface.cursor
    app.key("n", "n")
    content = render_login()
    assert hint not in content
    assert "Create n" in content
    assert app.surface.cursor == (row, column + 1)
    app.key("backspace", "")
    assert hint in render_login()
    assert dialog.choices == ("default", "work")

    app.key("down", "")
    app.key("enter", "")
    assert dialog.step == "provider"
    assert dialog.account == "work"
    assert dialog.selected == "openai"
    app.key("enter", "")
    assert dialog.step == "api_key"

    secret = "synthetic-api-key"
    app.key("paste", secret + "\n")
    render_login()
    assert "•••" in output.getvalue()
    assert secret not in output.getvalue()
    assert not app.draft.text
    app.key("enter", "")
    await app.submission
    assert dialog.mask == ""
    assert app.login_dialog is None
    assert not app.closed.is_set()
    assert accounts.get("openai", "work").value == secret
    assert app.transcript.messages[-1].role == "/login"
    assert app.transcript.messages[-1].text == "Configured openai in account work"


@pytest.mark.asyncio
async def test_oauth_login_can_be_cancelled_inside_the_dialog(monkeypatch, tmp_path):
    import asyncio
    from io import StringIO
    from msgflux.accounts import Accounts

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    accounts = Accounts(tmp_path / "accounts")
    monkeypatch.setattr("msgflux.tui.app.Accounts", lambda _root: accounts)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def login(provider, account_name, *, on_message):
        assert provider == "openai-codex"
        assert account_name == "new-work"
        on_message("https://example.test/authorize")
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    monkeypatch.setattr(accounts, "login", login)
    app = App(
        TerminalSession(AsyncMock(), ServiceThread("thread", "main")),
        Surface(StringIO(), "#ffc300"),
    )
    app.open_login("")
    app.key("paste", "new-work")
    assert app.login_dialog.label(app.login_dialog.selected) == "Create new-work"
    app.key("enter", "")
    app.key("paste", "openai-codex")
    app.key("enter", "")
    await asyncio.wait_for(started.wait(), 1)
    task = app.submission
    assert app.login_dialog.url == "https://example.test/authorize"

    app.key("escape", "")
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled.is_set()
    assert app.login_dialog.step == "provider"
    assert app.submission is None
    app.key("ctrl-c", "")
    assert app.login_dialog is None
    assert not app.closed.is_set()


@pytest.mark.asyncio
async def test_status_bars_refresh_while_the_terminal_is_idle():
    import asyncio
    from io import StringIO
    from itertools import cycle

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    output = StringIO()
    surface = Surface(output, "#ffc300")
    app = App(TerminalSession(None, ServiceThread("thread", "main")), surface)
    labels = cycle(("Alpha", "Omega"))
    app.registry.register_status(
        "rotating", lambda ctx: next(labels), placement="top", interval=0.05
    )
    app.registry.register_status(
        "agent", lambda ctx: "Agent " + ctx.thread.agent_id, placement="bottom"
    )

    painter = asyncio.create_task(app.paint())
    try:
        async with asyncio.timeout(2):
            while surface.previous is None or "Omega" not in surface.previous.row_text(
                0
            ):
                await asyncio.sleep(0.01)
        assert "Alpha" in output.getvalue()
        assert "Agent main" in surface.previous.row_text(surface.previous.height - 1)
        assert "Omega" in surface.previous.row_text(0)
    finally:
        app.closed.set()
        await painter


def test_tool_results_update_the_same_card_across_snapshot_and_live_events():
    transcript = Transcript()
    source = ("main", "tools", "read_file")
    details = {
        "tool_name": "read_file",
        "display_name": "Read",
        "tool_call_id": "call",
        "arguments": {"path": "README.md"},
    }
    transcript.snapshot(
        SnapshotRecord(
            "thread",
            messages=(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path":"README.md"}',
                            },
                        },
                    ],
                },
            ),
            running_tools=({**details, "source_path": source, "run_id": "run"},),
        )
    )
    assert len(transcript.messages) == 1
    assert transcript.messages[0].title == "Read path='README.md'"
    assert transcript.messages[0].status == "Running"

    transcript.event(
        EventRecord("tool.end", "", {**details, "result": "README text"}, "run", source)
    )
    assert len(transcript.messages) == 1
    card = transcript.messages[0]
    assert card.title == "Read path='README.md'"
    assert card.status == "Done"
    assert card.text == "README text"
    assert not transcript.running_tools

    transcript.event(
        EventRecord(
            "tool.end",
            "",
            {**details, "tool_call_id": "failure", "error": "denied"},
            "run",
            source,
        )
    )
    assert transcript.messages[-1].status == "Failed"
    assert "Error: denied" in transcript.messages[-1].text


def test_highlights_every_user_line_and_paints_tokens_and_tools():
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document

    from msgflux.tui.rendering.surface import Surface

    surface = Surface(StringIO(), "#ffc300")
    transcript = Transcript()
    transcript.add("user", "first line\n\nlast line")
    transcript.event(
        EventRecord(
            "tool.end", "", {"tool_name": "read", "result": "Some output\nMore output"}
        )
    )
    transcript.event(
        EventRecord("tool.end", "", {"tool_name": "write", "error": "Denied"})
    )
    transcript.add("assistant", "Final answer")
    transcript.event(
        EventRecord(
            "model.response",
            "",
            {
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "cached_input_tokens": 75,
                }
            },
        )
    )
    usage = transcript.usage.summary()
    assert usage == "In 100 · Out 10 · Cache 75.0%"
    surface.paint(
        transcript,
        Document(),
        ServiceThread("thread", "main"),
        "Ready",
        (90, 20),
    )
    frame = surface.previous
    rows = [frame.row_text(y) for y in range(frame.height)]
    start = next(y for y, row in enumerate(rows) if "first line" in row)
    for y in range(start, start + 3):
        assert frame.bg[y * frame.width + 4] == surface.user_panel
    assert frame.bg[(start + 3) * frame.width + 4] != surface.user_panel
    assert all(row.strip() not in {"You", "Assistant"} for row in rows)
    for fragment in ("└ Some output", "More output"):
        y, row = next((y, row) for y, row in enumerate(rows) if fragment in row)
        assert frame.fg[y * frame.width + row.index(fragment)] == 0x999999
    assert any("Cache 75.0%" in row for row in rows[2:])

    def dot_color(heading):
        y, row = next((y, row) for y, row in enumerate(rows) if heading in row)
        return frame.fg[y * frame.width + row.index("●")]

    assert dot_color("● read") == 0x6ED391
    assert dot_color("● write") == 0xFF707A


@pytest.mark.asyncio
async def test_extensions_command_lists_configured_agent_extensions():
    from msgflux.runtime.service.http import AgentServiceHTTPError
    from msgflux.runtime.service.records import AgentConfiguration, AgentInspection
    from msgflux.tui.commands import register_commands
    from msgflux.tui.extensions import Context, ExtensionAPI

    from types import SimpleNamespace

    client = AsyncMock()
    client.thread_extensions.side_effect = AgentServiceHTTPError(
        "missing", status_code=404
    )
    client.inspect_agent.return_value = AgentInspection(
        "main", True, "default", AgentConfiguration(extensions=("audit", "memory"))
    )
    registry = ExtensionAPI()
    register_commands(registry, SimpleNamespace(session=SimpleNamespace(client=client)))
    context = Context(ServiceThread("thread", "main"), None, None, pytest.fail)
    output = await registry.commands["extensions"].handler("", context)
    assert output == "Extensions configured for main\naudit\nmemory"
    client.inspect_agent.assert_awaited_once_with("main")

    client.thread_extensions.side_effect = None
    client.thread_extensions.return_value = ("runtime_only",)
    assert await registry.commands["extensions"].handler("", context) == (
        "Enabled extensions for main\nruntime_only"
    )
    assert client.inspect_agent.await_count == 1


def test_folded_turns_keep_receiving_events_and_expand_independently():
    transcript = Transcript()
    first = transcript.add("user", "First prompt")
    transcript.bind_run("first", first.turn)
    assert transcript.fold()
    second = transcript.add("user", "Second prompt")
    transcript.bind_run("second", second.turn)

    nested = ("agent:root", "agent:child")
    transcript.event(
        EventRecord("run.start", "", {"root_run_id": "first"}, "child", nested)
    )
    transcript.event(
        EventRecord("tool.end", "", {"result": "First tool result"}, "child", nested)
    )
    transcript.event(
        EventRecord("message.end", "", {"content": "Second answer"}, "second")
    )
    transcript.event(
        EventRecord("message.delta", "", {"delta": "Still running"}, "first")
    )

    shown = [item.text for item in transcript.visible_messages()]
    assert shown == [
        "First prompt",
        "▸ Turn 1 · 2 events",
        "Second prompt",
        "▾ Turn 2 · 1 event",
        "Second answer",
    ]

    assert transcript.fold(first.turn)
    assert transcript.fold(second.turn)
    shown = [item.text for item in transcript.visible_messages()]
    (child,) = (
        item for item in transcript.visible_messages() if item.role == "subagent"
    )
    assert child.entries[0].text == "First tool result"
    assert "First tool result" not in shown
    assert "Still running" in shown
    assert "Second answer" not in shown


@pytest.mark.asyncio
async def test_usage_can_be_registered_as_a_status_extension():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App

    app = App(TerminalSession(None, ServiceThread("thread", "main")), None)
    event = EventRecord("model.response", "", {"usage": {"input_tokens": 9}})
    app.event(event)
    assert app.status_bars(0) == ("", "")
    app.registry.register_status(
        "usage", lambda ctx: ctx.usage.summary() if ctx.usage else "", placement="top"
    )
    assert app.status_bars(0) == ("In 9", "")


def test_bash_preview_keeps_output_and_signals_failures():
    from msgflux.tui.activity import ToolCard

    bash = ToolCard.from_call("Bash", {"command": "example"})
    bash.finish(
        {
            "result": {
                "results": [
                    {"status": "exited", "stdout": "stdout text", "returncode": 0},
                    {"status": "exited", "stderr": "stderr text", "returncode": 7},
                    {"status": "timed_out"},
                    {"status": "not_executed"},
                ]
            }
        }
    )
    assert bash.status == "Failed"
    assert bash.text == (
        "Command 1\nstdout text\n"
        "Command 2 · Exit 7\nstderr text\n"
        "Command 3 · Timed out\nNo output\n"
        "… 1 more command (1 failed)"
    )

    bash.finish({"result": '{"results":[{"status":"exited","returncode":0}]}'})
    assert bash.status == "Done"
    assert bash.text == "No output"

    bash.finish({"result": '{"results":[{"status":"exited","returncode":-15}]}'})
    assert bash.status == "Failed"
    assert "Terminated by SIGTERM" in bash.text


def test_bash_preview_limits_large_output():
    from msgflux.tui.activity import ToolCard

    bash = ToolCard.from_call("Bash", {})
    bash.finish(
        {
            "result": {
                "results": [
                    {
                        "status": "exited",
                        "stdout": "\n".join(f"line {i}" for i in range(1000)),
                        "returncode": 0,
                    }
                ]
            }
        }
    )
    assert bash.text.splitlines() == [*(f"line {i}" for i in range(5)), "…"]


@pytest.mark.asyncio
async def test_copy_status_expires_without_losing_run_status(monkeypatch):
    from unittest.mock import AsyncMock, Mock

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App

    native_copy = AsyncMock(return_value=True)
    monkeypatch.setattr("msgflux.tui.commands.copy_to_system", native_copy)
    app = App(TerminalSession(None, ServiceThread("thread", "main")), Mock())
    app.notice = ""
    app.transcript.run_status = "Running"
    app.transcript.add("assistant", "Resposta")

    await app.registry.commands["copy"].handler("", app.context)
    native_copy.assert_awaited_once_with("Resposta")
    app.surface.copy.assert_not_called()
    assert app.status(app.flash_until - 1) == "Copied the latest answer."
    assert app.status(app.flash_until) == "Running"


def test_composer_grows_and_scrolls_with_the_cursor():
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document

    from msgflux.tui.rendering.surface import Surface

    surface = Surface(StringIO(), "#ffc300")
    thread = ServiceThread("thread", "main")
    draft = "\n".join(f"draft-{index:02d}" for index in range(26))
    surface.paint(Transcript(), Document(draft), thread, "Ready", (80, 24))
    frame = surface.previous
    visible = [frame.row_text(y) for y in range(frame.height)]
    assert sum("draft-" in line for line in visible) == 20
    assert not any("draft-05" in line for line in visible)
    assert any("draft-06" in line for line in visible)
    assert any("draft-25" in line for line in visible)


@pytest.mark.asyncio
async def test_refocusing_repaints_the_transcript_and_editable_composer(monkeypatch):
    import asyncio
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.input import create_pipe_input

    from msgflux.tui.app import App
    from msgflux.tui.terminal.keys import PromptKeys
    from msgflux.tui.rendering.surface import Surface

    output = StringIO()
    surface = Surface(output, "#ffc300")
    monkeypatch.setattr(surface, "dimensions", lambda: (80, 24))
    app = App(TerminalSession(None, ServiceThread("thread", "main")), surface)
    app.ready = True
    app.notice = ""
    app.transcript.add("assistant", "\n\n".join(f"Line {i}" for i in range(50)))

    async def wait_for_output(marker, start=0):
        async with asyncio.timeout(2):
            while marker not in output.getvalue()[start:]:
                await asyncio.sleep(0.01)

    with create_pipe_input() as source:
        keys = PromptKeys(source=source, feed=app.key, eof=app.closed.set)
        async with surface.opened():
            keys.start()
            painter = asyncio.create_task(app.paint())
            try:
                await wait_for_output("Ready")
                source.send_bytes(b"\x1b[5~/cop")
                await wait_for_output("Esc close")
                scroll = surface.scroll
                assert scroll > 0
                assert "➤ /cop" in surface.previous.row_text(22)

                start = output.tell()
                source.send_bytes(b"\x1b[O\x1b[I")
                await wait_for_output("\x1b[2J", start)
                assert "Esc close" in output.getvalue()[start:]
                assert "➤ /cop" in surface.previous.row_text(22)
                assert surface.scroll == scroll
                assert app.draft.text == "/cop"

                start = output.tell()
                source.send_bytes(b"\x7f\x7f\x7f\x7frascunho")
                await wait_for_output("rascunho", start)
                assert "━ Ready ━" in surface.previous.row_text(22)
                assert "➤ rascunho" in surface.previous.row_text(23)
                assert not any(
                    "/cop" in surface.previous.row_text(y) for y in range(24)
                )
            finally:
                keys.stop()
                app.closed.set()
                await painter

    assert "\x1b[?1004h" in output.getvalue()
    assert "\x1b[?1004l" in output.getvalue()


@pytest.mark.asyncio
async def test_system_clipboard_command_receives_unicode_without_using_desktop(
    monkeypatch, tmp_path
):
    import sys

    from msgflux.tui.terminal import clipboard

    target = tmp_path / "clipboard"
    code = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_bytes(sys.stdin.buffer.read())"
    candidates = (
        ((str(tmp_path / "missing"),), "utf-8"),
        ((sys.executable, "-c", code, str(target)), "utf-8"),
    )
    monkeypatch.setattr(clipboard, "_commands", lambda: candidates)
    assert await clipboard.copy_to_system("Resposta com acentuação")
    assert target.read_text() == "Resposta com acentuação"


def test_slash_menu_keeps_descriptions_in_one_column_when_scrolling():
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from termflow.live import Rect, ScreenBuffer

    from msgflux.tui.rendering.surface import Surface

    surface = Surface(StringIO(), "#ffc300")
    matches = (
        ("/permissions ", "Change permissions"),
        ("/new ", "Create thread"),
        ("/status ", "Show thread"),
    )
    frame = ScreenBuffer(40, 2)
    region = frame.region(Rect(0, 0, 40, 2))
    surface.menu(region, matches, 0, 0, 2)
    column = frame.row_text(0).index("Change permissions")
    assert frame.row_text(1).index("Create thread") == column

    surface.menu(region, matches, 2, 0, 2)
    assert frame.row_text(0).index("Create thread") == column
    assert frame.row_text(1).index("Show thread") == column

    narrow = ScreenBuffer(12, 2)
    surface.menu(narrow.region(Rect(0, 0, 12, 2)), matches, 2, 0, 2)
    assert narrow.row_text(0).strip() == "/new"
    assert narrow.row_text(1).strip() == "/status"


def test_wide_markdown_table_keeps_the_rightmost_column():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from termflow.ansi import fg_color, visible_length

    from msgflux.tui.rendering.markdown import markdown_rows

    markdown = (
        "| Alpha | Beta | Gamma | Delta |\n"
        "| --- | --- | --- | --- |\n"
        "| Long value in first cell | B | C | Last value |\n\n"
        "- Another item\n\n"
        "```text\nplain\n```"
    )
    rows = markdown_rows(markdown, 22, "#ffc300")
    assert all(visible_length(row) <= 22 for row in rows)
    assert any("Last" in row for row in rows)
    border = fg_color("#D99B00")
    assert any(f"{border}┌" in row for row in rows)
    assert any(f"{border}│" in row for row in rows)
    assert any(f"{border}└" in row for row in rows)
    assert sum(f"{border}─" in row for row in rows) == 2
    assert any(f"{border}•" in row and "Another" in row for row in rows)
    ordered = markdown_rows("1. Ordered item", 22, "#ffc300")
    assert any(f"{border} 1." in row and "Ordered item" in row for row in ordered)


@pytest.mark.asyncio
async def test_file_links_open_and_close_independent_previews(tmp_path):
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from termflow.live import DEFAULT

    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    first = tmp_path / "User guide.md"
    second = tmp_path / "source.py"
    first.write_text("### Guide heading\n\n" + "first file\n\n" * 30)
    second.write_text('def message():\n    return "second file"\n')
    thread = ServiceThread("thread", "main", str(tmp_path))
    surface = Surface(StringIO(), "#ffc300")
    app = App(TerminalSession(None, thread), surface)
    relative_uri = "User%20guide.md"
    app.transcript.add("assistant", f"[Guide]({relative_uri})\n\n{second.as_uri()}")

    def paint():
        surface.paint(
            app.transcript,
            app.draft.document,
            thread,
            "Ready",
            (90, 20),
            panel=app.panel,
        )

    def mouse(button, x, y, suffix="M"):
        app.key("mouse", f"\x1b[<{button};{x + 1};{y + 1}{suffix}")

    async def open_link(path):
        paint()
        x, y = next(
            (left, row)
            for row, links in surface.link_rows.items()
            for left, right, uri in links
            if uri == (relative_uri if path == first else path.as_uri())
            and left < right
        )
        mouse(0, x, y)
        mouse(0, x, y, "m")
        await app.submission

    await open_link(first)
    paint()
    content = surface.panel_content_rect
    path_text = "".join(
        surface.previous.row_text(row)[content.x : content.x + content.width]
        for row in range(max(surface.panel_tabs) + 2, content.y)
    )
    assert content.y > 3
    assert path_text.rstrip() == str(first)
    heading = next(
        row for row in range(20) if "Guide heading" in surface.previous.row_text(row)
    )
    assert "###" not in surface.previous.row_text(heading)
    assert 0x98FB98 in surface.previous.fg[heading * 90 : (heading + 1) * 90]
    mouse(0, content.x, content.y)
    mouse(0, content.x, content.y, "m")
    app.key("pagedown", "")
    assert app.panel.current.scroll == surface.panel_page
    app.key("pageup", "")
    assert app.panel.current.scroll == 0
    mouse(0, 1, 0)
    app.key("pageup", "")
    assert surface.scroll == surface.page
    assert app.panel.current.scroll == 0
    paint()
    bar = surface.panel_scrollbar
    mouse(0, bar.x, bar.top + bar.height - 1)
    mouse(0, bar.x, bar.top + bar.height - 1, "m")
    assert app.panel.current.scroll == bar.maximum
    paint()
    bar = surface.panel_scrollbar
    mouse(0, bar.x, bar.thumb)
    mouse(32, bar.x, bar.top)
    mouse(0, bar.x, bar.top, "m")
    assert app.panel.current.scroll == 0
    paint()
    mouse(65, surface.panel_rect.x + 2, 6)
    assert app.panel.current.scroll == 3
    await open_link(second)
    paint()
    assert any("second file" in surface.previous.row_text(y) for y in range(20))
    code = next(
        row for row in range(20) if "def message" in surface.previous.row_text(row)
    )
    column = surface.previous.row_text(code).index("def message")
    assert surface.previous.fg[code * 90 + column] != DEFAULT
    normal = surface.panel_rect.width
    mouse(0, surface.panel_rect.x + surface.panel_rect.width - 4, 0)
    paint()
    assert surface.panel_rect.width > normal
    assert surface.panel_rect.x > 0
    assert surface.panel_rect.x + surface.panel_rect.width == 90
    assert app.panel.current.key == second.as_uri()
    mouse(0, surface.panel_rect.x + surface.panel_rect.width - 4, 0)
    paint()
    assert surface.panel_rect.width == normal
    mouse(0, surface.panel_rect.x, 5)
    mouse(32, 35, 5)
    paint()
    assert surface.panel_rect.x == 35
    mouse(0, 30, 5, "m")
    paint()
    assert surface.panel_rect.x == 30
    mouse(0, surface.panel_rect.x + 2, min(surface.panel_tabs))
    assert app.panel.current.key == first.as_uri()
    assert app.panel.current.scroll == 3
    await open_link(first)
    assert len(app.panel.tabs) == 2
    paint()
    mouse(
        0, surface.panel_rect.x + surface.panel_rect.width - 2, min(surface.panel_tabs)
    )
    paint()
    assert app.panel.current.key == second.as_uri()
    mouse(
        0, surface.panel_rect.x + surface.panel_rect.width - 2, min(surface.panel_tabs)
    )
    paint()
    assert surface.panel_rect is None


@pytest.mark.asyncio
async def test_missing_panel_file_flashes_its_full_path(tmp_path):
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    thread = ServiceThread("thread", "main", str(tmp_path))
    surface = Surface(StringIO(), "#ffc300")
    app = App(TerminalSession(None, thread), surface)
    app.snapshot(SnapshotRecord("thread"))
    path = tmp_path / ("missing-directory/" * 4) / "filename.py"
    uri = "file:" + str(path.relative_to(tmp_path))
    await app.open_panel(app.panel_opener(uri), uri)
    assert app.ready and not app.notice and not app.panel

    def paint(now, width):
        status = app.status(now)
        surface.paint(
            app.transcript,
            app.draft.document,
            thread,
            status,
            (width, 16),
            wrap_status=bool(app.flash_notice),
        )
        return [surface.previous.row_text(y).strip() for y in range(16)]

    notice = f"No such file or directory: {path}"
    active = app.flash_until - 1
    assert paint(active, len(notice) + 8)[-1] == notice

    lines = paint(active, len(notice) - 10)
    assert lines[-2].startswith("No such file or directory: /")
    assert "".join(lines[-2:]) == notice

    lines = paint(active, 40)
    assert lines[-2].startswith("No such file or directory: /")
    assert lines[-1].endswith("…")
    assert all("filename.py" not in line for line in paint(app.flash_until, 60))
    assert app.status(app.flash_until) == "Ready"


@pytest.mark.asyncio
async def test_file_preview_selects_source_and_follows_changes(tmp_path, monkeypatch):
    import asyncio
    from io import StringIO
    from termflow.live.buffer import REVERSE

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    path = tmp_path / "guide.md"
    path.write_text("\n".join(f"### Item {i}" for i in range(1, 35)))
    uri = f"{path.as_uri()}#L16-L18"
    thread = ServiceThread("thread", "main")
    surface = Surface(StringIO(), "#ffc300")
    app = App(TerminalSession(None, thread), surface)
    clipboard = AsyncMock(return_value=True)
    monkeypatch.setattr("msgflux.tui.commands.copy_to_system", clipboard)
    app.transcript.add("assistant", f"[Edit guide]({uri})")

    def paint():
        surface.paint(
            app.transcript,
            app.draft.document,
            thread,
            "Ready",
            (90, 20),
            panel=app.panel,
        )

    def mouse(button, x, y, suffix="M"):
        app.key("mouse", f"\x1b[<{button};{x + 1};{y + 1}{suffix}")

    paint()
    x, y = next(
        (left, row)
        for row, links in surface.link_rows.items()
        for left, _, target in links
        if target == uri
    )
    mouse(0, x, y)
    mouse(0, x, y, "m")
    await app.submission
    paint()
    rect = surface.panel_content_rect
    assert "### Item 16" in surface.previous.row_text(rect.y)
    assert "Line 16" in surface.previous.row_text(19)
    left = rect.x + len("### ")
    right = left + len("Item 16") - 1
    mouse(0, left, rect.y)
    mouse(32, right, rect.y)
    mouse(0, right, rect.y, "m")
    paint()
    assert surface.previous.attrs[rect.y * 90 + left] & REVERSE
    mouse(2, right, rect.y)
    await app.submission
    clipboard.assert_awaited_once_with("Item 16")

    watcher = asyncio.create_task(app.watch_panels())
    try:
        replacement = tmp_path / "new.md"
        replacement.write_text(path.read_text().replace("Item 16", "Updated 16"))
        replacement.replace(path)
        async with asyncio.timeout(3):
            while True:
                paint()
                if "### Updated 16" in surface.previous.row_text(
                    surface.panel_content_rect.y
                ):
                    break
                await asyncio.sleep(0.01)
        paint()
        assert "### Updated 16" in surface.previous.row_text(
            surface.panel_content_rect.y
        )
        assert surface.selected_text() == ""
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)


def test_render_failure_keeps_table_text_visible(monkeypatch):
    from io import StringIO
    from unittest.mock import Mock

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document

    from msgflux.tui.rendering.surface import Surface

    renderer = Mock(side_effect=ValueError("invalid renderer state"))
    monkeypatch.setattr("msgflux.tui.rendering.markdown._MarkdownRenderer", renderer)
    transcript = Transcript()
    text = "| Header | Other |\n| --- | --- |\n| Saved cell | Value |"
    transcript.snapshot(
        SnapshotRecord("thread", messages=({"role": "assistant", "content": text},))
    )
    surface = Surface(StringIO(), "#ffc300")
    surface.paint(
        transcript, Document(), ServiceThread("thread", "main"), "Ready", (80, 15)
    )

    assert any(
        "Saved cell" in surface.previous.row_text(y)
        for y in range(surface.previous.height)
    )
    renderer.assert_called_once()


@pytest.mark.asyncio
async def test_painter_displays_each_answer_delta_and_formats_after_message_end(
    monkeypatch,
):
    import asyncio
    from io import StringIO
    from unittest.mock import Mock

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.markdown import _MarkdownRenderer
    from msgflux.tui.rendering.surface import Surface

    output = StringIO()
    surface = Surface(output, "#ffc300")
    monkeypatch.setattr(surface, "dimensions", lambda: (80, 24))
    renderer = Mock(wraps=_MarkdownRenderer)
    monkeypatch.setattr("msgflux.tui.rendering.markdown._MarkdownRenderer", renderer)
    app = App(TerminalSession(None, ServiceThread("thread", "main")), surface)
    app.snapshot(SnapshotRecord("thread"))

    def send(kind, data):
        app.event(EventRecord(kind, "", data, "run", ("agent:main",)))

    async def wait_for_output(marker):
        async with asyncio.timeout(2):
            while marker not in output.getvalue():
                await asyncio.sleep(0.01)

    painter = asyncio.create_task(app.paint())
    try:
        send("run.start", {})
        send("reasoning.delta", {"delta": "Checking alternatives"})
        await wait_for_output("◇ Checking alternatives")
        frame = surface.previous
        row = next(
            y
            for y in range(frame.height)
            if "Checking alternatives" in frame.row_text(y)
        )
        glyph = frame.row_text(row).index("◇")
        assert frame.fg[row * frame.width + glyph] == 0x909090

        send("message.delta", {"delta": "**Opening chunk**"})
        await wait_for_output("**Opening chunk**")
        send("message.delta", {"delta": "\n\nSecond paragraph"})
        await wait_for_output("Second paragraph")
        renderer.assert_not_called()

        send("message.end", {"content": "**Opening chunk**\n\nSecond paragraph"})
        async with asyncio.timeout(2):
            while not renderer.called:
                await asyncio.sleep(0.01)
        renderer.assert_called_once()
        assert not any(
            "**Opening chunk**" in surface.previous.row_text(y) for y in range(24)
        )
        assert app.transcript.latest_answer() == "**Opening chunk**\n\nSecond paragraph"
    finally:
        app.closed.set()
        await painter


def test_header_shows_model_and_activity_and_composer_uses_terminal_background():
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document
    from termflow.live import DEFAULT

    from msgflux.tui.rendering.surface import Surface

    surface = Surface(StringIO(), "#ffc300")
    thread = ServiceThread(
        "hidden-thread", "hidden-agent", "/hidden", model="provider/model"
    )
    surface.paint(Transcript(), Document("draft"), thread, "", (64, 12), animation="⠋")
    frame = surface.previous
    title = frame.row_text(0)
    assert "mfx" in title and "⠋" in title and "provider/model" in title
    assert "hidden" not in title
    row = next(y for y in range(frame.height) if "draft" in frame.row_text(y))
    assert "━" in frame.row_text(row - 1)
    assert "━" not in frame.row_text(row + 1)
    assert set(frame.bg[row * frame.width : (row + 1) * frame.width]) == {DEFAULT}


@pytest.mark.asyncio
async def test_header_animates_while_the_agent_is_running():
    import asyncio
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface

    surface = Surface(StringIO(), "#ffc300")
    app = App(TerminalSession(None, ServiceThread("thread", "main")), surface)
    app.notice = ""
    app.transcript.run_status = "Running"
    frames = set()
    painter = asyncio.create_task(app.paint())
    try:
        async with asyncio.timeout(2):
            while len(frames) < 2:
                if surface.previous is not None:
                    frames.add(surface.previous.row_text(0))
                await asyncio.sleep(0.02)
            app.transcript.run_status = ""
            app.dirty = True
            while "mfx  default model" not in surface.previous.row_text(0):
                await asyncio.sleep(0.02)
    finally:
        app.closed.set()
        await painter


@pytest.mark.asyncio
async def test_scroll_waits_for_a_nonblocking_terminal_without_losing_frame_bytes():
    import asyncio
    import os
    import random
    from contextlib import suppress
    from io import StringIO

    if os.name != "posix":
        pytest.skip("The terminal writer uses POSIX descriptor readiness")
    import pty
    import tty

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document

    from msgflux.tui.rendering.surface import Surface

    transcript = Transcript()
    rng = random.Random(1)  # noqa: S311 - deterministic transcript fixture
    for _ in range(240):
        transcript.add(
            "assistant", "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=235))
        )
    thread = ServiceThread("thread", "main")

    def draw(surface):
        surface.paint(transcript, Document(), thread, "", (260, 160))

    expected = StringIO()
    reference = Surface(expected, "#ffc300")
    async with reference.opened():
        draw(reference)
        reference.scroll += reference.page
        draw(reference)

    master, slave = pty.openpty()
    actual = bytearray()
    os.set_blocking(master, False)
    os.set_blocking(slave, False)
    tty.setraw(slave)

    def collect():
        while True:
            try:
                actual.extend(os.read(master, 65536))
            except BlockingIOError:
                return

    async def drain_with_reader(task):
        try:
            async with asyncio.timeout(5):
                while not task.done():
                    collect()
                    await asyncio.sleep(0)
                await task
                collect()
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    try:
        with os.fdopen(slave, "w", encoding="utf-8") as terminal:
            surface = Surface(terminal, "#ffc300")
            async with surface.opened():
                draw(surface)
                await drain_with_reader(asyncio.create_task(surface.drain()))
                surface.scroll += surface.page
                draw(surface)
                writer = asyncio.create_task(surface.drain())
                await asyncio.sleep(0)
                assert not writer.done()
                await drain_with_reader(writer)
            assert not os.get_blocking(terminal.fileno())
            collect()
            assert actual == expected.getvalue().encode()
    finally:
        os.close(master)


@pytest.mark.parametrize("status", ["Ready", "Running"])
def test_run_status_is_embedded_in_the_prompt_separator(status):
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document
    from termflow.live.buffer import BOLD

    from msgflux.tui.rendering.surface import Surface

    surface = Surface(StringIO(), "#ffc300")
    thread = ServiceThread("thread", "main")
    surface.paint(Transcript(), Document("draft"), thread, status, (70, 12))
    frame = surface.previous
    assert f"━ {status} ━" in frame.row_text(10)
    start = frame.row_text(10).index("━")
    assert frame.fg[10 * frame.width + start] == 0xFFFFFF
    label = 10 * frame.width + frame.row_text(10).index(status)
    assert all(attrs & BOLD for attrs in frame.attrs[label : label + len(status)])
    assert "➤ draft" in frame.row_text(11)

    surface.paint(
        Transcript(),
        Document("draft"),
        thread,
        status,
        (70, 12),
        status_bars=("", "extension"),
    )
    frame = surface.previous
    assert f"━ {status} ━" in frame.row_text(9)
    assert "draft" in frame.row_text(10)
    assert "extension" in frame.row_text(11)


@pytest.mark.asyncio
async def test_delta_redraw_coalesces_without_skipping_observers(caplog):
    from io import StringIO

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.rendering.surface import Surface
    from msgflux.utils.time import utc_now_isoformat

    app = App(
        TerminalSession(None, ServiceThread("thread", "main")),
        Surface(StringIO(), "#ffc300"),
    )
    app.dirty = False
    seen = []
    app.registry.register_observer(lambda ctx: seen.append(ctx.event))
    records = [
        EventRecord(
            "message.delta",
            utc_now_isoformat(),
            {"delta": part},
            "run",
            ("agent:main",),
        )
        for part in ("one", "two")
    ]
    with caplog.at_level("DEBUG", logger="msgflux.tui.latency"):
        for record in records:
            app.event(record)
        assert app.dirty and seen == records

        async def finish():
            app.closed.set()

        app.surface.drain = finish
        await app.paint()
    assert not app.dirty
    assert caplog.text.count("message.delta delivery_ms=") == 1
    assert "total_ms=" in caplog.text
