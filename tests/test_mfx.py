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
    assert transcript.streaming == {("run", source): ["First", " second"]}

    transcript.event(
        EventRecord("message.end", "", {"content": "First second"}, "run", source)
    )
    transcript.event(EventRecord("run.end", "", {}, "run", source))
    assert [(item.role, item.text) for item in transcript.messages] == [
        ("user", "Question"),
        ("assistant", "First second"),
    ]
    assert not transcript.streaming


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

    client = AsyncMock()
    client.open_thread.return_value = ServiceThread("new-thread", "main")
    app = App(TerminalSession(client, ServiceThread("thread", "main")), AsyncMock())
    app.transcript.add("assistant", "previous message")

    app.key("/", "/")
    app.key("down", "")
    app.key("down", "")
    app.key("enter", "")
    await app.submission
    assert not app.transcript.messages
    assert app.draft.text == ""

    for key in "/ne":
        app.key(key, key)
    app.key("enter", "")
    await app.submission
    assert app.session.thread.thread_id == "new-thread"

    for key in "/thread":
        app.key(key, key)
    app.key("enter", "")
    assert app.draft.text == "/thread "
    assert app.submission is None


@pytest.mark.asyncio
async def test_status_bars_refresh_while_the_terminal_is_idle():
    import asyncio
    from io import StringIO
    from itertools import cycle

    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.surface import Surface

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
                1
            ):
                await asyncio.sleep(0.01)
        assert "Alpha" in output.getvalue()
        assert "Agent main" in surface.previous.row_text(surface.previous.height - 1)
        assert "Omega" in surface.previous.row_text(1)
    finally:
        app.closed.set()
        await painter
