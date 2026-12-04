"""Thread-aware status information in the service and MFX."""

from io import StringIO
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest

from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime import ExecutionScope
from msgflux.runtime.agent_inbox import AgentInbox, InMemoryAgentInboxStore
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.http import AgentServiceClient, AgentServiceHTTPError
from msgflux.runtime.service.http.app import create_service_app
from msgflux.runtime.service.records import (
    AgentConfiguration,
    AgentInspection,
    EventRecord,
    ServiceThread,
    ThreadStatus,
)
from msgflux.runtime.workspace.policy import WorkspacePolicy
from msgflux.version import __version__


@pytest.mark.asyncio
async def test_thread_status_reads_the_persisted_reasoning_update():
    inbox = AgentInbox(
        store=InMemoryAgentInboxStore(), namespace="main", thread_id="thread"
    )
    model = Mock(
        model_type="chat_completion",
        model_id="deepseek-v4.1-flash",
        provider="opencode-go",
        sampling_run_params={"reasoning_effort": "low"},
        supports_reasoning_effort=lambda: True,
        context_capacity=128_000,
    )
    agent = Agent(
        name="main",
        model=model,
        agent_inbox=inbox,
        checkpoint_store=InMemoryCheckpointStore(),
    )
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add("done")
    agent.generator.forward = Mock(return_value=response)
    store = SQLiteServiceStore()
    service = AgentService(store=store, default_account="work")
    service.register("main", lambda _thread: AgentSession(agent))
    transport = httpx2.ASGITransport(app=create_service_app(service, token="test"))
    try:
        async with httpx2.AsyncClient(transport=transport) as http:
            client = AgentServiceClient("http://test", token="test", client=http)
            await client.open_thread("main", thread_id="thread")
            initial = await client.thread_status("thread")
            assert initial.reasoning_effort == "low"
            assert initial.default_account == "work"
            assert initial.context_capacity == 128_000
            inbox.set_reasoning_effort("high")
            assert (await client.thread_status("thread")).reasoning_effort == "low"
            agent(
                "first",
                scope=ExecutionScope(
                    namespace="main", thread_id="thread", run_id="first"
                ),
            )
            assert (await client.thread_status("thread")).reasoning_effort == "high"
            assert model.sampling_run_params["reasoning_effort"] == "low"
    finally:
        await service.aclose()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("local", [True, False])
async def test_status_aligns_fields_and_uses_root_usage(local):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from termflow.live import DEFAULT, ScreenBuffer

    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering.surface import Surface, _message_rows

    thread = ServiceThread(
        "thread", "main", "/project", model="opencode-go/deepseek-v4.1-flash"
    )
    client = AsyncMock()
    client.thread_status.return_value = ThreadStatus(
        thread.thread_id,
        "default",
        "work",
        "deepseek-v4.1-flash",
        "opencode-go",
        "high",
        128_000,
        WorkspacePolicy(thread.thread_id, ("filesystem.list", "filesystem.read")),
    )
    app = App(
        TerminalSession(client, thread, account_name="other", local=local),
        Surface(StringIO(), "#ffc300"),
    )
    root = ("agent:main",)
    app.event(
        EventRecord(
            "model.response",
            "",
            {
                "usage": {
                    "input_tokens": 1500,
                    "output_tokens": 200,
                    "cached_input_tokens": 1000,
                }
            },
            "run",
            root,
        )
    )
    app.event(
        EventRecord(
            "model.response",
            "",
            {"usage": {"input_tokens": 15}},
            "child",
            (*root, "agent:child"),
        )
    )
    app.draft.text = "/status"
    app.send_draft()
    await app.submission

    message = app.transcript.messages[-1]
    rows = _message_rows(message.role, message.text, 100, "#ffc300")
    frame = ScreenBuffer(100, len(rows))
    region = frame.region()
    for y, row in enumerate(rows):
        region.ansi(0, y, row)
    assert frame.row_text(1).rstrip() == f"MFX (v{__version__})"
    assert frame.fg[100] == DEFAULT
    assert frame.fg[106] == 0x999999
    values = [
        "Local" if local else "Remote",
        "deepseek-v4.1-flash · reasoning high",
        "opencode-go",
        "work",
        "read · approvals never",
        "thread",
        "1,700 / 128,000 tokens · last model call",
        "main",
        "/project",
    ]
    assert [frame.row_text(y)[16:].rstrip() for y in range(2, len(rows) - 1)] == values
    for y in range(2, len(rows) - 1):
        assert frame.fg[y * frame.width] == 0x999999
        assert frame.fg[y * frame.width + 16] == DEFAULT


@pytest.mark.asyncio
async def test_status_on_an_older_daemon_does_not_report_agent_default_as_thread_effort():
    from types import SimpleNamespace

    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.builtin.status import show_status

    client = AsyncMock()
    thread = ServiceThread("thread", "main", model="anthropic/claude")
    client.thread_status.side_effect = AgentServiceHTTPError("missing", status_code=404)
    client.inspect_agent.return_value = AgentInspection(
        "main", True, "work", AgentConfiguration(reasoning_effort="high")
    )
    app = SimpleNamespace(
        session=TerminalSession(client, thread),
        transcript=SimpleNamespace(context_usage=None),
    )
    status = await show_status(app, "", SimpleNamespace(thread=thread))
    assert "claude · reasoning unavailable" in status
    assert "Account         work" in status
