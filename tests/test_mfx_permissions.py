"""Workspace policy selection from the MFX composer."""

import asyncio
from io import StringIO
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest

from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime.context import get_execution_scope
from msgflux.runtime.service import (
    AgentService,
    AgentSession,
    ServiceConflictError,
    SQLiteServiceStore,
)
from msgflux.runtime.service.http import AgentServiceClient, create_service_app
from msgflux.runtime.service.http.session import AgentSessionClient
from msgflux.runtime.service.records import ServiceThread
from msgflux.runtime.workspace.api import AgentWorkspace
from msgflux.runtime.workspace.policy import WorkspacePolicy


def _app(client, thread):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering.surface import Surface

    return App(TerminalSession(client, thread), Surface(StringIO(), "#ffc300"))


async def _command(app, text):
    app.key("paste", text)
    app.key("enter", "")
    await app.submission


@pytest.mark.asyncio
async def test_permissions_picker_controls_the_first_run(tmp_path):
    state = tmp_path / "agent-state"
    workspace = AgentWorkspace.local(tmp_path)
    model = Mock(model_type="chat_completion")
    agent = Agent(name="mfx-policy", model=model, agent_dir=state, workspace=workspace)
    captured = []

    async def respond(*_args, **_kwargs):
        captured.append(get_execution_scope().permissions.grants)
        response = ModelResponse()
        response.set_response_type("text_generation")
        response.add("Done")
        return response

    agent.generator.aforward = AsyncMock(side_effect=respond)
    store = SQLiteServiceStore()
    service = AgentService(store=store)
    service.register("main", lambda _thread: AgentSession(agent))
    server = create_service_app(service, token="test-policy")
    try:
        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=server)
        ) as http:
            client = AgentServiceClient("http://test", token="test-policy", client=http)
            thread = await client.open_thread("main", cwd=tmp_path)
            app = _app(client, thread)
            await _command(app, "/permissions")
            assert app.picker.title.endswith("read, write, execute")
            app.key("down", "")
            app.key("enter", "")
            await app.submission

            entry = app.transcript.messages[-1]
            assert entry.role == "/permissions"
            assert "filesystem.list, filesystem.read" in entry.text
            assert "revision 1" in entry.text
            checkpoints = state / "runtime" / "backend" / "checkpoints.sqlite3"
            assert not checkpoints.exists()
            assert not captured

            await app.session.submit("First prompt", "first")
            session = AgentSessionClient(client, thread)
            result = await asyncio.wait_for(session.wait("first"), timeout=5)
            assert result.status == "completed", result.error
            assert captured == [{"filesystem.list", "filesystem.read"}]
            assert checkpoints.is_file()
    finally:
        await service.aclose()
        await workspace.aclose()
        store.close()


@pytest.mark.asyncio
async def test_permissions_conflict_and_host_limited_full_access():
    thread = ServiceThread("thread", "main")
    client = AsyncMock()
    client.workspace_policy.return_value = WorkspacePolicy(
        thread.thread_id, ("filesystem.read",), approval_policy="on-request", revision=4
    )
    app = _app(client, thread)
    await _command(app, "/permissions")
    app.key("enter", "")
    await app.submission
    assert "Approval policy: on-request" in app.transcript.messages[-1].text
    client.update_workspace_policy.assert_not_awaited()

    client.update_workspace_policy.side_effect = ServiceConflictError(
        "Workspace policy changed"
    )
    await _command(app, "/permissions full-access")
    client.update_workspace_policy.assert_awaited_once_with(
        thread.thread_id, permissions="full-access", expected_revision=4
    )
    assert "Reopen /permissions" in app.transcript.messages[-1].text

    client.update_workspace_policy.side_effect = None
    client.update_workspace_policy.return_value = WorkspacePolicy(
        thread.thread_id, ("filesystem.read",), approval_policy="on-request", revision=5
    )
    await _command(app, "/permissions full-access")
    assert app.transcript.messages[-1].text.splitlines() == [
        "Effective permissions · revision 5",
        "filesystem.read",
        "Approval policy: on-request",
    ]
