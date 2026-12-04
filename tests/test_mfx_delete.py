"""Delete a session through the MFX composer and confirmation picker."""

from io import StringIO
from unittest.mock import AsyncMock

import pytest

from msgflux.runtime.service import ServiceBusyError
from msgflux.runtime.service.records import ServiceThread


@pytest.mark.asyncio
@pytest.mark.parametrize("selection", ["cancel", "delete", "busy"])
async def test_delete_requires_confirmation_and_opens_a_replacement(selection):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering.surface import Surface

    model = "openai/gpt-4.1"
    thread = ServiceThread("original", "main", "/project", model=model)
    replacement = ServiceThread("replacement", "main", "/project", model=model)
    client = AsyncMock()
    client.open_thread.return_value = replacement
    app = App(
        TerminalSession(client, thread, account_name="work", local=True),
        Surface(StringIO(), "#ffc300"),
    )
    app.transcript.add("assistant", "Original history")
    app.key("paste", "/delete")
    app.key("enter", "")
    await app.submission
    client.delete_thread.assert_not_awaited()
    assert app.picker.selected[0] == "Cancel"

    if selection == "busy":
        client.delete_thread.side_effect = ServiceBusyError(
            "The thread has an active run"
        )
    if selection != "cancel":
        app.key("down", "")
    app.key("enter", "")
    await app.submission

    if selection == "cancel":
        client.delete_thread.assert_not_awaited()
    else:
        client.delete_thread.assert_awaited_once_with(thread.thread_id)
    if selection == "delete":
        client.open_thread.assert_awaited_once_with(
            agent_id="main", cwd="/project", model=model, account_name="work"
        )
        assert app.session.thread == replacement
        assert app.session.account_name == "work" and app.session.local
        assert app.transcript.messages[-1].role == "/delete"
        assert "Session deleted" in app.transcript.messages[-1].text
    else:
        client.open_thread.assert_not_awaited()
        assert app.session.thread == thread
        assert app.transcript.messages[-1].text == "Original history"
