"""Durable thread titles and their terminal presentation."""

import sqlite3
from contextlib import closing
from io import StringIO
from unittest.mock import AsyncMock

import httpx2
import pytest

from msgflux.runtime.service import (
    AgentService,
    ServiceConflictError,
    SQLiteServiceStore,
)
from msgflux.runtime.service.http import AgentServiceClient, AgentServiceHTTPError
from msgflux.runtime.service.http.app import create_service_app
from msgflux.runtime.service.records import ServiceThread


@pytest.mark.asyncio
async def test_thread_title_migrates_and_persists_without_loading_an_agent(tmp_path):
    path = tmp_path / "service.sqlite3"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE service_threads (thread_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL)"
        )
        connection.execute("INSERT INTO service_threads VALUES ('thread', 'main')")

    def factory(_thread):
        pytest.fail("Titles must not load an Agent")

    for expected in (None, "Revisão do streaming"):
        store = SQLiteServiceStore(path)
        service = AgentService(store=store)
        service.register("main", factory)
        transport = httpx2.ASGITransport(app=create_service_app(service, token="test"))
        try:
            async with httpx2.AsyncClient(transport=transport) as http:
                client = AgentServiceClient("http://test", token="test", client=http)
                thread = await client.open_thread(thread_id="thread")
                assert thread.title == expected
                if expected is None:
                    named = await client.set_thread_title(
                        "thread", "  Revisão do streaming  "
                    )
                    assert named.title == "Revisão do streaming"
                    with pytest.raises(AgentServiceHTTPError) as invalid:
                        await client.set_thread_title("thread", "inject\x1b]0;title")
                    assert invalid.value.status_code == 422
                    with pytest.raises(ServiceConflictError):
                        await client.open_thread(thread_id="thread", interactive=False)
                    assert (await client.threads()) == (named,)
                    assert (await client.thread_previews()).threads == (named,)
                else:
                    cleared = await client.set_thread_title("thread", None)
                    assert cleared.title is None
                    assert (await client.open_thread(thread_id="thread")) == cleared
        finally:
            await service.aclose()
            store.close()


@pytest.mark.asyncio
async def test_slash_title_updates_terminal_and_resumed_thread():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.dialogs.thread_picker import ThreadPicker
    from msgflux.tui.rendering.surface import Surface

    output = StringIO()
    surface = Surface(output, "#ffc300")
    initial = ServiceThread("thread", "main", "/project")
    named = ServiceThread("thread", "main", "/project", title="Revisão do streaming")
    client = AsyncMock()
    client.set_thread_title.side_effect = [named, initial]
    client.open_thread.return_value = named
    app = App(TerminalSession(client, initial), surface)

    async def command(text):
        app.key("paste", text)
        app.key("enter", "")
        await app.submission

    def paint():
        surface.paint(app.transcript, app.draft, app.session.thread, "Ready", (80, 20))

    async with surface.opened():
        await command("/title Revisão do streaming")
        paint()
        assert "\x1b[22;0t\x1b]0;Revisão do streaming\x1b\\" in output.getvalue()
        assert app.session.thread == named

        picker = ThreadPicker((initial, named), initial.thread_id)
        picker.enter()
        picker.filter("revisão")
        assert picker.selected == named

        await command("/title --clear")
        paint()
        client.set_thread_title.assert_awaited_with("thread", None)
        assert output.getvalue().count("\x1b[23;0t") == 1

        await app.open_thread(thread_id="thread")
        paint()
        assert output.getvalue().count("\x1b]0;Revisão do streaming\x1b\\") == 2

    assert output.getvalue().count("\x1b[23;0t") == 2
