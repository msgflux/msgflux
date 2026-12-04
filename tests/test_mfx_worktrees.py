"""Worktree selection through the MFX composer and picker."""

from io import StringIO
from unittest.mock import AsyncMock

import pytest

from msgflux.runtime.service.records import ServiceThread, ServiceWorktree


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "base", "directory"),
    [
        (None, None, None),
        ("new-directory", "HEAD", "new-directory"),
        ("new-directory --from main", "main", "new-directory"),
        ("--from origin/main", "origin/main", "feat-work"),
    ],
)
async def test_worktree_picker_opens_an_existing_or_new_workspace(
    arguments, base, directory
):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession
    from msgflux.tui.rendering.surface import Surface

    model = "openai/gpt-4.1"
    client = AsyncMock()
    client.list_worktrees.return_value = (ServiceWorktree("/my worktree", "main"),)
    client.create_worktree.return_value = ServiceWorktree("/managed/new", "feat/work")
    target = "/managed/new" if arguments is not None else "/my worktree"
    thread = ServiceThread("old", "main", "/repo", model=model)
    client.open_thread.return_value = ServiceThread("new", "main", target, model=model)
    surface = Surface(StringIO(), "#ffc300")
    app = App(TerminalSession(client, thread, account_name="work"), surface)

    app.key("paste", "/worktree")
    app.key("enter", "")
    await app.submission
    client.list_worktrees.assert_awaited_once_with("old")
    surface.paint(
        app.transcript, app.draft, thread, "Ready", (80, 20), picker=app.picker
    )
    assert "Git worktrees" in surface.previous.row_text(0)

    if arguments is not None:
        app.key("enter", "")
        await app.submission
        assert app.draft.text == "/worktree new "
        app.key("paste", 'feat/work "new directory"')
        app.key("enter", "")
        await app.submission
        client.create_worktree.assert_not_awaited()
        assert "contain whitespace" in app.notice
        app.key("paste", f"/worktree new feat/work {arguments}")
    else:
        app.key("paste", "my worktree")
    app.key("enter", "")
    await app.submission

    if arguments is not None:
        client.create_worktree.assert_awaited_once_with(
            "old", "feat/work", base=base, directory=directory
        )
    else:
        client.create_worktree.assert_not_awaited()
    client.open_thread.assert_awaited_once_with(
        agent_id="main", cwd=target, model=model, account_name="work"
    )
    assert app.session.thread.cwd == target
    assert app.session.account_name == "work"


@pytest.mark.asyncio
async def test_worktree_missing_route_explains_how_to_update_the_daemon():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.runtime.service.http import AgentServiceHTTPError
    from msgflux.tui.app import App
    from msgflux.tui.backend import TerminalSession

    thread = ServiceThread("old", "main", "/repo")
    client = AsyncMock()
    client.threads.return_value = (thread,)
    client.list_worktrees.side_effect = AgentServiceHTTPError(
        "The requested resource was not found", status_code=404, code="not_found"
    )
    app = App(TerminalSession(client, thread), AsyncMock())
    app.key("paste", "/worktree")
    app.key("enter", "")
    await app.submission

    assert "Restart it from the current msgFlux checkout" in app.notice
    assert app.session.thread == thread
    assert app.picker is None
