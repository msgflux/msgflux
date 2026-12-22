"""Live workspace policies remain thread-local and clip each operation."""

import asyncio

import pytest
from unittest.mock import Mock

from msgflux.nn import Agent
from msgflux.runtime.context import (
    ExecutionScope,
    execution_context,
    get_execution_scope,
)
from msgflux.runtime.event_hub import get_event_hub
from msgflux.runtime.events import EventType
from msgflux.runtime.permissions import PermissionSet, require_permissions
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.workspace.api import AgentWorkspace


def _agent(name, workspace):
    model = Mock()
    model.model_type = "chat_completion"
    return Agent(name=name, model=model, workspace=workspace)


def _scope(thread_id, workspace, permissions=None):
    return ExecutionScope(
        thread_id=thread_id,
        workspace=workspace,
        permissions=permissions,
    )


@pytest.mark.asyncio
async def test_cached_policy_decodes_only_new_external_revisions(tmp_path, monkeypatch):
    workspace = AgentWorkspace.local(tmp_path)
    path = tmp_path / "journal.sqlite3"
    store = SQLiteServiceStore(path)
    writer = SQLiteServiceStore(path)
    service = AgentService(store=store)
    service.register("assistant", lambda _: AgentSession(_agent("external", workspace)))
    try:
        await service.open_thread("assistant", thread_id="external")
        initial = await service.workspace_policy("external")
        first = writer.update_workspace_policy(initial, expected_revision=0)
        assert (await service.workspace_policy("external")).revision == first.revision
        decode = Mock(wraps=store._workspace_policy)
        monkeypatch.setattr(store, "_workspace_policy", decode)
        assert (await service.workspace_policy("external")).revision == first.revision
        decode.assert_not_called()
        second = writer.update_workspace_policy(first, expected_revision=first.revision)
        assert (await service.workspace_policy("external")).revision == second.revision
        decode.assert_called_once()
        writer.delete_thread("external")
        with pytest.raises(KeyError):
            await service.acquire_session("external")
    finally:
        await service.aclose()
        writer.close()
        store.close()


@pytest.mark.asyncio
async def test_cached_policy_rechecks_deleted_thread_without_loading_binding(
    tmp_path, monkeypatch
):
    workspace = AgentWorkspace.local(tmp_path)
    service = AgentService(store=SQLiteServiceStore())
    service.register(
        "assistant", lambda _: AgentSession(_agent("cached-policy", workspace))
    )
    try:
        thread = await service.open_thread("assistant", thread_id="cached-thread")
        lease = await service.acquire_session(thread.thread_id)
        await lease.aclose()
        lookup = Mock(wraps=service.store.thread)
        monkeypatch.setattr(service.store, "thread", lookup)
        lease = await service.acquire_session(thread.thread_id)
        await lease.aclose()
        service.store.delete_thread(thread.thread_id)
        with pytest.raises(KeyError):
            await service.acquire_session(thread.thread_id)
        lookup.assert_not_called()
    finally:
        await service.aclose()
        service.store.close()


@pytest.mark.asyncio
async def test_service_policy_change_clips_permissions_inside_an_active_scope(tmp_path):
    workspace = AgentWorkspace.local(tmp_path)
    agent = _agent("live-policy", workspace)
    service = AgentService(store=SQLiteServiceStore())
    service.register("assistant", lambda _thread: AgentSession(agent))
    try:
        thread = await service.open_thread("assistant", thread_id="live-thread")
        lease = await service.acquire_session(thread.thread_id)
        session = lease.session
        scope = session.scope(thread.thread_id, run_id="live-run")
        try:
            with session.context(scope):
                require_permissions(("filesystem.write",))
                await service.update_workspace_policy(
                    thread.thread_id, permissions="read-only"
                )
                assert (
                    "filesystem.write" not in get_execution_scope().permissions.grants
                )
                with pytest.raises(PermissionError, match=r"filesystem\.write"):
                    require_permissions(("filesystem.write",))

                await service.update_workspace_policy(
                    thread.thread_id, permissions="full-access"
                )
                require_permissions(("filesystem.write",))
        finally:
            await lease.aclose()
    finally:
        await service.aclose()
        workspace.require_active()
        service.store.close()


@pytest.mark.asyncio
async def test_borrowed_workspace_policy_state_is_isolated_by_thread(tmp_path):
    workspace = AgentWorkspace.local(tmp_path)
    agents = {}

    def factory(thread):
        agent = _agent(f"agent-{thread.thread_id}", workspace)
        agents[thread.thread_id] = agent
        return AgentSession(agent)

    service = AgentService(store=SQLiteServiceStore())
    service.register("assistant", factory)
    try:
        first = await service.open_thread("assistant", thread_id="policy-one")
        second = await service.open_thread("assistant", thread_id="policy-two")
        first_lease = await service.acquire_session(first.thread_id)
        second_lease = await service.acquire_session(second.thread_id)
        first_session = first_lease.session
        second_session = second_lease.session
        assert agents[first.thread_id].workspace.shares_environment(workspace)
        assert agents[second.thread_id].workspace.shares_environment(workspace)

        try:
            await service.update_workspace_policy(
                first.thread_id, permissions="read-only"
            )
            with first_session.context(first_session.scope(first.thread_id)):
                with pytest.raises(PermissionError, match=r"filesystem\.write"):
                    require_permissions(("filesystem.write",))
            with second_session.context(second_session.scope(second.thread_id)):
                require_permissions(("filesystem.write",))
        finally:
            await first_lease.aclose()
            await second_lease.aclose()
    finally:
        await service.aclose()
        workspace.require_active()
        service.store.close()


@pytest.mark.asyncio
async def test_service_policy_update_is_observable_without_phantom_live_run(tmp_path):
    workspace = AgentWorkspace.local(tmp_path)
    agent = _agent("policy-watch", workspace)
    service = AgentService(store=SQLiteServiceStore())
    service.register("assistant", lambda _thread: AgentSession(agent))
    try:
        thread = await service.open_thread("assistant", thread_id="policy-watch-thread")
        async with service.watch(thread.thread_id) as watcher:
            assert watcher.snapshot.active_run is None
            await service.update_workspace_policy(
                thread.thread_id, permissions="read-only"
            )
            event = await asyncio.wait_for(anext(watcher), timeout=5)
            assert event.type == EventType.WORKSPACE_POLICY_UPDATED
            assert event.run_id is None
            state = get_event_hub()._threads[thread.thread_id]
            assert state.runs == {}
            assert not state.active

        assert thread.thread_id not in get_event_hub()._threads
    finally:
        await service.aclose()
        workspace.require_active()
        service.store.close()


@pytest.mark.asyncio
async def test_child_readonly_workspace_ceiling_survives_parent_full_access(tmp_path):
    workspace = AgentWorkspace.local(tmp_path)
    agent = _agent("child-ceiling", workspace)
    service = AgentService(store=SQLiteServiceStore())
    service.register("assistant", lambda _thread: AgentSession(agent))
    try:
        thread = await service.open_thread("assistant", thread_id="child-thread")
        lease = await service.acquire_session(thread.thread_id)
        session = lease.session
        try:
            await service.update_workspace_policy(
                thread.thread_id, permissions="full-access"
            )
            parent_scope = session.scope(thread.thread_id, run_id="parent-run")
            child_workspace = workspace.with_cwd("/child")
            readonly = PermissionSet(frozenset({"filesystem.read", "filesystem.list"}))
            with session.context(parent_scope):
                require_permissions(("filesystem.write",))
                with execution_context(
                    scope=_scope(thread.thread_id, child_workspace, readonly)
                ):
                    assert get_execution_scope().workspace.cwd == "/child"
                    require_permissions(("filesystem.read",))
                    with pytest.raises(PermissionError, match=r"filesystem\.write"):
                        require_permissions(("filesystem.write",))
                require_permissions(("filesystem.write",))
        finally:
            await lease.aclose()
    finally:
        await service.aclose()
        workspace.require_active()
        service.store.close()
