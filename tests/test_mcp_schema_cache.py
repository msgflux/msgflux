"""Tool metadata survives restarts. Connection leases cover actual calls."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from msgflux.nn import Agent, MCPServerRef
from msgflux.protocols.mcp import MCPContent, MCPTool, MCPToolResult
from msgflux.runtime.service import (
    AgentService,
    AgentSession,
    ServiceConflictError,
    SQLiteServiceStore,
    mcp_registry,
)

pytestmark = pytest.mark.asyncio


@pytest.fixture
def clients(monkeypatch):
    instances = []

    def create(config):
        client = AsyncMock()
        instances.append(client)
        client.list_tools.return_value = [
            MCPTool("reply", "Reply", {"properties": {"from": {"type": "string"}}})
        ]
        client.call_tool.return_value = MCPToolResult([MCPContent("text", text="ok")])
        return client

    monkeypatch.setattr(mcp_registry, "create_mcp_client", create)
    return instances


def _session(thread):
    return AgentSession(
        Agent(
            name="alice",
            model=SimpleNamespace(model_type="chat_completion"),
            mcp_servers=[
                MCPServerRef(
                    "board", tool_config={"reply": {"bind": {"from": "alice"}}}
                )
            ],
        )
    )


async def test_session_after_restart_discovers_from_cache_and_calls_on_demand(
    clients, tmp_path
):
    path = tmp_path / "state.db"
    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    await service.mcp_registry.add(
        {"name": "board", "command": "example", "schema_cache": True}
    )
    await service.mcp_registry.connect("board")
    await service.aclose()
    store.close()
    assert len(clients) == 1

    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    service.register("alice", _session)
    try:
        await service.start()
        thread = await service.open_thread("alice")
        lease = await service.acquire_session(thread.thread_id)
        try:
            tool = lease.session.agent.tool_library.library["board__reply"]
            assert tool.get_json_schema()["function"]["parameters"]["properties"] == {}
            assert len(clients) == 1
            assert service.mcp_registry.list()[0]["status"] == "disconnected"
            assert await asyncio.gather(tool.aforward(), tool.aforward()) == [
                "ok",
                "ok",
            ]
            assert len(clients) == 2
            clients[-1].list_tools.assert_awaited_once()
            clients[-1].call_tool.assert_awaited_with("reply", {"from": "alice"})
            await service.mcp_registry.disconnect("board")
            assert await asyncio.to_thread(tool.forward) == "ok"
            assert len(clients) == 3
        finally:
            await lease.aclose()
    finally:
        await service.aclose()
        store.close()


@pytest.mark.parametrize("scope", ["thread", "workspace"])
async def test_catalog_scope_expiry_and_removal(clients, scope, monkeypatch):
    store = SQLiteServiceStore()
    registry = mcp_registry.MCPRegistry(store=store)
    config = {
        "name": "files",
        "command": "demo",
        "scope": scope,
        "schema_cache": True,
        "schema_ttl": 60,
    }
    await registry.add(config)
    now = 100
    monkeypatch.setattr(mcp_registry, "time", lambda: now)

    def catalog(identity):
        return registry.tool_lease("files", **{scope + "_id": identity})

    try:
        with pytest.raises(ValueError, match="identity"):
            async with registry.tool_lease("files"):
                pass
        async with catalog("one") as old:
            async with catalog("one"):
                assert len(clients) == 1
            async with catalog("two"):
                assert len(clients) == 2
            now += 61
            async with catalog("one"):
                assert len(clients) == 3
            await registry.remove("files")
            await registry.add(config)
            with pytest.raises(ServiceConflictError, match="replaced"):
                async with old.acquire():
                    pass
            async with catalog("one"):
                assert len(clients) == 4
    finally:
        await registry.aclose()
        store.close()


async def test_changed_schema_fails_closed_and_refreshes_snapshot(clients, monkeypatch):
    store = SQLiteServiceStore()
    registry = mcp_registry.MCPRegistry(store=store)
    await registry.add({"name": "files", "command": "demo", "schema_cache": True})
    try:
        async with registry.tool_lease("files") as old:
            await registry.disconnect("files")
            original = mcp_registry.create_mcp_client

            def changed(config):
                client = original(config)
                client.list_tools.return_value = []
                return client

            monkeypatch.setattr(mcp_registry, "create_mcp_client", changed)
            with pytest.raises(ServiceConflictError, match="catalog changed"):
                async with old.acquire():
                    pass
            clients[-1].call_tool.assert_not_awaited()
            await registry.disconnect("files")
            async with registry.tool_lease("files") as fresh:
                assert fresh.tools == ()
                assert len(clients) == 2
    finally:
        await registry.aclose()
        store.close()
