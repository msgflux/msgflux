"""Exercise actual stdio process ownership across service restarts."""

import asyncio
import sys

import pytest

from msgflux.runtime.service import AgentService, SQLiteServiceStore

_SERVER = """
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if "id" not in request:
        continue
    method = request["method"]
    with open(sys.argv[1], "a") as calls:
        print(method, file=calls)
    result = {"supportedVersions":["2026-07-28"]} if method == "server/discover" else {"tools":[]}
    print(json.dumps({"jsonrpc":"2.0","id":request["id"],"result":result}), flush=True)
"""


@pytest.mark.asyncio
async def test_lazy_mcp_restores_config_and_shares_one_live_process(tmp_path):
    path = tmp_path / "service.db"
    calls = tmp_path / "calls"
    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    try:
        await service.mcp_registry.add(
            {
                "name": "demo",
                "command": sys.executable,
                "args": ["-c", _SERVER, str(calls)],
            }
        )
    finally:
        await service.aclose()
        store.close()

    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    registry = service.mcp_registry
    try:
        await service.start()
        assert not calls.exists()
        assert registry.list()[0]["name"] == "demo"
        assert _SERVER not in repr(registry.list())

        async def acquire():
            async with registry.lease("demo") as binding:
                return binding.client

        first, second = await asyncio.gather(acquire(), acquire())
        assert first is second
        await registry.connect("demo")
        assert calls.read_text().splitlines() == ["server/discover", "tools/list"]
        await registry.disconnect("demo")
        await registry.remove("demo")
    finally:
        await service.aclose()
        store.close()

    store = SQLiteServiceStore(path)
    try:
        assert store._mcp_servers() == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_scoped_leases_cancel_one_waiter_and_release_on_last_use(monkeypatch):
    from unittest.mock import AsyncMock

    from msgflux.runtime.service import ServiceBusyError, mcp_registry

    gate = asyncio.Event()
    started = asyncio.Event()
    clients = []

    def create(config):
        client = AsyncMock()
        clients.append(client)
        client.list_tools.return_value = []

        async def connect():
            started.set()
            await gate.wait()

        client.connect.side_effect = connect
        return client

    monkeypatch.setattr(mcp_registry, "create_mcp_client", create)
    registry = mcp_registry.MCPRegistry()
    await registry.add({"name": "files", "scope": "workspace", "command": "server"})

    async def borrow():
        async with registry.lease("files", workspace_id="one") as binding:
            return binding.client

    first = asyncio.create_task(borrow())
    await started.wait()
    second = asyncio.create_task(borrow())
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    gate.set()
    async with registry.lease("files", workspace_id="one") as binding:
        assert await second is binding.client
        async with registry.lease("files", workspace_id="two") as other:
            assert other.client is not binding.client
            with pytest.raises(ServiceBusyError):
                await registry.remove("files")
        other.client.disconnect.assert_awaited_once()
        binding.client.disconnect.assert_not_awaited()
    binding.client.disconnect.assert_awaited_once()
    assert len(clients) == 2
    await registry.aclose()


@pytest.mark.asyncio
async def test_failed_eager_server_can_be_repaired_after_restart(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    from msgflux.runtime.service import mcp_registry

    path = tmp_path / "service.db"
    client = AsyncMock()
    client.connect.side_effect = [OSError("offline"), OSError("offline"), None]
    client.list_tools.return_value = []
    monkeypatch.setattr(mcp_registry, "create_mcp_client", lambda _: client)
    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    try:
        with pytest.raises(OSError):
            await service.mcp_registry.add(
                {"name": "remote", "command": "unused", "startup": "eager"}
            )
    finally:
        await service.aclose()
        store.close()

    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    try:
        await service.start()
        assert service.mcp_registry.list()[0]["status"] == "failed"
        await service.mcp_registry.connect("remote")
        assert service.mcp_registry.list()[0]["status"] == "connected"
    finally:
        await service.aclose()
        store.close()
    assert client.disconnect.await_count == 3
