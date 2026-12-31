"""Opt in with MSGFLUX_LIVE_MCP=1 and mcp-server-filesystem on PATH."""

import asyncio
import os


import pytest

from msgflux import Model
from msgflux.accounts import Accounts
from msgflux.nn import Agent, MCPServerRef
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("MSGFLUX_LIVE_MCP") != "1", reason="Live MCP filesystem")
async def test_filesystem_cached_session_starts_process_on_first_call(tmp_path):
    root = tmp_path / "files"
    root.mkdir()
    probe = root / "probe.txt"
    probe.write_text("cached-probe")
    path = tmp_path / "service.db"
    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    try:
        await service.mcp_registry.add(
            {
                "name": "files",
                "command": "mcp-server-filesystem",
                "args": [str(root)],
                "schema_cache": True,
                "idle_timeout": 0.2,
            }
        )
        await service.mcp_registry.connect("files")
    finally:
        await service.aclose()
        store.close()

    store = SQLiteServiceStore(path)
    service = AgentService(store=store)
    account = os.getenv("MSGFLUX_LIVE_ACCOUNT", "default")
    model = Model.chat_completion(
        "opencode-go/deepseek-v4.1-flash",
        credential_resolver=Accounts().resolver("opencode-go", account_name=account),
    )
    service.register(
        "reader",
        lambda _: AgentSession(
            Agent(
                name="reader",
                model=model,
                mcp_servers=[MCPServerRef("files", include_tools=["read_text_file"])],
            )
        ),
    )
    try:
        await service.start()
        thread = await service.open_thread("reader")
        lease = await service.acquire_session(thread.thread_id)
        try:
            tool = lease.session.agent.tool_library.library["files__read_text_file"]
            assert service.mcp_registry.list()[0]["status"] == "disconnected"
            assert "cached-probe" in await tool.aforward(path=str(probe))
            assert service.mcp_registry.list()[0]["status"] == "connected"
            async with asyncio.timeout(3):
                while service.mcp_registry.list()[0]["status"] == "connected":
                    await asyncio.sleep(0.01)
            assert "cached-probe" in await tool.aforward(path=str(probe))
        finally:
            await lease.aclose()
    finally:
        await service.aclose()
        await model.aclose()
        store.close()
