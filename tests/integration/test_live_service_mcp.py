"""Opt in with MSGFLUX_LIVE_MCP=1 and mcp-server-filesystem on PATH."""

import asyncio
import os
from uuid import uuid4

import httpx2
import pytest

from msgflux import Model
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.accounts import Accounts
from msgflux.nn import Agent, MCPServerRef
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.autonomy import autonomy_tools
from msgflux.runtime.service.http import AgentServiceClient, create_service_app

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.getenv("MSGFLUX_LIVE_MCP") != "1", reason="Live MCP and inference"
    ),
]


async def test_filesystem_through_service(tmp_path):
    account = os.getenv("MSGFLUX_LIVE_ACCOUNT", "default")
    store = SQLiteServiceStore()
    service = AgentService(store=store, default_account=account)
    model = Model.chat_completion(
        "opencode-go/deepseek-v4.1-flash",
        credential_resolver=Accounts().resolver("opencode-go", account_name=account),
        max_tokens=1024,
    )
    service.register(
        "reader",
        lambda thread: AgentSession(
            Agent(
                name="reader",
                tools=list(autonomy_tools(service, thread.thread_id, servers={})),
                model=model,
                checkpoint_store=InMemoryCheckpointStore(),
                mcp_servers=[MCPServerRef("files", include_tools=["read_text_file"])],
            )
        ),
    )
    app = create_service_app(service, token="live", mcp_admin=True)
    try:
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http:
            client = AgentServiceClient("http://live", token="live", client=http)
            await client.add_mcp_server(
                {
                    "name": "files",
                    "transport": "stdio",
                    "command": "mcp-server-filesystem",
                    "args": [str(tmp_path)],
                }
            )
            assert (await client.mcp_server("files"))["status"] == "disconnected"
            for thread in ("first", "second"):
                marker = uuid4().hex
                path = tmp_path / "probe.txt"
                path.write_text(marker)
                await service.open_thread("reader", thread_id=thread)
                prompt = f"Read the file {path} with your read_text_file tool. Return only its exact contents."
                if thread == "first":
                    await service.prompt(thread, prompt, request_id="probe")
                    request = "probe"
                else:
                    delivery = await client.schedule_thread(thread, prompt, "1s")
                    request = delivery.delivery_id
                    async with asyncio.timeout(30):
                        while await client.list_schedules(thread):
                            await asyncio.sleep(0.1)
                receipt = await asyncio.wait_for(service.wait(thread, request), 120)
                result = await service.run_result(thread, receipt.run_id)
                assert marker in (result.output or ""), (receipt, result)
                if thread == "first":
                    await service.prompt(
                        thread,
                        "Call schedule_thread once with content 'follow up' and schedule '10m'. Then stop.",
                        request_id="schedule",
                    )
                    await asyncio.wait_for(service.wait(thread, "schedule"), 120)
                    (scheduled,) = await client.list_schedules(thread)
                    assert scheduled.content == "follow up"
                    await client.cancel_schedule(thread, scheduled.delivery_id)
                assert await service.release_session(thread)
                assert (await client.mcp_server("files"))["status"] == "connected"
            await client.disconnect_mcp_server("files")
            await client.remove_mcp_server("files")
    finally:
        await service.aclose()
        await model.aclose()
        store.close()


@pytest.mark.skipif(
    not os.getenv("MSGFLUX_MCP_CLOCK"), reason="Requires TypeScript SDK clock"
)
async def test_one_shot_event_wakes_idle_thread():
    account = os.getenv("MSGFLUX_LIVE_ACCOUNT", "default")
    store = SQLiteServiceStore()
    service = AgentService(store=store, default_account=account)
    model = Model.chat_completion(
        "opencode-go/deepseek-v4.1-flash",
        credential_resolver=Accounts().resolver("opencode-go", account_name=account),
        max_tokens=1024,
    )
    service.register(
        "clock",
        lambda _: AgentSession(
            Agent(
                name="clock",
                model=model,
                checkpoint_store=InMemoryCheckpointStore(),
                system_prompt="Respond to external clock.tick events with just the numeric tick value in data.",
            )
        ),
    )
    try:
        await service.mcp_registry.add(
            {
                "name": "timer",
                "command": "node",
                "args": [os.environ["MSGFLUX_MCP_CLOCK"]],
            }
        )
        await service.open_thread("clock", thread_id="ticks")
        await service.subscribe_thread(
            "ticks", server="timer", event="clock.tick", once=True, event_ttl=60
        )
        delivery, receipt = await _wait_for_event_run(service, "ticks")
        assert not await service.list_thread_subscriptions("ticks")
        result = await service.run_result("ticks", receipt.run_id)
        assert str(delivery.payload["data"]["tick"]) in (result.output or ""), result
    finally:
        await service.aclose()
        await model.aclose()
        store.close()


async def _wait_for_event_run(service, thread):
    # Observing runs through service.runs would construct the agent before
    # the event arrives. Only inspect the journal until dispatch succeeds.
    async with asyncio.timeout(90):
        while True:
            row = service.store._connection.execute(
                "SELECT * FROM service_deliveries WHERE thread_id=? AND status='delivered'",
                (thread,),
            ).fetchone()
            if row is not None:
                delivery = service.store._delivery(row)
                break
            await asyncio.sleep(0.2)
    receipt = await asyncio.wait_for(service.wait(thread, delivery.delivery_id), 120)
    assert receipt.status == "completed", receipt
    return delivery, receipt


@pytest.mark.skipif(
    not os.getenv("MSGFLUX_CRONCIERGE_URL"), reason="Requires a private test board"
)
async def test_croncierge_post_wakes_agent_and_replies_in_same_thread():
    account = os.getenv("MSGFLUX_LIVE_ACCOUNT", "default")
    store = SQLiteServiceStore()
    service = AgentService(store=store, default_account=account)
    model = Model.chat_completion(
        "opencode-go/deepseek-v4.1-flash",
        credential_resolver=Accounts().resolver("opencode-go", account_name=account),
        max_tokens=1024,
    )
    reviewer = "reviewer-" + uuid4().hex[:8]
    marker = uuid4().hex
    service.register(
        "reader",
        lambda _: AgentSession(
            Agent(
                name="reader",
                model=model,
                checkpoint_store=InMemoryCheckpointStore(),
                mcp_servers=[MCPServerRef("board", include_tools=["reply"])],
                system_prompt=(
                    f"Your board identity is {reviewer}. For each messages event use board__reply exactly once. "
                    "Use the incoming event_id for message_id, your board identity for from, and copy the "
                    "incoming message verbatim as the reply message. Omit to. Then stop."
                ),
            )
        ),
    )
    try:
        await service.mcp_registry.add(
            {
                "name": "board",
                "transport": "http",
                "base_url": os.environ["MSGFLUX_CRONCIERGE_URL"],
            }
        )
        await service.open_thread("reader", thread_id="inbox")
        await service.subscribe_thread(
            "inbox",
            server="board",
            event="messages",
            arguments={"agent": reviewer},
            once=True,
        )
        async with asyncio.timeout(15):
            while not store._subscriptions("inbox")[0]["cursor"]:
                await asyncio.sleep(0.1)
        assert not service._sessions
        async with service.mcp_registry.lease("board") as binding:
            post = await binding.client.call_tool(
                "post",
                {
                    "channel": "integration",
                    "from": "sender",
                    "to": [reviewer],
                    "message": marker,
                },
            )
            assert not post.isError, post
            message_id = post.structuredContent["event_id"]
        delivery, _ = await _wait_for_event_run(service, "inbox")
        assert delivery.payload["event_id"] == message_id
        async with service.mcp_registry.lease("board") as binding:
            page = await binding.client.call_tool(
                "read_thread", {"message_id": message_id}
            )
            assert not page.isError, page
            original, reply = page.structuredContent["messages"]
            assert original["message_id"] == message_id
            assert reply["in_reply_to"] == message_id
            assert reply["from"] == reviewer
            assert reply["message"] == marker
            board = await binding.client.call_tool("show_board", {"thread": message_id})
            assert not board.isError, board
            assert any(marker in (part.text or "") for part in board.content)
            assert not await service.list_thread_subscriptions("inbox")
    finally:
        await service.aclose()
        await model.aclose()
        store.close()
