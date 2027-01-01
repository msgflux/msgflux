"""Single-flight behavior for MCP event discovery."""

import asyncio
from copy import deepcopy

import pytest

from msgflux.protocols.mcp import MCPClient, MCPError
from .test_events import ORDER_CREATED, ORDER_SHIPPED, modern_discover, requests_for
from .test_modern_protocol import ScriptedTransport


def event_result(descriptor):
    return {"result": {"events": [deepcopy(descriptor)], "ttlMs": 0}}


class GatedEventsTransport(ScriptedTransport):
    def __init__(self, responses):
        super().__init__(
            {"server/discover": modern_discover(), "events/list": list(responses)}
        )
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def send_request(self, method, params=None, *, on_notification=None):
        if method != "events/list":
            return await super().send_request(method, params)
        self.requests.append((method, params))
        self.entered.set()
        await asyncio.wait_for(self.release.wait(), timeout=2.0)
        return self.responses[method].pop(0)


async def connected(transport):
    client = MCPClient(transport, max_retries=1)
    await client.connect()
    return client


async def wait_for_overlap(transport):
    await asyncio.wait_for(transport.entered.wait(), timeout=1.0)


async def run_overlapping(client, transport):
    tasks = [asyncio.create_task(client.list_events()) for _ in range(2)]
    await wait_for_overlap(transport)
    transport.release.set()
    return await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)


@pytest.mark.asyncio
async def test_overlapping_list_events_uses_one_request_and_isolates_output():
    transport = GatedEventsTransport([event_result(ORDER_CREATED)])
    client = await connected(transport)
    first, second = await run_overlapping(client, transport)
    assert len(requests_for(transport, "events/list")) == 1
    assert first[0].name == second[0].name == "order.created"
    first[0].name = "changed"
    first[0].delivery.append("push")
    first[0].inputSchema["properties"].clear()
    first.clear()
    assert second[0].name == "order.created"
    assert second[0].delivery == ["poll"]
    assert second[0].inputSchema == ORDER_CREATED["inputSchema"]


@pytest.mark.asyncio
async def test_next_call_after_completion_discovers_fresh():
    transport = GatedEventsTransport(
        [event_result(ORDER_CREATED), event_result(ORDER_SHIPPED)]
    )
    client = await connected(transport)
    transport.release.set()
    first = await asyncio.wait_for(client.list_events(), timeout=1.0)
    second = await asyncio.wait_for(client.list_events(), timeout=1.0)
    assert [event.name for event in first] == ["order.created"]
    assert [event.name for event in second] == ["order.shipped"]
    assert len(requests_for(transport, "events/list")) == 2


@pytest.mark.asyncio
async def test_cancelling_one_waiter_preserves_discovery():
    transport = GatedEventsTransport([event_result(ORDER_CREATED)])
    client = await connected(transport)
    cancelled = asyncio.create_task(client.list_events())
    survivor = asyncio.create_task(client.list_events())
    await wait_for_overlap(transport)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    transport.release.set()
    events = await asyncio.wait_for(survivor, timeout=1.0)
    assert [event.name for event in events] == ["order.created"]
    assert len(requests_for(transport, "events/list")) == 1


@pytest.mark.asyncio
async def test_failed_discovery_can_be_retried():
    transport = ScriptedTransport(
        {
            "server/discover": modern_discover(),
            "events/list": [
                {"error": {"code": -32603, "message": "temporary failure"}},
                event_result(ORDER_CREATED),
            ],
        }
    )
    client = await connected(transport)
    with pytest.raises(MCPError):
        await asyncio.wait_for(client.list_events(), timeout=1.0)
    events = await asyncio.wait_for(client.list_events(), timeout=1.0)
    assert [event.name for event in events] == ["order.created"]
    assert len(requests_for(transport, "events/list")) == 2


@pytest.mark.asyncio
async def test_separate_clients_do_not_share_discovery():
    first_transport = GatedEventsTransport([event_result(ORDER_CREATED)])
    second_transport = GatedEventsTransport([event_result(ORDER_SHIPPED)])
    first_client = await connected(first_transport)
    second_client = await connected(second_transport)
    tasks = [
        asyncio.create_task(c.list_events()) for c in (first_client, second_client)
    ]
    await asyncio.wait_for(
        asyncio.gather(first_transport.entered.wait(), second_transport.entered.wait()),
        timeout=1.0,
    )
    first_transport.release.set()
    second_transport.release.set()
    first, second = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)
    assert [event.name for event in first] == ["order.created"]
    assert [event.name for event in second] == ["order.shipped"]
    assert len(requests_for(first_transport, "events/list")) == 1
    assert len(requests_for(second_transport, "events/list")) == 1


@pytest.mark.asyncio
async def test_disconnect_invalidates_pending_discovery():
    transport = GatedEventsTransport([event_result(ORDER_SHIPPED)])
    client = await connected(transport)
    pending = asyncio.create_task(client.list_events())
    await wait_for_overlap(transport)
    await client.disconnect()
    await client.connect()
    with pytest.raises(MCPError, match="Session closed"):
        await asyncio.wait_for(pending, 1)
    transport.release.set()
    assert (await client.list_events())[0].name == "order.shipped"
    assert len(requests_for(transport, "events/list")) == 2


@pytest.mark.asyncio
async def test_concurrent_discovery_shares_every_page():
    first = event_result(ORDER_CREATED)
    first["result"]["nextCursor"] = "next"
    transport = GatedEventsTransport([first, event_result(ORDER_SHIPPED)])
    client = await connected(transport)
    for events in await run_overlapping(client, transport):
        assert [event.name for event in events] == ["order.created", "order.shipped"]
    assert len(requests_for(transport, "events/list")) == 2


@pytest.mark.asyncio
async def test_last_waiter_cancels_transport_and_next_call_retries():
    transport = GatedEventsTransport([event_result(ORDER_CREATED)])
    client = await connected(transport)
    pending = asyncio.create_task(client.list_events())
    await wait_for_overlap(transport)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    transport.release.set()
    assert (await client.list_events())[0].name == "order.created"
    assert len(requests_for(transport, "events/list")) == 2
