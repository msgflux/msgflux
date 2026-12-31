"""SEP-3415 MCP events extension tests for modern protocol servers."""

from unittest.mock import AsyncMock

import pytest

from msgflux.protocols.mcp import (
    HTTPTransport,
    MCPClient,
    MCPError,
    MCPEvent,
    MCPEventType,
)

from .test_modern_protocol import ScriptedTransport

EVENTS_CAPABILITY = "io.modelcontextprotocol/events"

ORDER_CREATED = {
    "name": "order.created",
    "title": "Order created",
    "description": "An order was created.",
    "delivery": ["poll"],
    "inputSchema": {
        "type": "object",
        "properties": {"region": {"type": "string", "x-mcp-header": "Region"}},
    },
    "payloadSchema": {
        "type": "object",
        "properties": {"orderId": {"type": "string"}},
        "required": ["orderId"],
    },
}

ORDER_SHIPPED = {
    "name": "order.shipped",
    "delivery": ["poll", "push"],
    "inputSchema": {"type": "object"},
    "payloadSchema": {"type": "object"},
}


def modern_discover(*, events=True):
    extensions = {EVENTS_CAPABILITY: {}} if events else {}
    return {
        "result": {
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"extensions": extensions},
        }
    }


def requests_for(transport, method):
    return [params for name, params in transport.requests if name == method]


def methods(transport):
    return [method for method, _ in transport.requests]


@pytest.mark.asyncio
async def test_list_events_returns_descriptors_and_paginates():
    transport = ScriptedTransport(
        {
            "server/discover": modern_discover(),
            "events/list": [
                {
                    "result": {
                        "events": [ORDER_CREATED],
                        "nextCursor": "page-2",
                        "ttlMs": 0,
                    }
                },
                {"result": {"events": [ORDER_SHIPPED], "ttlMs": 0}},
            ],
        }
    )
    client = MCPClient(transport, max_retries=1)

    await client.connect()
    events = await client.list_events()

    assert [event.name for event in events] == ["order.created", "order.shipped"]
    assert all(isinstance(event, MCPEventType) for event in events)
    first, second = events
    assert first.inputSchema == ORDER_CREATED["inputSchema"]
    assert first.payloadSchema == ORDER_CREATED["payloadSchema"]
    assert first.description == ORDER_CREATED["description"]
    await client.disconnect()
    assert not client.supports_events
    assert first.delivery == ["poll"]
    assert second.delivery == ["poll", "push"]

    list_params = requests_for(transport, "events/list")
    assert len(list_params) == 2
    assert list_params[0].get("cursor") is None
    assert list_params[1]["cursor"] == "page-2"
    for params in list_params:
        meta = params["_meta"]
        assert meta["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"


@pytest.mark.asyncio
async def test_list_events_requires_events_extension_capability():
    transport = ScriptedTransport(
        {
            "server/discover": modern_discover(events=False),
            "events/list": {"result": {"events": [ORDER_CREATED]}},
        }
    )
    client = MCPClient(transport, max_retries=1)

    await client.connect()
    with pytest.raises(MCPError):
        await client.list_events()

    assert methods(transport) == ["server/discover"]


def order_event(number):
    return {
        "name": "order.created",
        "eventId": f"evt-{number}",
        "timestamp": "2026-07-28T12:00:00Z",
        "data": {"orderId": f"o-{number}"},
    }


@pytest.mark.asyncio
async def test_poll_drains_backlog_then_reports_gap(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("msgflux.protocols.mcp.client.asyncio.sleep", sleep)
    transport = ScriptedTransport(
        {
            "server/discover": modern_discover(),
            "events/list": {"result": {"events": [ORDER_CREATED]}},
            "events/poll": [
                {
                    "result": {
                        "events": [order_event(n)],
                        "cursor": f"cursor-{n}",
                        "truncated": n == 2,
                        "hasMore": n == 1,
                        "nextPollMs": 2500,
                    }
                }
                for n in (1, 2)
            ],
        }
    )
    async with MCPClient(transport) as client:
        pages = client.event_pages(
            "order.created",
            arguments={"region": "us"},
            cursor="cursor-0",
            max_age_ms=500,
        )
        first = await anext(pages)
        second = await anext(pages)
        await pages.aclose()

    sleep.assert_awaited_once_with(0)
    assert first.events == [MCPEvent(**order_event(1))]
    assert first.cursor == "cursor-1"
    assert not first.truncated
    assert second.events == [MCPEvent(**order_event(2))]
    assert second.cursor == "cursor-2"
    assert second.truncated
    assert second.nextPollMs == 2500
    for n, params in enumerate(requests_for(transport, "events/poll")):
        assert params["name"] == "order.created"
        assert params["arguments"] == {"region": "us"}
        assert params["cursor"] == f"cursor-{n}"
        assert params["maxAgeMs"] == 500
        assert (
            params["_meta"]["io.modelcontextprotocol/protocolVersion"] == "2026-07-28"
        )


@pytest.mark.asyncio
async def test_explicit_poll_rejects_push_only_event_type():
    push_only = {**ORDER_CREATED, "delivery": ["push"]}
    transport = ScriptedTransport(
        {
            "server/discover": modern_discover(),
            "events/list": {"result": {"events": [push_only]}},
        }
    )
    client = MCPClient(transport, max_retries=1)
    await client.connect()

    with pytest.raises(MCPError):
        async for _ in client.event_pages("order.created", delivery="poll"):
            pass

    assert methods(transport) == ["server/discover", "events/list"]


@pytest.mark.parametrize("method", ["events/poll", "events/stream"])
def test_http_event_arguments_mirror_valid_headers_only(method):
    transport = HTTPTransport("https://example.org/mcp")
    valid = MCPEventType(**ORDER_CREATED)
    bad = MCPEventType(**{**ORDER_SHIPPED, "inputSchema": {"x-mcp-header": "bad"}})
    assert transport.register_event_schemas([valid, bad]) == [valid]
    params = MCPClient(transport)._modern_params(
        {"name": valid.name, "arguments": {"region": "eu"}}
    )
    headers = transport._request_headers(method, params, {})
    assert headers["Mcp-Name"] == valid.name
    assert headers["Mcp-Param-region"] == "eu"
    assert "Mcp-Param-region" not in transport._request_headers(
        "tools/call", params, {}
    )


@pytest.mark.asyncio
async def test_subscription_paces_empty_pages_and_closes_on_exit(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr("msgflux.protocols.mcp.client.asyncio.sleep", sleep)
    empty = {"events": [], "hasMore": False, "truncated": False, "nextPollMs": 0}
    event = order_event(2)
    transport = ScriptedTransport(
        {
            "server/discover": modern_discover(),
            "events/list": {"result": {"events": [ORDER_CREATED]}},
            "events/poll": [
                {"result": {**empty, "cursor": "start"}},
                {"result": {**empty, "events": [event]}},
            ],
        }
    )
    async with MCPClient(transport) as client:
        async with client.subscribe_event("order.created") as stream:
            assert await anext(stream) == MCPEvent(**event)
        with pytest.raises(StopAsyncIteration):
            await anext(stream)
    assert requests_for(transport, "events/poll")[1]["cursor"] == "start"
    sleep.assert_awaited_once_with(1.0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        {"error": {"code": -32602, "message": "bad arguments"}},
        {"result": {"events": []}},
        {
            "result": {
                "events": [],
                "hasMore": False,
                "truncated": False,
                "nextPollMs": -1,
            }
        },
    ],
)
async def test_invalid_poll_fails_without_retry(response):
    transport = ScriptedTransport(
        {
            "server/discover": modern_discover(),
            "events/list": {"result": {"events": [ORDER_CREATED]}},
            "events/poll": response,
        }
    )
    async with MCPClient(transport) as client:
        with pytest.raises(MCPError):
            await anext(client.event_pages("order.created"))
    assert len(requests_for(transport, "events/poll")) == 1
