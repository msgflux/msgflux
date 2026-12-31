"""SEP-3415 push event stream and delivery fallback tests."""

import asyncio

import pytest

from msgflux.protocols.mcp import MCPClient, MCPError, MCPEvent, MCPTimeoutError

from .test_events import ORDER_CREATED, methods, modern_discover, order_event
from .test_modern_protocol import ScriptedTransport

SUBSCRIPTION_ID = "1"
ORDER_EVENT = order_event(1)


def notification(method, **params):
    return {
        "jsonrpc": "2.0",
        "method": method,
        "params": {
            **params,
            "_meta": {"io.modelcontextprotocol/subscriptionId": SUBSCRIPTION_ID},
        },
    }


def active(cursor="cursor-1", truncated=False, heartbeat_ms=5000):
    return notification(
        "notifications/events/active",
        cursor=cursor,
        truncated=truncated,
        heartbeatMs=heartbeat_ms,
    )


def event(cursor="cursor-2"):
    return notification("notifications/events/event", **ORDER_EVENT, cursor=cursor)


def heartbeat(cursor):
    return notification("notifications/events/heartbeat", cursor=cursor)


class EventTransport(ScriptedTransport):
    def __init__(self, *, stream_messages=(), stream_error=None):
        super().__init__(
            {
                "server/discover": modern_discover(),
                "events/list": {
                    "result": {
                        "events": [{**ORDER_CREATED, "delivery": ["poll", "push"]}]
                    }
                },
                "events/poll": {
                    "result": {
                        "events": [ORDER_EVENT],
                        "cursor": "poll-cursor",
                        "truncated": False,
                        "hasMore": False,
                        "nextPollMs": 1000,
                    }
                },
            }
        )
        self.stream_messages = stream_messages
        self.stream_error = stream_error
        self.stream_closed = asyncio.Event()

    async def send_request(self, method, params=None, *, on_notification=None):
        if method != "events/stream":
            return await super().send_request(method, params)
        self.requests.append((method, params))
        if self.stream_error == "response":
            return {"error": {"code": -32026, "message": "Unsupported"}}
        if self.stream_error == "exception":
            raise MCPError("stream failed before activation")
        for message in self.stream_messages:
            on_notification(message)
        try:
            await asyncio.Event().wait()
        finally:
            self.stream_closed.set()


@pytest.mark.asyncio
async def test_auto_prefers_push_tracks_gap_and_heartbeat_cursor_and_closes():
    transport = EventTransport(
        stream_messages=[
            active(cursor="c1", heartbeat_ms=5000),
            event(cursor="c2"),
            active(cursor="c3", truncated=True, heartbeat_ms=5000),
            heartbeat("c4"),
        ]
    )
    async with MCPClient(transport, max_retries=1) as client:
        pages = client.event_pages("order.created", delivery="auto")
        started = await anext(pages)
        first = await anext(pages)
        gap = await anext(pages)
        beat = await anext(pages)
        await pages.aclose()

    assert started.events == []
    assert started.cursor == "c1"
    assert not started.truncated
    assert first.events == [MCPEvent(**ORDER_EVENT)]
    assert first.cursor == "c2"
    assert not first.truncated
    assert gap.events == []
    assert gap.cursor == "c3"
    assert gap.truncated
    assert beat.events == []
    assert beat.cursor == "c4"
    assert not beat.truncated
    assert "events/poll" not in methods(transport)
    stream_params = next(p for m, p in transport.requests if m == "events/stream")
    assert stream_params["name"] == "order.created"
    assert stream_params["arguments"] == {}
    assert "maxEvents" not in stream_params
    assert transport.stream_closed.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream_error", ["response", "exception"])
async def test_stream_failure_before_activation_falls_back_to_poll(stream_error):
    transport = EventTransport(stream_error=stream_error)
    async with MCPClient(transport, max_retries=1) as client:
        pages = client.event_pages("order.created", delivery="auto")
        page = await anext(pages)
        await pages.aclose()

    assert page.events == [MCPEvent(**ORDER_EVENT)]
    assert page.cursor == "poll-cursor"
    assert methods(transport).count("events/stream") == 1
    assert methods(transport).count("events/poll") == 1


@pytest.mark.asyncio
async def test_push_failure_without_fallback_raises_mcp_error():
    transport = EventTransport(stream_error="response")
    async with MCPClient(transport, max_retries=1) as client:
        pages = client.event_pages("order.created", delivery="push")
        with pytest.raises(MCPError):
            await anext(pages)

    assert "events/poll" not in methods(transport)


@pytest.mark.asyncio
async def test_terminated_stream_raises_mcp_error():
    transport = EventTransport(
        stream_messages=[
            active(),
            notification(
                "notifications/events/terminated",
                error={
                    "code": -32024,
                    "message": "Forbidden",
                    "data": {"reason": "Access revoked"},
                },
            ),
        ],
    )
    async with MCPClient(transport, max_retries=1) as client:
        pages = client.event_pages("order.created", delivery="auto")
        started = await anext(pages)
        with pytest.raises(MCPError, match=r"Forbidden|terminated"):
            await anext(pages)

    assert started.events == []
    assert "events/poll" not in methods(transport)


@pytest.mark.asyncio
async def test_missing_heartbeat_closes_without_switching_modes():
    transport = EventTransport(stream_messages=[active(heartbeat_ms=1)])
    async with MCPClient(transport) as client:
        pages = client.event_pages("order.created")
        await anext(pages)
        with pytest.raises(MCPTimeoutError):
            await asyncio.wait_for(anext(pages), timeout=1)
    assert transport.stream_closed.is_set()
    assert "events/poll" not in methods(transport)


@pytest.mark.asyncio
async def test_push_backlog_stops_before_missing_checkpoint():
    transport = EventTransport(
        stream_messages=[active(), *(event(cursor=str(n)) for n in range(80))]
    )
    async with MCPClient(transport) as client:
        pages = client.event_pages("order.created")
        with pytest.raises(MCPError, match="backlog"):
            async for page in pages:
                last = page.cursor
    assert last == "62"
    assert transport.stream_closed.is_set()
    assert "events/poll" not in methods(transport)
