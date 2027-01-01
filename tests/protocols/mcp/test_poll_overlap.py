"""Shared in-flight polling requests for identical concurrent polls."""

import asyncio
from copy import deepcopy

import pytest

from msgflux.protocols.mcp import MCPClient, MCPError
from .test_events import ORDER_CREATED, modern_discover, requests_for
from .test_modern_protocol import ScriptedTransport

EVENT = {
    "name": "order.created",
    "eventId": "evt-1",
    "timestamp": "2026-07-28T12:00:00Z",
    "data": {"orderId": "o-1", "nested": {"items": [1]}},
}
PAGE = {
    "result": {
        "events": [deepcopy(EVENT)],
        "cursor": "cursor-1",
        "truncated": False,
        "hasMore": False,
        "nextPollMs": 0,
    }
}


class GatedPollTransport(ScriptedTransport):
    def __init__(self, responses, *, expected=1):
        super().__init__(
            {
                "server/discover": modern_discover(),
                "events/list": {"result": {"events": [ORDER_CREATED], "ttlMs": 0}},
                "events/poll": list(responses),
            }
        )
        self.expected = expected
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def send_request(self, method, params=None, *, on_notification=None):
        if method != "events/poll":
            return await super().send_request(method, params)
        self.requests.append((method, params))
        if len(requests_for(self, "events/poll")) >= self.expected:
            self.entered.set()
        await asyncio.wait_for(self.release.wait(), timeout=2.0)
        return self.responses[method].pop(0)


async def connected(transport):
    client = MCPClient(transport, max_retries=1)
    await client.connect()
    return client


async def first_page(client, **kwargs):
    pages = client.event_pages("order.created", delivery="poll", **kwargs)
    try:
        return await anext(pages)
    finally:
        await pages.aclose()


async def gated_pages(transport, client, calls):
    tasks = [asyncio.create_task(first_page(client, **kwargs)) for kwargs in calls]
    await asyncio.wait_for(transport.entered.wait(), timeout=1.0)
    transport.release.set()
    return await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)


@pytest.mark.asyncio
async def test_identical_concurrent_polls_share_one_request_with_independent_payloads():
    transport = GatedPollTransport([deepcopy(PAGE)])
    client = await connected(transport)
    kwargs = {"arguments": {"region": "us"}, "cursor": "cursor-0", "max_age_ms": 500}
    first, second = await gated_pages(transport, client, [kwargs, dict(kwargs)])
    assert len(requests_for(transport, "events/poll")) == 1
    assert requests_for(transport, "events/poll")[0]["cursor"] == "cursor-0"
    assert first.events[0].eventId == second.events[0].eventId == "evt-1"
    first.events[0].data["nested"]["items"].append(2)
    first.events[0].data["orderId"] = "changed"
    first.events.clear()
    first.cursor = "changed"
    assert second.events[0].data == EVENT["data"]
    assert second.cursor == "cursor-1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "left,right",
    [
        ({"arguments": {"region": "us"}}, {"arguments": {"region": "eu"}}),
        ({"cursor": "cursor-a"}, {"cursor": "cursor-b"}),
        ({"max_age_ms": 100}, {"max_age_ms": 200}),
        ({"max_events": 1}, {"max_events": 2}),
    ],
)
async def test_different_poll_parameters_stay_separate(left, right):
    transport = GatedPollTransport([deepcopy(PAGE), deepcopy(PAGE)], expected=2)
    client = await connected(transport)
    left = {"cursor": "cursor-0", **left}
    right = {"cursor": "cursor-0", **right}
    pages = await gated_pages(transport, client, [left, right])
    assert [page.events[0].eventId for page in pages] == ["evt-1", "evt-1"]
    params = requests_for(transport, "events/poll")
    assert len(params) == 2
    assert params[0] != params[1]


@pytest.mark.asyncio
async def test_cancelling_one_poller_keeps_shared_request_for_the_other():
    transport = GatedPollTransport([deepcopy(PAGE)])
    client = await connected(transport)
    kwargs = {"arguments": {"region": "us"}, "cursor": "cursor-0"}
    cancelled = asyncio.create_task(first_page(client, **kwargs))
    survivor = asyncio.create_task(first_page(client, **kwargs))
    await asyncio.wait_for(transport.entered.wait(), timeout=1.0)
    cancelled.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancelled
    transport.release.set()
    page = await asyncio.wait_for(survivor, timeout=1.0)
    assert page.events[0].eventId == "evt-1"
    assert len(requests_for(transport, "events/poll")) == 1


@pytest.mark.asyncio
async def test_initial_reads_establish_independent_start_positions():
    transport = GatedPollTransport([deepcopy(PAGE), deepcopy(PAGE)], expected=2)
    client = await connected(transport)
    await gated_pages(transport, client, [{}, {}])
    assert len(requests_for(transport, "events/poll")) == 2


@pytest.mark.asyncio
async def test_late_reader_replays_own_cursor_without_a_cached_result():
    transport = GatedPollTransport([deepcopy(PAGE) for _ in range(3)])
    client = await connected(transport)
    await gated_pages(transport, client, [{"cursor": "start"}] * 2)
    await first_page(client, cursor="cursor-1")
    await first_page(client, cursor="start")
    assert [p["cursor"] for p in requests_for(transport, "events/poll")] == [
        "start",
        "cursor-1",
        "start",
    ]


@pytest.mark.asyncio
async def test_http_auth_keeps_both_discovery_and_poll_requests_separate(monkeypatch):
    from msgflux.protocols.mcp import HTTPTransport
    from msgflux.protocols.mcp.auth.custom import CustomHeaderAuth

    http = HTTPTransport(
        "https://example.org/mcp", auth=CustomHeaderAuth({"X-Id": "a"})
    )
    script = GatedPollTransport([deepcopy(PAGE), deepcopy(PAGE)], expected=2)
    monkeypatch.setattr(http, "connect", script.connect)
    monkeypatch.setattr(http, "send_request", script.send_request)
    client = await connected(http)
    await gated_pages(script, client, [{"cursor": "start"}] * 2)
    for method in ("events/list", "events/poll"):
        assert len(requests_for(script, method)) == 2


@pytest.mark.asyncio
async def test_shared_error_reaches_all_readers_and_retry_is_fresh():
    transport = GatedPollTransport([{"error": {"message": "retry"}}, deepcopy(PAGE)])
    client = await connected(transport)
    tasks = [asyncio.create_task(first_page(client, cursor="start")) for _ in range(2)]
    await asyncio.wait_for(transport.entered.wait(), 1)
    transport.release.set()
    errors = await asyncio.gather(*tasks, return_exceptions=True)
    assert all(isinstance(exc, MCPError) and "retry" in str(exc) for exc in errors)
    assert (await first_page(client, cursor="start")).cursor == "cursor-1"
    assert len(requests_for(transport, "events/poll")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_abandoned_poll_cleans_up_before_retry(disconnect):
    transport = GatedPollTransport([deepcopy(PAGE)])
    client = await connected(transport)
    task = asyncio.create_task(first_page(client, cursor="start"))
    await asyncio.wait_for(transport.entered.wait(), 1)
    if disconnect:
        await client.disconnect()
        await client.connect()
    else:
        task.cancel()
    with pytest.raises(MCPError if disconnect else asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    transport.release.set()
    assert (await first_page(client, cursor="start")).cursor == "cursor-1"
    assert len(requests_for(transport, "events/poll")) == 2
