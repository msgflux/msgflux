"""Service-owned event intake never needs a resident Agent."""

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from msgflux.runtime.service import (
    AgentService,
    EventPage,
    ServiceThread,
    SourceEvent,
    SQLiteServiceStore,
)

pytestmark = pytest.mark.asyncio


async def _wait(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.001)


def _service(store):
    store.bind_thread(ServiceThread("t", "a", cwd="/project"))
    service = AgentService(store=store)
    service.enqueue_delivery = AsyncMock()
    return service


async def test_filter_rate_ttl_restart_and_idempotent_start(tmp_path):
    path = tmp_path / "subscriptions.sqlite"
    now = time()
    cursors = []

    async def source(sub, cursor):
        cursors.append(cursor)
        if not cursor:
            yield EventPage((), "empty")
            yield EventPage(
                (
                    SourceEvent("stale", now - 100, {"matched": True}),
                    SourceEvent("wrong", now, {"matched": 1}),
                    SourceEvent("hit", now, {"matched": True}),
                    SourceEvent("burst", now, {"matched": True}),
                ),
                "next",
            )
        else:
            yield EventPage((SourceEvent("too soon", now, {"matched": True}),), "done")
        await asyncio.Event().wait()

    store = SQLiteServiceStore(path)
    service = _service(store)
    service.register_event_source("local", source)
    sub = await service.subscribe_thread(
        "t",
        source="local",
        server="host",
        event="build",
        filters={"matched": True},
        event_ttl=60,
        min_interval=60,
    )
    service.start_subscriptions()
    await _wait(lambda: store._subscriptions()[0]["cursor"] == "next")
    call = service.enqueue_delivery.await_args.kwargs
    assert call["source"] == "local_event"
    assert call["expires_at"] == now + 60
    assert call["payload"]["event_id"] == "hit"
    assert call["payload"]["subscription_id"] == sub.subscription_id
    service.enqueue_delivery.assert_awaited_once()
    await service.aclose()
    store.close()

    store = SQLiteServiceStore(path)
    service = _service(store)
    service.register_event_source("local", source)
    service.start_subscriptions()
    await _wait(lambda: store._subscriptions()[0]["cursor"] == "done")
    assert cursors == [None, "next"]
    service.enqueue_delivery.assert_not_awaited()
    with pytest.raises(KeyError):
        await service.unsubscribe_thread("other", sub.subscription_id)
    await service.unsubscribe_thread("t", sub.subscription_id)
    assert not await service.list_thread_subscriptions("t")
    assert not service._subscriptions.tasks
    await service.aclose()
    store.close()


async def test_mcp_adapter_scopes_lease_and_releases_after_once():
    store = SQLiteServiceStore()
    service = _service(store)
    released = asyncio.Event()

    async def pages(name, **kwargs):
        assert name == "build"
        assert kwargs == {
            "arguments": {"repo": "x"},
            "cursor": None,
            "max_age_ms": 9000,
        }
        event = SimpleNamespace(
            eventId="evt",
            timestamp=datetime.now(UTC).isoformat(),
            data={"result": "ok"},
        )
        yield SimpleNamespace(events=[event, event], truncated=False, cursor="last")

    @asynccontextmanager
    async def lease(name, **kwargs):
        assert name == "ci"
        assert kwargs == {"thread_id": "t", "workspace_id": "/project"}
        try:
            yield SimpleNamespace(client=SimpleNamespace(event_pages=pages))
        finally:
            released.set()

    service.mcp_registry = SimpleNamespace(lease=lease, aclose=AsyncMock())
    await service.subscribe_thread(
        "t", server="ci", event="build", once=True, arguments={"repo": "x"}, event_ttl=9
    )
    await asyncio.wait_for(released.wait(), 2)
    service.enqueue_delivery.assert_awaited_once()
    assert service.enqueue_delivery.await_args.kwargs["source"] == "mcp_event"
    assert not await service.list_thread_subscriptions("t")
    await service.aclose()
    store.close()


async def test_no_cursor_advance_on_failure_retry_uses_stable_key():
    store = SQLiteServiceStore()
    service = _service(store)
    service.enqueue_delivery.side_effect = [RuntimeError("busy"), None]
    event = SourceEvent("id", time(), {})

    async def source(sub, cursor):
        assert cursor == "saved"
        yield EventPage((event,), "next")
        await asyncio.Event().wait()

    async def first(sub, cursor):
        yield EventPage((), "saved")
        async for page in source(sub, "saved"):
            yield page

    service.register_event_source("test", first)
    sub = await service.subscribe_thread("t", server="h", event="e", source="test")
    await _wait(lambda: sub.subscription_id in service._subscriptions.retrying)
    assert store._subscriptions()[0]["cursor"] == "saved"
    assert (await service.list_thread_subscriptions("t"))[0].status == "retrying"
    first_key = service.enqueue_delivery.await_args.kwargs["deduplication_key"]
    await service.aclose()
    service = _service(store)
    service.register_event_source("test", source)
    service.start_subscriptions()
    await _wait(lambda: store._subscriptions()[0]["cursor"] == "next")
    assert service.enqueue_delivery.await_args.kwargs["deduplication_key"] == first_key
    await service.delete_thread("t")
    assert not store._subscriptions()
    assert not service._subscriptions.tasks
    await service.aclose()
    store.close()


async def test_expiry_and_invalid_options():
    store = SQLiteServiceStore()
    service = _service(store)
    closed = asyncio.Event()

    async def source(sub, cursor):
        try:
            yield EventPage((), None)
            await asyncio.Event().wait()
        finally:
            closed.set()

    service.register_event_source("test", source)
    for options in (
        {"source": "unknown"},
        {"expires_at": time() - 1},
        {"event_ttl": 0},
        {"min_interval": -1},
        {"event_ttl": float("inf")},
        {"once": 1},
    ):
        with pytest.raises(ValueError):
            await service.subscribe_thread("t", server="s", event="e", **options)
    await service.subscribe_thread(
        "t", source="test", server="h", event="e", expires_at=time() + 0.1
    )
    await asyncio.wait_for(closed.wait(), 2)
    assert not await service.list_thread_subscriptions("t")
    await service.aclose()
    store.close()
