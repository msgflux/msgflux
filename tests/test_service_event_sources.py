import asyncio
from unittest.mock import AsyncMock

import pytest

from msgflux.runtime.service import (
    EventPage,
    EventSourceError,
    ServiceConflictError,
    SQLiteServiceStore,
)
from tests.test_thread_subscriptions import _service, _wait

pytestmark = pytest.mark.asyncio


async def test_owned_source_closes_once_after_listeners():
    store = SQLiteServiceStore()
    service = _service(store)
    closed = []

    async def source(sub, cursor):
        try:
            yield EventPage((), cursor)
            await asyncio.Event().wait()
        finally:
            closed.append(sub.server)

    source.aclose = AsyncMock(side_effect=lambda: closed.append("source"))
    service.register_event_source("custom", source, owned=True)
    service.register_event_source("alias", source, owned=True)
    with pytest.raises(ServiceConflictError):
        service.register_event_source("custom", source)
    assert set(service.event_sources) == {"mcp", "custom", "alias"}
    await service.subscribe_thread("t", server="host", event="e", source="custom")
    await _wait(lambda: service._subscriptions.ready)
    await service.aclose()
    await service.aclose()
    assert closed == ["host", "source"]
    store.close()


async def test_permanent_error_suspends_and_unsubscribe_cleans_up(caplog):
    store = SQLiteServiceStore()
    service = _service(store)

    async def source(sub, cursor):
        yield EventPage((), "last")
        raise EventSourceError("sensitive text", retryable=False)

    service.register_event_source("custom", source)
    sub = await service.subscribe_thread("t", server="host", event="e", source="custom")
    await _wait(lambda: service._subscriptions.suspended)
    assert "sensitive text" not in caplog.text
    assert (await service.list_thread_subscriptions("t"))[0].status == "suspended"
    assert store._subscriptions()[0]["cursor"] == "last"
    await service.unsubscribe_thread("t", sub.subscription_id)
    assert not service._subscriptions.suspended
    await service.aclose()
    store.close()


async def test_retry_delay_is_a_minimum():
    with pytest.raises(ValueError):
        EventSourceError("bad", retry_after=float("nan"))
    store = SQLiteServiceStore()
    service = _service(store)
    attempts = []

    async def source(sub, cursor):
        attempts.append(cursor)
        yield EventPage((), "resume")
        raise EventSourceError("slow", retry_after=60)

    service.register_event_source("custom", source)
    await service.subscribe_thread("t", server="host", event="e", source="custom")
    await _wait(lambda: service._subscriptions.retrying)
    await asyncio.sleep(1.05)
    assert attempts == [None]
    await service.aclose()
    store.close()


async def test_reconciliation_at_activation_and_gap_precedes_cursor_commit():
    from time import time

    from msgflux.runtime.service import SourceEvent

    store = SQLiteServiceStore()
    service = _service(store)
    observed = []

    async def source(sub, cursor):
        yield EventPage((), "opened")
        yield EventPage((), "checkpoint")
        yield EventPage((SourceEvent("live", time(), {}),), "complete", truncated=True)
        await asyncio.Event().wait()

    async def reconcile(sub, cursor):
        observed.append((cursor, store._subscriptions()[0]["cursor"]))
        return [SourceEvent(f"state-{cursor}", time(), {"snapshot": True})]

    source.reconcile = reconcile
    service.register_event_source("orders", source)
    await service.subscribe_thread("t", server="host", event="e", source="orders")
    try:
        await _wait(lambda: store._subscriptions()[0]["cursor"] == "complete")
        assert observed == [(None, None), ("checkpoint", "checkpoint")]
        assert [
            call.kwargs["payload"]["event_id"]
            for call in service.enqueue_delivery.await_args_list
        ] == ["state-None", "state-checkpoint", "live"]
    finally:
        await service.aclose()
        store.close()


async def test_failed_snapshot_does_not_advance_or_deliver():
    store = SQLiteServiceStore()
    service = _service(store)

    async def source(sub, cursor):
        yield EventPage((), "new")

    source.reconcile = AsyncMock(
        side_effect=EventSourceError("invalid", retryable=False)
    )
    service.register_event_source("orders", source)
    await service.subscribe_thread("t", server="host", event="e", source="orders")
    try:
        await _wait(lambda: service._subscriptions.suspended)
        assert store._subscriptions()[0]["cursor"] is None
        service.enqueue_delivery.assert_not_awaited()
    finally:
        await service.aclose()
        store.close()
