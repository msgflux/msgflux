"""Subscription listeners yield cooperatively and replay safely after cancellation."""

import asyncio

import pytest

from msgflux.runtime.service import (
    AgentService,
    EventPage,
    ServiceThread,
    SourceEvent,
    SQLiteServiceStore,
    subscriptions,
)

pytestmark = pytest.mark.asyncio


def _fake_clock(monkeypatch):
    tick = 0

    def monotonic():
        nonlocal tick
        tick += 1
        return float(tick)

    monkeypatch.setattr(subscriptions, "monotonic", monotonic)


async def _wait(predicate):
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0)


async def test_cooperative_yielding_interleaves_busy_subscriptions(
    tmp_path, monkeypatch
):
    _fake_clock(monkeypatch)
    store = SQLiteServiceStore(tmp_path / "fairness.sqlite3")
    store.bind_thread(ServiceThread("t", "agent"))
    service = AgentService(store=store)
    original_enqueue = service.enqueue_delivery
    trace = []

    async def recorded_enqueue(thread_id, content, **kwargs):
        result = await original_enqueue(thread_id, content, **kwargs)
        trace.append(kwargs["payload"]["subscription_id"])
        return result

    service.enqueue_delivery = recorded_enqueue
    page_size = 4

    async def source(sub, cursor):
        if cursor is None:
            events = tuple(
                SourceEvent(f"evt-{index}", 1000.0, {"index": index})
                for index in range(page_size)
            )
            yield EventPage(events, "done")
        await asyncio.Event().wait()

    service.register_event_source("local", source)
    try:
        first = await service.subscribe_thread(
            "t", source="local", server="s", event="e"
        )
        second = await service.subscribe_thread(
            "t", source="local", server="s", event="e"
        )
        await _wait(lambda: len(trace) == 2 * page_size)

        assert trace.count(first.subscription_id) == page_size
        assert trace.count(second.subscription_id) == page_size
        assert len(set(trace[:page_size])) == 2
    finally:
        await service.aclose()
        store.close()


async def test_cancellation_mid_page_replays_without_loss_or_duplicate(
    tmp_path, monkeypatch
):
    _fake_clock(monkeypatch)
    path = tmp_path / "cancellation.sqlite3"
    event_ids = [f"evt-{index}" for index in range(5)]
    seen_cursors = []
    partial = []

    async def source(sub, cursor):
        seen_cursors.append(cursor)
        if cursor is None:
            events = tuple(
                SourceEvent(event_id, 1000.0, {"id": event_id})
                for event_id in event_ids
            )
            yield EventPage(events, "page-1")
        await asyncio.Event().wait()

    store = SQLiteServiceStore(path)
    store.bind_thread(ServiceThread("t", "agent"))
    service = AgentService(store=store)
    original_enqueue = service.enqueue_delivery

    async def cancel_mid_page(thread_id, content, **kwargs):
        result = await original_enqueue(thread_id, content, **kwargs)
        event_id = kwargs["payload"]["event_id"]
        partial.append(event_id)
        if len(partial) == 2:
            subscription_id = kwargs["payload"]["subscription_id"]
            service._subscriptions.tasks[subscription_id].cancel()
        return result

    service.enqueue_delivery = cancel_mid_page
    service.register_event_source("local", source)
    try:
        subscription = await service.subscribe_thread(
            "t", source="local", server="s", event="e"
        )
        await _wait(
            lambda: subscription.subscription_id not in service._subscriptions.tasks
        )

        assert partial == event_ids[:2]
        assert store._subscriptions()[0]["cursor"] is None
        assert len(store.list_deliveries()) == 2
    finally:
        await service.aclose()
        store.close()

    store = SQLiteServiceStore(path)
    store.bind_thread(ServiceThread("t", "agent"))
    service = AgentService(store=store)
    service.register_event_source("local", source)
    try:
        service.start_subscriptions()
        await _wait(lambda: store._subscriptions()[0]["cursor"] == "page-1")

        rows = store._connection.execute(
            "SELECT * FROM service_deliveries ORDER BY rowid"
        ).fetchall()
        payloads = [store._delivery(row).payload for row in rows]
        delivered = [payload["event_id"] for payload in payloads]
        assert seen_cursors == [None, None]
        assert delivered == event_ids
    finally:
        await service.aclose()
        store.close()
