import asyncio
import sqlite3
from time import time

import pytest

from msgflux.runtime.service import (
    AgentService,
    CoalescePolicy,
    EventPage,
    ServiceThread,
    SourceEvent,
    SQLiteServiceStore,
    ThreadDelivery,
)
from tests.test_thread_subscriptions import _wait


def _add(store, policy, key, now, sid="listener", expiry=None, data=None):
    delivery = ThreadDelivery(
        key,
        "t",
        "test_event",
        "Inspect",
        now,
        "pending",
        expiry,
        {
            "event_id": key,
            "timestamp": now,
            "subscription_id": sid,
            "data": {"id": key} if data is None else data,
        },
    )
    return store.enqueue_delivery(delivery, key, coalesce=policy)


@pytest.mark.parametrize("strategy", ["latest", "merge", "debounce"])
def test_window_and_replayed_members_survive_restart(tmp_path, strategy):
    policy = CoalescePolicy(strategy, "10s", 3)
    path = tmp_path / "events.db"
    with_store = SQLiteServiceStore(path)
    with_store.bind_thread(ServiceThread("t", "agent", None))
    _add(with_store, policy, "a", 100)
    _add(with_store, policy, "b", 101)
    with_store.close()
    store = SQLiteServiceStore(path)
    try:
        replay = _add(store, policy, "a", 102)
        assert replay.available_at == (111 if strategy == "debounce" else 110)
        assert replay.payload["event_count"] == 2
        if strategy == "merge":
            assert [e["event_id"] for e in replay.payload["events"]] == ["a", "b"]
        else:
            assert replay.payload["event_id"] == "b"
        assert _add(store, policy, "c", 103).available_at == 103
        claimed, _ = store.claim_delivery(103)
        assert claimed.payload["event_count"] == 3
        assert _add(store, policy, "d", 104).delivery_id == "d"
        store.finish_delivery(claimed, "delivered", 105)
        assert _add(store, policy, "b", 106).status == "delivered"
        assert _add(store, policy, "e", 107, "other").delivery_id == "e"
        store.delete_thread("t")
        assert not store._connection.execute(
            "SELECT * FROM service_event_members"
        ).fetchall()
    finally:
        store.close()


def test_merge_rollback_and_expiry():
    store = SQLiteServiceStore()
    store.bind_thread(ServiceThread("t", "agent", None))
    policy = CoalescePolicy("merge", 5)
    try:
        store._connection.execute("""CREATE TRIGGER fail BEFORE INSERT ON service_event_members
            BEGIN SELECT RAISE(ABORT,'failed'); END""")
        with pytest.raises(sqlite3.IntegrityError):
            _add(store, policy, "a", 1)
        assert not store._connection.execute(
            "SELECT * FROM service_deliveries"
        ).fetchall()
        store._connection.execute("DROP TRIGGER fail")
        _add(store, policy, "a", 1, expiry=10)
        batch = _add(store, policy, "b", 2, expiry=4)
        assert batch.expires_at == 4
        assert batch.available_at == 2
    finally:
        store.close()


@pytest.mark.asyncio
async def test_agent_burst_limits_count_occurrences_before_coalescing():
    async def source(sub, cursor):
        yield EventPage(
            tuple(SourceEvent(str(i), time(), {}) for i in range(65)), "end"
        )
        await asyncio.Event().wait()

    store = SQLiteServiceStore()
    service = AgentService(store=store)
    service.register("agent", lambda thread: None)
    service.register_event_source("test", source)
    try:
        await service.subscribe_agent(
            "agent",
            source="test",
            server="s",
            event="e",
            coalesce=CoalescePolicy("merge", "1m", 100),
        )
        await _wait(lambda: store._subscriptions(agent=True)[0]["cursor"] == "end")
        rows = store._connection.execute("SELECT * FROM service_deliveries").fetchall()
        assert len(rows) == 1
        assert store._delivery(rows[0]).payload["event_count"] == 60
    finally:
        await service.aclose()
        store.close()


@pytest.mark.parametrize("window", [0, -1, "0s", "bad", "25h", float("inf")])
def test_invalid_window(window):
    with pytest.raises(ValueError):
        CoalescePolicy("latest", window)
