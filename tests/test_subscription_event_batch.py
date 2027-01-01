"""Coalesced thread events wait for a durable receipt before checkpointing."""

import asyncio
import sqlite3
from time import time

import pytest

from msgflux.runtime.service import (
    CoalescePolicy,
    EventPage,
    SourceEvent,
    ThreadDelivery,
)
from tests.test_subscription_cursor_batch import _open_service, _trace_commits
from tests.test_thread_subscriptions import _wait

pytestmark = pytest.mark.asyncio
_POLICY = CoalescePolicy("merge", 60, 16)


async def test_concurrent_listeners_commit_bounded_batches(tmp_path):
    store, service = _open_service(tmp_path)
    gate = asyncio.Event()
    finished = set()

    async def source(sub, cursor):
        await gate.wait()
        yield EventPage((SourceEvent("same-id", time(), {}),), "done")
        finished.add(sub.subscription_id)
        await asyncio.Event().wait()

    service.register_event_source("test", source)
    try:
        for _ in range(33):
            await service.subscribe_thread(
                "thread", server="s", event="e", source="test", coalesce=_POLICY
            )
        commits = _trace_commits(store._connection)
        gate.set()
        await _wait(lambda: len(finished) == 33)
        assert 3 <= len(commits) <= 6
        assert len(store.list_deliveries()) == 33
        assert all(row["cursor"] == "done" for row in store._subscriptions())
    finally:
        store._connection.set_trace_callback(None)
        await service.aclose()
        store.close()


def _update(key):
    now = time()
    item = ThreadDelivery(
        key,
        "thread",
        "test_event",
        "Review",
        now,
        "pending",
        None,
        {"subscription_id": key, "event_id": key, "timestamp": now, "data": {}},
    )
    return item, key, _POLICY


async def test_failed_member_rolls_back_only_its_own_delivery(tmp_path):

    store, service = _open_service(tmp_path)
    try:
        store._connection.execute(
            """CREATE TRIGGER reject_bad BEFORE INSERT ON service_event_members
            WHEN NEW.subscription_id='bad'
            BEGIN SELECT RAISE(ABORT,'bad input'); END"""
        )
        queue = service._subscriptions._events
        results = await asyncio.gather(
            *(queue.submit(_update(key)) for key in ("first", "bad", "last")),
            return_exceptions=True,
        )
        assert results[0] == "first" and results[2] == "last"
        assert isinstance(results[1], sqlite3.IntegrityError)
        assert {item.delivery_id for item in store.list_deliveries()} == {
            "first",
            "last",
        }
    finally:
        await service.aclose()
        store.close()


async def test_cancel_before_flush_skips_member(tmp_path):
    store, service = _open_service(tmp_path)
    try:
        queue = service._subscriptions._events
        cancelled = asyncio.create_task(queue.submit(_update("cancelled")))
        good = asyncio.create_task(queue.submit(_update("good")))
        asyncio.get_running_loop().call_soon(cancelled.cancel)
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert await good == "good"
        assert [item.delivery_id for item in store.list_deliveries()] == ["good"]
    finally:
        await service.aclose()
        store.close()


async def test_commit_failure_rejects_all_receipts_and_allows_retry(tmp_path):
    store, service = _open_service(tmp_path)
    queue = service._subscriptions._events

    def deny_commit(action, arg, *_):
        if action == sqlite3.SQLITE_TRANSACTION and arg == "COMMIT":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    async def submit():
        return await asyncio.gather(
            *(queue.submit(_update(key)) for key in ("a", "b")), return_exceptions=True
        )

    try:
        store._connection.set_authorizer(deny_commit)
        errors = await submit()
        assert all(isinstance(error, sqlite3.DatabaseError) for error in errors)
        assert not store.list_deliveries()
        store._connection.set_authorizer(None)
        assert await submit() == ["a", "b"]
    finally:
        store._connection.set_authorizer(None)
        await service.aclose()
        store.close()
