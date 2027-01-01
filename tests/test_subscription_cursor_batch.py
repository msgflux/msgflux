"""Batched subscription cursor persistence through the SQLite service store."""

import asyncio
import sqlite3

import pytest

from msgflux.runtime.service import AgentService, ServiceThread, SQLiteServiceStore

pytestmark = pytest.mark.asyncio

_THREAD = "thread"


def _open_service(tmp_path):
    store = SQLiteServiceStore(tmp_path / "subscriptions.sqlite3")
    store.bind_thread(ServiceThread(_THREAD, "agent"))
    return store, AgentService(store=store)


def _add_subscriptions(store, sids):
    for sid in sids:
        store._add_subscription(_THREAD, sid, b"{}")


def _rows(store):
    return {
        row["subscription_id"]: (row["cursor"], row["last_sent"])
        for row in store._subscriptions()
    }


def _trace_commits(connection):
    commits = []

    def trace(sql):
        if sql.strip().upper() == "COMMIT":
            commits.append(sql)

    connection.set_trace_callback(trace)
    return commits


async def test_concurrent_advances_batch_129_subscriptions_into_at_most_three_commits(
    tmp_path,
):
    store, service = _open_service(tmp_path)
    sids = [f"sub-{index}" for index in range(129)]
    _add_subscriptions(store, sids)
    commits = _trace_commits(store._connection)
    try:
        results = await asyncio.gather(
            *(
                service._subscriptions._advance(sid, f"cursor-{index}", float(index))
                for index, sid in enumerate(sids)
            )
        )
        assert results == [True] * len(sids)
        assert 1 <= len(commits) <= 3
        assert _rows(store) == {
            sid: (f"cursor-{index}", float(index)) for index, sid in enumerate(sids)
        }
    finally:
        store._connection.set_trace_callback(None)
        await service.aclose()
        store.close()


async def test_missing_subscription_returns_false(tmp_path):
    store, service = _open_service(tmp_path)
    try:
        assert await service._subscriptions._advance("missing", "cursor", 1.0) is False
        assert not store._subscriptions()
    finally:
        await service.aclose()
        store.close()


async def test_sqlite_trigger_rolls_back_group_and_later_advances_recover(tmp_path):
    store, service = _open_service(tmp_path)
    sids = ["first", "bad", "last"]
    _add_subscriptions(store, sids)
    try:
        store._connection.execute(
            """CREATE TRIGGER reject_bad_cursor
            BEFORE UPDATE ON service_subscriptions
            WHEN OLD.subscription_id = 'bad'
            BEGIN
                SELECT RAISE(ABORT, 'injected cursor failure');
            END"""
        )
        store._connection.commit()
        results = await asyncio.gather(
            *(
                service._subscriptions._advance(sid, f"failed-{sid}", 1.0)
                for sid in sids
            ),
            return_exceptions=True,
        )
        assert all(isinstance(result, sqlite3.IntegrityError) for result in results)
        assert all("injected cursor failure" in str(result) for result in results)
        assert not store._connection.in_transaction
        assert _rows(store) == dict.fromkeys(sids, (None, None))

        store._connection.execute("DROP TRIGGER reject_bad_cursor")
        store._connection.commit()
        results = await asyncio.gather(
            *(
                service._subscriptions._advance(sid, f"recovered-{sid}", 2.0)
                for sid in sids
            )
        )
        assert results == [True] * len(sids)
        assert _rows(store) == {sid: (f"recovered-{sid}", 2.0) for sid in sids}
    finally:
        await service.aclose()
        store.close()


async def test_cancelled_advance_is_skipped_before_flush_and_flusher_recovers(
    tmp_path,
):
    store, service = _open_service(tmp_path)
    _add_subscriptions(store, ["cancelled", "kept"])
    try:
        task = asyncio.create_task(
            service._subscriptions._advance("cancelled", "cancelled-cursor", 1.0)
        )
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await service._subscriptions._advance("kept", "kept-cursor", 2.0) is True
        assert _rows(store) == {
            "cancelled": (None, None),
            "kept": ("kept-cursor", 2.0),
        }

        assert (
            await service._subscriptions._advance("cancelled", "later-cursor", 3.0)
            is True
        )
        assert _rows(store) == {
            "cancelled": ("later-cursor", 3.0),
            "kept": ("kept-cursor", 2.0),
        }
    finally:
        await service.aclose()
        store.close()


async def test_mixed_owners_and_removed_listener_share_one_commit(tmp_path):
    store, service = _open_service(tmp_path)
    _add_subscriptions(store, ["shared"])
    store._add_subscription("agent", "shared", b"{}", agent=True)
    commits = _trace_commits(store._connection)
    try:
        advance = service._subscriptions._advance
        assert await asyncio.gather(
            advance("shared", "one", 1.0),
            advance("gone", "missing", None),
            advance("shared", "two", 2.0, agent=True),
        ) == [True, False, True]
        assert len(commits) == 1
        assert _rows(store) == {"shared": ("one", 1.0)}
        (row,) = store._subscriptions(agent=True)
        assert (row["cursor"], row["last_sent"]) == ("two", 2.0)
    finally:
        store._connection.set_trace_callback(None)
        await service.aclose()
        store.close()
