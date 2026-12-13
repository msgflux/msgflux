"""Cooperative SQLite reads and full snapshot publication in async Agents."""

import asyncio
import threading
from unittest.mock import Mock

import pytest

from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.runtime import agent_run_context, execution_context
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from tests.test_agent_incremental_checkpoints import _ManualRun
from tests.test_agent_service import _agent
from tests.test_checkpoint_handoff import _seed


@pytest.fixture
def store(tmp_path):
    db = SQLiteCheckpointStore(tmp_path / "checkpoints.db")
    try:
        yield db
    finally:
        db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("other_connection", [False, True])
async def test_async_read_restarts_on_changed_snapshot(store, other_connection):
    _seed(store, count=500)
    worker = asyncio.create_task(
        store._aload_checkpoint("service-test", "t", "previous")
    )
    await asyncio.sleep(0)
    assert not worker.done()
    assert not store._conn.in_transaction
    assert not store._lock._is_owned()
    writer = SQLiteCheckpointStore(store.path) if other_connection else store
    try:
        _seed(writer, count=500, text="after")
        result = await worker
        assert result == store.load_state("service-test", "t", "previous")
        assert result["messages"]["items"][0]["content"][0]["text"] == "after"
    finally:
        if other_connection:
            writer.close()


@pytest.mark.asyncio
async def test_cancel_read_and_keep_borrowed_snapshot(store):
    _seed(store, count=500)
    reader = asyncio.create_task(store._aload_checkpoint("service-test", "t"))
    await asyncio.sleep(0)
    reader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reader
    assert not store._conn.in_transaction
    store._conn.execute("BEGIN")
    try:
        assert await store._aload_checkpoint(
            "service-test", "t"
        ) == store.load_latest_run("service-test", "t")
        assert store._conn.in_transaction
    finally:
        store._conn.rollback()


@pytest.mark.asyncio
async def test_admission_checks_proof_before_skipping_second_scan(store, monkeypatch):
    _seed(store, count=4096)
    session = AgentSession(_agent(), checkpoint_store=store)
    service = AgentService(store=SQLiteServiceStore())
    try:
        proof = await service._prevalidate_history(session, "t")
        assert proof is not None
        fetch = Mock(wraps=store._fetch_item_texts)
        monkeypatch.setattr(store, "_fetch_item_texts", fetch)
        service._validate_new_input(session, "t", proof=proof)
        fetch.assert_not_called()
        with store._conn:
            store._conn.execute("DELETE FROM checkpoint_message_items")
        with pytest.raises(ValueError, match="missing or corrupted"):
            service._validate_new_input(session, "t", proof=proof)
        assert fetch.called
    finally:
        await service.aclose()
        service.store.close()


@pytest.mark.asyncio
async def test_admission_does_not_hold_service_lock_during_page_walk(
    store, monkeypatch
):
    _seed(store, count=4096)
    service = AgentService(store=SQLiteServiceStore())
    service.register("main", lambda _: AgentSession(_agent(), checkpoint_store=store))
    first = asyncio.Event()
    fetch = store._fetch_item_texts

    def signal(*args):
        first.set()
        return fetch(*args)

    try:
        await service.open_thread("main", thread_id="t")
        monkeypatch.setattr(store, "_fetch_item_texts", signal)
        admission = asyncio.create_task(service.prompt("t", "hello", request_id="new"))
        await asyncio.wait_for(first.wait(), 3)
        assert not service._lock.locked()
        assert not admission.done()
        admission.cancel()
        with pytest.raises(asyncio.CancelledError):
            await admission
        assert service.store._get_receipt("t", "new") is None
        assert not store._conn.in_transaction
        assert service._pending_history is None
    finally:
        await service.aclose()
        service.store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("rollback", [False, True])
async def test_async_full_commit_joins_writer_and_tracks_result(
    store, monkeypatch, rollback
):
    manual = _ManualRun(store)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    thread_id = threading.get_ident()
    normalize = store._normalize_state

    def hanging(*args, **kwargs):
        assert threading.get_ident() != thread_id
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        result = normalize(*args, **kwargs)
        if rollback:
            raise ValueError("rollback")
        return result

    monkeypatch.setattr(store, "_normalize_state", hanging)
    original = manual.messages._to_state()
    manual.run.set_extension("flag", "before")

    async def save():
        with execution_context(scope=manual.scope), agent_run_context(manual.run):
            await manual.agent._acheckpoint_save(manual.messages, {})

    task = asyncio.create_task(save())
    try:
        await asyncio.wait_for(started.wait(), 3)
        manual.messages[-1]["content"] = "changed"
        manual.run.set_extension("flag", "after")
        if not rollback:
            for _ in range(2):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
    finally:
        release.set()
    if rollback:
        with pytest.raises(ValueError, match="rollback"):
            await task
        assert manual.state() is None
        assert manual.run.revision == 0
    else:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert manual.state()["messages"] == original
        assert manual.state()["runtime"]["extensions"]["flag"] == "before"
        assert manual.revision() == manual.run.revision == 1
        assert manual.run._checkpoint_tracker is not None
    assert not store._conn.in_transaction
