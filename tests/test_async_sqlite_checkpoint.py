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
        fetch = Mock(wraps=store._item_rows)
        monkeypatch.setattr(store, "_item_rows", fetch)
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
    fetch = store._item_rows

    def signal(*args):
        first.set()
        return fetch(*args)

    try:
        await service.open_thread("main", thread_id="t")
        monkeypatch.setattr(store, "_item_rows", signal)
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
@pytest.mark.parametrize("handoff", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
async def test_async_full_commit_joins_writer_and_tracks_result(
    store, monkeypatch, rollback, handoff
):
    manual = _ManualRun(store)
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    thread_id = threading.get_ident()
    method = "_prepare_revision_state" if handoff else "_normalize_state"
    original_method = getattr(store, method)

    def hanging(*args, **kwargs):
        assert threading.get_ident() != thread_id
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        result = original_method(*args, **kwargs)
        if rollback:
            raise ValueError("rollback")
        return result

    monkeypatch.setattr(store, method, hanging)
    original = manual.messages._to_state()
    options = manual.agent._stream_snapshot_options(manual.messages) if handoff else {}
    manual.run.set_extension("flag", "before")

    async def save():
        with execution_context(scope=manual.scope), agent_run_context(manual.run):
            await manual.agent._acheckpoint_save(
                manual.messages,
                {},
                status="streaming" if handoff else "running",
                **options,
            )

    task = asyncio.create_task(save())
    try:
        await asyncio.wait_for(started.wait(), 3)
        assert manual.messages._shared_count == (len(manual.messages) if handoff else 0)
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


@pytest.mark.parametrize("status", ["running", "streaming", "handoff"])
@pytest.mark.parametrize(
    "change", ["none", "annotation", "nested", "replace", "append"]
)
@pytest.mark.asyncio
async def test_snapshot_verification_during_sqlite_write(
    store, monkeypatch, status, change
):
    from msgflux._private import checkpoint_write
    from msgflux._private.response_metadata import attach_response_metadata
    from msgflux.data.stores._json import fingerprint_items

    manual = _ManualRun(store)
    messages = manual.messages
    handoff = status == "handoff"
    status = "streaming" if handoff else status
    messages._to_state()  # Certify only the existing prefix.
    prefix_size = len(messages)
    messages.add_assistant("answer")
    before = messages.copy()._to_state() if handoff else messages._to_state()
    options = manual.agent._stream_snapshot_options(messages) if handoff else {}
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    scans = []
    compare = checkpoint_write.same_history_copy

    def observe(*args):
        scans.append(True)
        return compare(*args)

    def observe_transaction(sql):
        if sql == "BEGIN IMMEDIATE":
            loop.call_soon_threadsafe(started.set)
            release.wait(5)

    async def save():
        with execution_context(scope=manual.scope), agent_run_context(manual.run):
            await manual.agent._acheckpoint_save(messages, {}, status=status, **options)

    monkeypatch.setattr(checkpoint_write, "same_history_copy", observe)
    store._conn.set_trace_callback(observe_transaction)
    task = asyncio.create_task(save())
    try:
        await asyncio.wait_for(started.wait(), 3)
        assert messages._shared_count == (prefix_size if handoff else 0)
        if change == "annotation":
            attach_response_metadata(
                messages, {"usage": {"output_tokens": 5}}, after_index=0
            )
            # Revalidating the tree cannot resurrect an earlier snapshot.
            messages._to_state()
        elif change == "nested":
            messages[1]["content"] = "edited"
            messages[-1]["content"] = "edited suffix"
        elif change == "replace":
            newer = messages._to_state()
            newer["items"][1]["content"] = "replacement"
            messages._hydrate_state(newer, take_ownership=True)
            messages._to_state()
        elif change == "append":
            messages.add_user("next")
    finally:
        release.set()
        await task
        store._conn.set_trace_callback(None)
    assert manual.state()["messages"] == before
    if change == "none":
        assert not scans
        saved = messages._prefix.saved
        assert saved is not None
        assert saved[1].hexdigest() == fingerprint_items(before["items"], 0)[1]
    else:
        assert messages._prefix.saved is None
        assert bool(scans) == (change != "nested")
        await save()
        assert manual.state()["messages"] == messages._to_state()


@pytest.mark.parametrize(
    "method",
    [
        "_acommit_snapshot",
        "_commit_snapshot",
        "_normalize_state",
        "_store_message_entries",
    ],
)
def test_custom_snapshot_writers_use_comparison(store, monkeypatch, method):
    manual = _ManualRun(store)
    assert manual.agent._snapshot_stamp(store, manual.messages, "running") is not None
    monkeypatch.setattr(store, method, lambda *args: None)
    assert manual.agent._snapshot_stamp(store, manual.messages, "running") is None


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("materialized", [False, True])
def test_restore_steps_pause_after_each_complete_page(
    store, offset, materialized, monkeypatch
):
    from msgflux.data.stores._manifest import MANIFEST_PAGE_SIZE

    count = 2 * MANIFEST_PAGE_SIZE + offset
    _seed(store, count=count)
    state = store._conn.execute("SELECT state FROM checkpoints").fetchone()[0]
    if materialized:
        read = store._iter_message_items
        monkeypatch.setattr(
            store, "_iter_message_items", lambda *a, **kw: list(read(*a, **kw))
        )
    steps = store._restore_steps("service-test", "t", state)
    for _ in range(count // MANIFEST_PAGE_SIZE):
        assert next(steps) is None
    items = next(steps)["messages"]["items"]
    assert [item["item_id"] for item in items] == [str(i) for i in range(count)]
    assert list(steps) == []
