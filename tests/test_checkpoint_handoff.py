"""A prompt may reuse immutable rows only from its validated SQLite snapshot."""

import asyncio
from unittest.mock import Mock

import pytest

from msgflux._private.checkpoint_handoff import (
    _HANDOFF_BYTES,
    HistoryHandoff,
    current_handoff,
)
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from tests.test_agent_service import _agent


def _seed(store, thread="t", *, text="original", count=140):
    items = [
        {"role": "user", "content": [{"type": "text", "text": text}], "item_id": str(i)}
        for i in range(count)
    ]
    return store.commit_state(
        "service-test",
        thread,
        "previous",
        {"status": "completed", "messages": {"items": items}},
    )


@pytest.fixture
def history(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "checkpoints.db")
    try:
        _seed(store)
        yield store
    finally:
        store.close()


def _capture(store):
    transfer = HistoryHandoff()
    AgentService._validate_new_input(
        AgentSession(_agent(), checkpoint_store=store), "t", transfer
    )
    return transfer


def _read(store, transfer, thread="t"):
    token = current_handoff.set(transfer)
    try:
        return store.load_latest_run("service-test", thread)
    finally:
        current_handoff.reset(token)


def test_one_shot_reuse_preserves_order_and_mutation_isolation(history, monkeypatch):
    expected = history.load_latest_run("service-test", "t")
    transfer = _capture(history)
    assert len(transfer.rows) == 140
    assert "original" not in repr(transfer)
    fetch = Mock(wraps=history._item_rows)
    monkeypatch.setattr(history, "_item_rows", fetch)
    restored = _read(history, transfer)
    assert restored == expected
    fetch.assert_not_called()
    assert not transfer.rows and transfer.stamp is None
    items = restored["messages"]["items"]
    items[0]["content"][0]["text"] = "changed"
    assert items[1]["content"][0]["text"] == "original"
    assert _read(history, transfer) == expected
    assert fetch.called


def test_partial_restore_cannot_be_reused_after_decoder_error(history, monkeypatch):
    from msgflux.data.stores.providers import sqlite

    expected = history.load_latest_run("service-test", "t")
    transfer = _capture(history)
    first = sqlite.decode_validated_frame(transfer.rows[-1][0])
    decode = Mock(side_effect=[first, ValueError("decode failed")])
    monkeypatch.setattr(sqlite, "decode_validated_frame", decode)
    with pytest.raises(ValueError, match="decode failed"):
        _read(history, transfer)
    assert not transfer.rows and transfer.stamp is None
    assert _read(history, transfer) == expected
    assert decode.call_count == 2


@pytest.mark.parametrize("other_connection", [True, False])
def test_corruption_after_admission_cannot_be_masked(
    history, tmp_path, other_connection
):
    transfer = _capture(history)
    writer = (
        SQLiteCheckpointStore(tmp_path / "checkpoints.db")
        if other_connection
        else history
    )
    try:
        with writer._conn:
            writer._conn.execute("DELETE FROM checkpoint_message_items")
        with pytest.raises(ValueError, match="missing or corrupted"):
            _read(history, transfer)
        assert not transfer.rows
        assert not history._conn.in_transaction
    finally:
        if other_connection:
            writer.close()


def test_fresh_revision_supersedes_admitted_rows(history):
    transfer = _capture(history)
    history.commit_state(
        "service-test",
        "t",
        "next",
        {
            "status": "completed",
            "messages": {"items": [{"role": "user", "content": "fresh"}]},
        },
    )
    assert _read(history, transfer)["messages"]["items"][0]["content"] == "fresh"
    assert not transfer.rows


def test_no_transfer_across_threads_or_connections(history, tmp_path, monkeypatch):
    _seed(history, "other")
    second = SQLiteCheckpointStore(tmp_path / "checkpoints.db")
    try:
        for reader, thread in ((history, "other"), (second, "t")):
            transfer = _capture(history)
            with monkeypatch.context() as patch:
                fetch = Mock(wraps=reader._item_rows)
                patch.setattr(reader, "_item_rows", fetch)
                _read(reader, transfer, thread)
                assert fetch.called
                assert not transfer.rows
    finally:
        second.close()


def test_oversize_and_borrowed_transactions_do_not_transfer(history):
    history._conn.execute("BEGIN")
    try:
        assert not _capture(history).rows
        assert history._conn.in_transaction
    finally:
        history._conn.rollback()
    history.commit_state(
        "service-test",
        "t",
        "large",
        {
            "status": "completed",
            "messages": {
                "items": [
                    {"role": "user", "content": "x" * _HANDOFF_BYTES},
                    {"role": "user", "content": "small"},
                ]
            },
        },
    )
    transfer = _capture(history)
    assert not transfer.rows and transfer.stamp is None
    assert len(_read(history, transfer)["messages"]["items"]) == 2


def test_exact_budget_cannot_leave_a_partial_transfer():
    transfer = HistoryHandoff()
    transfer.add("{}", "a")
    transfer.remaining = _HANDOFF_BYTES - transfer.remaining
    transfer.add("{}", "b")
    transfer.add("{}", "c")
    assert not transfer.rows


@pytest.mark.asyncio
async def test_only_one_pending_history_and_no_idle_retention(history, monkeypatch):
    _seed(history, "other")
    service = AgentService(store=SQLiteServiceStore())
    service.register("main", lambda _: AgentSession(_agent(), checkpoint_store=history))
    waiting = asyncio.Event()
    execute = service._execute

    async def hold(record, worker):
        await waiting.wait()
        return await execute(record, worker)

    monkeypatch.setattr(service, "_execute", hold)
    try:
        for thread in ("t", "other"):
            await service.open_thread("main", thread_id=thread)
            await service.prompt(thread, "hello", request_id="new")
        first = service._workers["t", "new"].history
        assert first is not None and first.rows
        assert service._workers["other", "new"].history is None
        assert current_handoff.get() is None
        waiting.set()
        for thread in ("t", "other"):
            assert (await service.wait(thread, "new")).status == "completed"
        await asyncio.sleep(0)
        assert not first.rows
        assert service._pending_history is None
    finally:
        waiting.set()
        await service.aclose()
        service.store.close()


@pytest.mark.asyncio
async def test_cancelled_worker_releases_unconsumed_rows(history, monkeypatch):
    service = AgentService(store=SQLiteServiceStore())
    service.register("main", lambda _: AgentSession(_agent(), checkpoint_store=history))
    entered = asyncio.Event()

    async def hold(*_args):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(service, "_execute", hold)
    try:
        await service.open_thread("main", thread_id="t")
        await service.prompt("t", "hello", request_id="new")
        await entered.wait()
        worker = service._workers["t", "new"]
        assert worker.history.rows
        worker.task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker.task
        await asyncio.sleep(0)
        assert not worker.history.rows and service._pending_history is None
    finally:
        await service.aclose()
        service.store.close()


def test_external_commit_during_validation_invalidates_snapshot(
    history, tmp_path, monkeypatch
):
    writer = SQLiteCheckpointStore(tmp_path / "checkpoints.db")
    fetch = history._item_rows
    deleted = False

    def interleave(*args):
        nonlocal deleted
        rows = fetch(*args)
        if not deleted:
            with writer._conn:
                writer._conn.execute("DELETE FROM checkpoint_message_items")
            deleted = True
        return rows

    try:
        monkeypatch.setattr(history, "_item_rows", interleave)
        transfer = _capture(history)
        assert deleted and len(transfer.rows) == 140
        with pytest.raises(ValueError, match="missing or corrupted"):
            _read(history, transfer)
        assert not transfer.rows
    finally:
        writer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["admit", "schedule"])
async def test_rejected_prompt_releases_history(history, monkeypatch, stage):
    service = AgentService(store=SQLiteServiceStore())
    service.register("main", lambda _: AgentSession(_agent(), checkpoint_store=history))
    transfer = HistoryHandoff()

    def reject(*args, **kwargs):
        assert transfer.rows
        raise RuntimeError("rejected")

    try:
        await service.open_thread("main", thread_id="t")
        lease = await service.acquire_session("t")
        await lease.aclose()
        with monkeypatch.context() as patch:
            patch.setattr(service, "_reserve_history", lambda session: transfer)
            if stage == "admit":
                patch.setattr(service.store, "admit", reject)
            else:
                patch.setattr(asyncio, "create_task", reject)
            with pytest.raises(RuntimeError, match="rejected"):
                await service.prompt("t", "hello", request_id="new")
        assert not transfer.rows and transfer.stamp is None
        assert service._pending_history is None
    finally:
        await service.aclose()
        service.store.close()


@pytest.mark.asyncio
async def test_worker_releases_rows_before_model_call(history, monkeypatch):
    service = AgentService(store=SQLiteServiceStore())
    agent = _agent()
    service.register("main", lambda _: AgentSession(agent, checkpoint_store=history))
    calls = []
    reply = agent.generator.aforward
    fetch = Mock(wraps=history._item_rows)
    monkeypatch.setattr(history, "_item_rows", fetch)

    async def inspect_worker(*args, **kwargs):
        pending = current_handoff.get()
        calls.append((pending is not None and not pending.rows, fetch.call_count))
        return await reply(*args, **kwargs)

    agent.generator.aforward = inspect_worker
    try:
        await service.open_thread("main", thread_id="t")
        await service.prompt("t", "hello", request_id="new")
        assert (await service.wait("t", "new")).status == "completed"
        assert calls == [(True, 2)]
    finally:
        await service.aclose()
        service.store.close()


@pytest.mark.parametrize("codec", ["json", "msgpack"])
def test_admission_validates_distinct_rows_as_fetched_and_orders_handoff(
    tmp_path, monkeypatch, codec
):
    store = SQLiteCheckpointStore(tmp_path / "ordered.db", item_codec=codec)
    try:
        items = [
            {"role": "user", "content": [{"text": str(i % 3)}], "item_id": str(i)}
            for i in range(9)
        ]
        store.commit_state(
            "service-test",
            "t",
            "previous",
            {"status": "completed", "messages": {"items": items}},
        )
        fetch = store._item_rows
        decode = Mock(wraps=store._decode_item_payload)

        def rows(namespace, thread_id, refs):
            # Return a different order from the manifest and require validation
            # before the next row, even when a payload has several occurrences.
            found = dict(fetch(namespace, thread_id, refs))
            for ref in reversed(refs):
                yield ref, found[ref]
                assert decode.call_args.args[2] == ref

        monkeypatch.setattr(store, "_item_rows", rows)
        monkeypatch.setattr(store, "_decode_item_payload", decode)
        transfer = _capture(store)
        assert decode.call_count == 3
        assert len(transfer.rows) == len(items)
        restored = _read(store, transfer)["messages"]["items"]
        assert restored == items
        restored[0]["content"][0]["text"] = "changed"
        assert restored[3] == items[3]
    finally:
        store.close()


def test_handoff_overflow_clears_previous_pages_and_still_checks_later_rows(
    history, monkeypatch
):
    items = [{"role": "user", "content": str(i), "item_id": str(i)} for i in range(132)]
    # The reader visits the newest 128 first, then the four oldest.
    for i in range(3):
        items[i]["content"] += "x" * (_HANDOFF_BYTES // 2)
    history.commit_state(
        "service-test",
        "t",
        "large",
        {"status": "completed", "messages": {"items": items}},
    )
    # Legacy checkpoints still discover overflow during the transfer.
    with history._conn:
        history._conn.execute(
            "UPDATE checkpoints SET state=json_remove(state, '$._messages.payload_size_hint')"
            " WHERE run_id='large'"
        )
    fetch = history._item_rows
    transfer = HistoryHandoff()

    def rows(namespace, thread_id, refs):
        if len(refs) == 4:
            assert len(transfer.rows) == 128
            found = dict(fetch(namespace, thread_id, refs))
            for ref in refs[1:]:
                yield ref, found[ref]
            assert not transfer.rows and not transfer.remaining
            yield refs[0], b"invalid"
        else:
            yield from fetch(namespace, thread_id, refs)

    monkeypatch.setattr(history, "_item_rows", rows)
    with pytest.raises(ValueError):
        AgentService._validate_new_input(
            AgentSession(_agent(), checkpoint_store=history), "t", transfer
        )
    assert transfer.stamp is None


@pytest.fixture
def verified(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "verified.db")
    try:
        first = _seed(store)
        store.append_state(
            "service-test",
            "t",
            "previous",
            [{"role": "assistant", "item_id": "last", "content": "done"}],
            base=first.base,
        )
        assert store._verified_archive is not None
        yield store
    finally:
        store.close()


def test_verified_admission_defers_payloads_and_preserves_isolation(
    verified, monkeypatch
):
    fetch = Mock(wraps=verified._item_rows)
    monkeypatch.setattr(verified, "_item_rows", fetch)
    transfer = _capture(verified)
    fetch.assert_not_called()
    assert not transfer.rows
    items = _read(verified, transfer)["messages"]["items"]
    assert fetch.called
    assert len(items) == 141
    assert items[-1]["item_id"] == "last"
    items[0]["content"][0]["text"] = "edit"
    assert items[1]["content"][0]["text"] == "original"


@pytest.mark.parametrize("external", [False, True])
def test_verified_admission_rejects_corruption(verified, external):
    writer = SQLiteCheckpointStore(verified.path) if external else verified
    try:
        with writer._conn:
            writer._conn.execute("UPDATE checkpoint_message_items SET item='[]'")
        with pytest.raises(ValueError, match="missing or corrupted"):
            _capture(verified)
    finally:
        if external:
            writer.close()


@pytest.mark.parametrize("change", ["ddl", "transaction", "custom", "receipts"])
def test_verified_admission_falls_back(verified, monkeypatch, change):
    fetch = Mock(wraps=verified._item_rows)
    monkeypatch.setattr(verified, "_item_rows", fetch)
    if change == "ddl":
        verified._conn.execute("CREATE TABLE changed(value INTEGER)")
    elif change == "transaction":
        verified._conn.execute("BEGIN")
    elif change == "custom":
        monkeypatch.setattr(
            verified, "_deserialize_item", Mock(wraps=verified._deserialize_item)
        )
    try:
        state = verified._load_latest_for_validation(
            "service-test",
            "t",
            needs_messages=lambda _: change == "receipts",
            capture=HistoryHandoff(),
        )
        assert fetch.called
        assert ("messages" in state) == (change == "receipts")
    finally:
        if change == "transaction":
            verified._conn.rollback()


def test_custom_decoder_keeps_ownership_of_payload(verified, monkeypatch):
    shared = {"role": "user", "content": "original"}
    monkeypatch.setattr(verified, "_decode_item_payload", lambda *args: shared)
    items = verified.load_latest_run("service-test", "t")["messages"]["items"]
    assert "item_id" not in shared
    assert items[0]["item_id"] == "0" and items[1]["item_id"] == "1"


@pytest.mark.asyncio
async def test_verified_prevalidation_rechecks_snapshot(verified, monkeypatch):
    monkeypatch.setattr(HistoryHandoff, "could_fit", staticmethod(lambda count: False))
    fetch = Mock(wraps=verified._item_rows)
    monkeypatch.setattr(verified, "_item_rows", fetch)
    proof = await verified._aload_checkpoint(
        "service-test", "t", prevalidate=lambda _: False
    )
    assert proof is not None
    fetch.assert_not_called()
    with verified._conn:
        verified._conn.execute("UPDATE checkpoint_message_items SET item='[]'")
    with pytest.raises(ValueError, match="missing or corrupted"):
        verified._load_latest_for_validation(
            "service-test",
            "t",
            needs_messages=lambda _: False,
            proof=proof,
            capture=HistoryHandoff(),
        )


def test_missing_reference_in_repeated_batch_reports_first_missing_key(verified):
    entries = list(
        verified._conn.execute(
            "SELECT item_ref FROM checkpoint_message_items ORDER BY item_ref"
        )
    )
    assert len(entries) == 2
    first, second = (row[0] for row in entries)
    batch = [{"item_ref": ref} for ref in (second, second, first)]
    with verified._conn:
        verified._conn.execute("DELETE FROM checkpoint_message_items")
    with pytest.raises(ValueError, match="missing or corrupted") as error:
        list(verified._iter_message_items("service-test", "t", batch))
    assert str(error.value).endswith(repr(second))


@pytest.mark.parametrize("custom", ["none", "capture", "consume", "python"])
def test_admitted_msgpack_reuses_only_native_validation(history, monkeypatch, custom):
    from msgflux.data.stores import _item_codec
    from msgflux.data.stores.providers import sqlite

    if custom == "python":
        monkeypatch.setattr(_item_codec, "_msgpack_map", None)
    expected = history.load_latest_run("service-test", "t")
    with monkeypatch.context() as patch:
        if custom == "capture":
            patch.setattr(
                history,
                "_decode_item_payload",
                Mock(wraps=history._decode_item_payload),
            )
        transfer = _capture(history)
    if custom == "consume":
        monkeypatch.setattr(
            history, "_deserialize_item", Mock(wraps=history._deserialize_item)
        )
    fast = Mock(wraps=sqlite.decode_validated_frame)
    full = Mock(wraps=sqlite.decode_item_blob)
    monkeypatch.setattr(sqlite, "decode_validated_frame", fast)
    monkeypatch.setattr(sqlite, "decode_item_blob", full)
    assert _read(history, transfer) == expected
    count = len(expected["messages"]["items"])
    if custom in {"none", "python"}:
        assert fast.call_count == count
        full.assert_not_called()
    else:
        fast.assert_not_called()
        assert full.call_count == count


def test_admitted_json_keeps_text_decoder(tmp_path, monkeypatch):
    from msgflux.data.stores.providers import sqlite

    store = SQLiteCheckpointStore(tmp_path / "text.db", item_codec="json")
    try:
        _seed(store, count=3)
        expected = store.load_latest_run("service-test", "t")
        transfer = _capture(store)
        assert transfer.rows
        fast = Mock(wraps=sqlite.decode_validated_frame)
        monkeypatch.setattr(sqlite, "decode_validated_frame", fast)
        assert _read(store, transfer) == expected
        fast.assert_not_called()
    finally:
        store.close()


@pytest.mark.parametrize("gap", [False, True])
def test_admission_buffers_only_unordered_suffix(history, monkeypatch, gap):
    items = [{"role": "user", "content": str(i), "item_id": str(i)} for i in range(6)]
    history.commit_state(
        "service-test",
        "t",
        "distinct",
        {"status": "completed", "messages": {"items": items}},
    )
    transfer = HistoryHandoff()
    read = history._item_rows
    missing = []

    def mixed(namespace, thread_id, refs):
        found = dict(read(namespace, thread_id, refs))
        for ref in refs[:2]:
            yield ref, found[ref]
        assert len(transfer.rows) == 2
        for ref in reversed(refs[2:]):
            if gap and ref == refs[3]:
                missing.append(ref)
                continue
            yield ref, found[ref]

    monkeypatch.setattr(history, "_item_rows", mixed)
    session = AgentSession(_agent(), checkpoint_store=history)
    if gap:
        with pytest.raises(ValueError, match="missing or corrupted") as error:
            AgentService._validate_new_input(session, "t", transfer)
        assert str(error.value).endswith(repr(missing[0]))
        assert transfer.stamp is None
    else:
        AgentService._validate_new_input(session, "t", transfer)
        assert _read(history, transfer)["messages"]["items"] == items
