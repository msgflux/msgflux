"""Fresh runs may share a proven SQLite prefix without sharing mutable items."""

from contextlib import closing
import gc
import hashlib
import sqlite3
from copy import deepcopy
from unittest.mock import Mock

import pytest

from msgflux._private import checkpoint_write
from msgflux._private.chat_items import item_payload
from msgflux._private.history_copy import HistoryPrefix
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores._json import fingerprint_items
from msgflux.data.stores._manifest import MANIFEST_PAGE_SIZE, _canonical_json
from msgflux.chat_messages import ChatMessages
from msgflux.nn import Agent
from msgflux.runtime import ExecutionScope
from tests.test_checkpoint_restore_validation import _CountingModel


def _item(index):
    return {
        "item_id": str(index),
        "role": "assistant",
        "tool_calls": [{"arguments": {"value": index}}],
    }


def _items(count=MANIFEST_PAGE_SIZE + 1):
    return [_item(index) for index in range(count)]


def _commit(store, items, run="first", *, thread="thread", namespace="ns"):
    return store.commit_state(
        namespace,
        thread,
        run,
        {"status": "completed", "messages": {"items": items}},
        expected_revision=0,
        event={"event_type": "checkpoint"},
    )


@pytest.fixture
def store(tmp_path):
    checkpoints = SQLiteCheckpointStore(tmp_path / "history.db")
    try:
        yield checkpoints
    finally:
        checkpoints.close()


def _count_writes(store, monkeypatch):
    calls = Mock(wraps=store._item_ref)
    monkeypatch.setattr(store, "_item_ref", calls)
    return calls


@pytest.mark.parametrize("length", [129, 255, 256, 257])
@pytest.mark.parametrize("extra", [0, 4, 130])
def test_only_suffix_is_addressed_and_survives_prefix_deletion(
    store, length, extra, monkeypatch
):
    items = _items(length)
    first = _commit(store, items)
    writes = _count_writes(store, monkeypatch)
    items.extend(_item(length + i) for i in range(extra))
    second = _commit(store, items, "second")
    assert writes.call_count == extra
    assert first.revision == second.revision == 1
    assert (
        first.state["_checkpoint"]["stream_id"]
        != second.state["_checkpoint"]["stream_id"]
    )
    assert store.load_state("ns", "thread", "first") == first.state
    assert store.delete_run("ns", "thread", "first")
    assert store.load_state("ns", "thread", "second") == second.state
    assert second.state["messages"]["items"] == items


@pytest.mark.parametrize(
    "change", ["nested", "order", "ids", "truncate", "missing", "opaque"]
)
def test_prefix_change_forces_full_write(store, monkeypatch, change):
    items = _items(150)
    first = _commit(store, items)
    writes = _count_writes(store, monkeypatch)
    if change == "nested":
        # Python considers False and 0 equal. The persisted JSON must distinguish them.
        items[0]["tool_calls"][0]["arguments"]["value"] = False
    elif change == "order":
        items.reverse()
    elif change == "ids":
        items[0]["item_id"] = "replaced"
    elif change == "truncate":
        items.pop()
    elif change == "missing":
        del items[0]["item_id"]
    elif change == "opaque":
        items[0]["tool_calls"][0]["arguments"]["value"] = (1, 2)
    items.append(_item(999))
    _commit(store, items, "new")
    assert writes.call_count == len(items)
    assert store.load_state("ns", "thread", "first") == first.state
    current = store.load_state("ns", "thread", "new")["messages"]["items"]
    if change == "nested":
        assert current[0]["tool_calls"][0]["arguments"]["value"] is False
    elif change == "missing":
        assert current[0]["item_id"]
    elif change == "opaque":
        assert current[0]["tool_calls"][0]["arguments"]["value"] == [1, 2]
    else:
        assert current == items


@pytest.mark.parametrize("external", [True, False])
def test_changed_database_disables_reuse(store, tmp_path, monkeypatch, external):
    items = _items()
    _commit(store, items)
    writer = sqlite3.connect(tmp_path / "history.db") if external else store._conn
    try:
        with writer:
            writer.execute("DELETE FROM checkpoint_message_items")
    finally:
        if external:
            writer.close()
    writes = _count_writes(store, monkeypatch)
    items.append(_item(222))
    ack = _commit(store, items, "second")
    assert writes.call_count == len(items)
    assert store.load_state("ns", "thread", "second") == ack.state


@pytest.mark.parametrize("scope", [{"thread": "another"}, {"namespace": "another"}])
def test_cross_scope_never_shares_rows(store, scope, monkeypatch):
    items = _items()
    _commit(store, items)
    writes = _count_writes(store, monkeypatch)
    _commit(store, items, **scope)
    assert writes.call_count == len(items)


def test_duplicate_suffix_rolls_back_and_does_not_publish_proof(store):
    items = _items()
    first = _commit(store, items)
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        _commit(store, [*items, _item(222), _item(0)], "duplicate")
    assert store.load_state("ns", "thread", "duplicate") is None
    assert store.load_state("ns", "thread", "first") == first.state
    assert store._last_history.base is first.base
    assert not store._conn.in_transaction


def test_commit_failure_cannot_publish_proof(store):
    items = _items()
    first = _commit(store, items)
    store._conn.execute("""
        CREATE TRIGGER reject_new BEFORE INSERT ON checkpoint_commits
        WHEN NEW.run_id = 'rejected' BEGIN SELECT RAISE(ABORT, 'rejected'); END
    """)
    with pytest.raises(sqlite3.IntegrityError, match="rejected"):
        _commit(store, [*items, _item(333)], "rejected")
    assert store._last_history.base is first.base
    assert store.load_state("ns", "thread", "rejected") is None
    retry = _commit(store, [*items, _item(333)], "retry")
    assert store.load_state("ns", "thread", "retry") == retry.state


def test_tracker_uses_only_its_own_commit_digest(store, monkeypatch):
    first = _commit(store, _items())
    fingerprint = Mock(wraps=fingerprint_items)
    monkeypatch.setattr(checkpoint_write, "fingerprint_items", fingerprint)
    tracker = checkpoint_write.tracker_from_commit(first, store)
    assert tracker is not None
    fingerprint.assert_not_called()
    assert store._committed_history_digest(deepcopy(first.base)) is None
    _commit(store, _items(140), "later")
    assert checkpoint_write.tracker_from_commit(first, store) == tracker
    fingerprint.assert_called_once()


@pytest.mark.parametrize("count", [0, 1, 3])
def test_fingerprint_preserves_length_framing(count):
    items = [{"a": 2, "b": 1}, {"key": [True, "é", 1.5]}, {"value": None}]
    frames = [_canonical_json(item) for item in items]
    frames = [len(data).to_bytes(8, "big") + data for data in frames]
    assert fingerprint_items(items, count) == (
        hashlib.sha256(b"".join(frames[:count])).hexdigest(),
        hashlib.sha256(b"".join(frames)).hexdigest(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [True, False])
async def test_agent_hook_can_change_an_earlier_message(store, monkeypatch, edit):
    messages = ChatMessages(namespace="ns", thread_id="thread")
    for index in range(34):
        messages.begin_turn(turn_id=f"turn-{index}")
        messages.add_user(f"previous {index}")
        messages.add_assistant("answer")
        messages.end_turn()
    messages[1]["metadata"] = {"nested": [1]}
    first = _commit(store, messages._to_state()["items"])
    writes = _count_writes(store, monkeypatch)
    agent = Agent(name="ns", model=_CountingModel(), checkpoint_store=store)

    def edit_history(_agent, _args, kwargs):
        if edit:
            kwargs["messages"][1]["metadata"]["nested"].append(2)

    agent.register_forward_pre_hook(edit_history)
    try:
        scope = ExecutionScope(namespace="ns", thread_id="thread", run_id="new")
        await agent.acall("hello", messages=messages, scope=scope)
        latest = store.load_state("ns", "thread", "new")
        items = latest["messages"]["items"]
        assert items[1]["metadata"]["nested"] == ([1, 2] if edit else [1])
        assert writes.call_count == (len(items) if edit else 4)
        assert store.load_state("ns", "thread", "first") == first.state
    finally:
        await agent.aclose()


def _verified_history(store):
    items = _items()
    first = _commit(store, items)
    extra = _item("x1")
    store.append_state("ns", "thread", "first", [extra], base=first.base)
    assert store._verified_archive is not None
    return [*items, extra]


@pytest.mark.parametrize("suffix", [[], [_item("x2")]])
def test_reused_archive_skips_payload_scan_after_new_run(store, monkeypatch, suffix):
    items = _verified_history(store) + suffix
    second = _commit(store, items, "second")
    rows = Mock(wraps=store._item_rows)
    monkeypatch.setattr(store, "_item_rows", rows)
    tail = store.append_state("ns", "thread", "second", [], base=second.base)
    tail = store.append_state("ns", "thread", "second", [_item("x3")], base=tail.base)
    rows.assert_not_called()
    assert store.load_state("ns", "thread", "second")["messages"]["items"] == [
        *items,
        _item("x3"),
    ]
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        store.append_state("ns", "thread", "second", [items[-1]], base=tail.base)


@pytest.mark.parametrize("change", ["ddl", "out_of_order", "long_id"])
def test_reused_archive_falls_back_when_window_is_unproven(store, monkeypatch, change):
    items = _verified_history(store)
    if change == "ddl":
        store._conn.execute("CREATE TABLE unrelated(value TEXT)")
    elif change == "out_of_order":
        items.append(_item("a"))
    else:
        items.append(_item("y" * 4096))
    second = _commit(store, items, "second")
    rows = Mock(wraps=store._item_rows)
    monkeypatch.setattr(store, "_item_rows", rows)
    store.append_state("ns", "thread", "second", [], base=second.base)
    assert rows.called


def test_reused_archive_rechecks_external_corruption(store):
    second = _commit(store, _verified_history(store), "second")
    other = sqlite3.connect(store.path)
    try:
        other.execute(
            "UPDATE checkpoint_message_items SET item='invalid' WHERE rowid=1"
        )
        other.commit()
    finally:
        other.close()
    with pytest.raises(ValueError):
        store.append_state("ns", "thread", "second", [], base=second.base)


def test_reused_archive_cannot_publish_corrupt_suffix_or_advance_on_rollback(store):
    suffix = _item("x2")
    _commit(store, [suffix], "donor")
    store._conn.execute("UPDATE checkpoint_message_items SET item='invalid'")
    store._conn.commit()
    items = _verified_history(store)
    proof = store._verified_archive
    with pytest.raises(ValueError, match="corrupted"):
        _commit(store, [*items, suffix], "failed")
    assert store._verified_archive is proof
    assert store.load_state("ns", "thread", "failed") is None


async def _commit_restored(store, items, owner):
    await store._acommit_snapshot(
        "ns",
        "thread",
        "next",
        {"status": "streaming", "messages": {"items": items}},
        expected_revision=0,
        event=None,
        branch_id=None,
        head_item_id=None,
        extension_state=None,
        restore_token=owner.restore_token,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{"thread": "other"}, {"namespace": "other"}])
@pytest.mark.parametrize("change", ["none", "edit", "external", "interleaved"])
async def test_restored_prefix_after_switch(store, monkeypatch, scope, change):
    original = _items()
    _commit(store, original)
    _commit(store, _items(140), **scope)
    owner = HistoryPrefix()
    state = await store._aload_checkpoint("ns", "thread", prefix=owner)
    assert owner.restore_token is not None
    items = state["messages"]["items"]
    if change == "edit":
        items[0]["tool_calls"][0]["arguments"]["value"] = "changed"
    elif change == "external":
        with closing(sqlite3.connect(store.path)) as writer, writer:
            writer.execute("UPDATE checkpoint_message_items SET updated_at = 0")
    elif change == "interleaved":
        _commit(store, _items(141), "intervening", **scope)
    items.append(_item("new"))
    writes = _count_writes(store, monkeypatch)
    await _commit_restored(store, items, owner)
    assert writes.call_count == (1 if change == "none" else len(items))
    assert store.load_state("ns", "thread", "next")["messages"]["items"] == items
    assert store.load_state("ns", "thread", "first")["messages"]["items"] == original


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", [{"thread": "other"}, {"namespace": "other"}])
@pytest.mark.parametrize("change", ["none", "edit", "write", "expose", "schema"])
async def test_overlapping_restore_uses_own_receipt(store, monkeypatch, scope, change):
    with closing(SQLiteCheckpointStore(store.path)) as writer:
        _commit(writer, _items())
        _commit(writer, _items(140), **scope)
    first, second = HistoryPrefix(), HistoryPrefix()
    state = await store._aload_checkpoint("ns", "thread", prefix=first)
    await store._aload_checkpoint(
        scope.get("namespace", "ns"), scope.get("thread", "thread"), prefix=second
    )
    assert len(store._restore_tokens) == 2
    items = state["messages"]["items"]
    if change == "edit":
        items[0]["role"] = "user"
    elif change == "write":
        with closing(sqlite3.connect(store.path)) as writer, writer:
            writer.execute("UPDATE checkpoint_message_items SET updated_at=0")
    elif change == "schema":
        store._conn.execute("CREATE TABLE changed(value INTEGER)")
    elif change == "expose":
        first.expose()
        assert len(store._restore_tokens) == 1
    items.append(_item("new"))
    writes = _count_writes(store, monkeypatch)
    await _commit_restored(store, items, first)
    assert writes.call_count == (1 if change == "none" else len(items))
    assert len(store._restore_tokens) == 1
    assert store.load_state("ns", "thread", "next")["messages"]["items"] == items
    second.invalidate_item(0)
    assert not store._restore_tokens


@pytest.mark.asyncio
async def test_abandoned_restore_releases_private_receipt(store):
    with closing(SQLiteCheckpointStore(store.path)) as writer:
        _commit(writer, _items())
    owner = HistoryPrefix()
    await store._aload_checkpoint("ns", "thread", prefix=owner)
    assert len(store._restore_tokens) == 1
    del owner
    gc.collect()
    assert not store._restore_tokens


@pytest.mark.asyncio
async def test_restore_identity_is_local_to_store(store, tmp_path, monkeypatch):
    owner = HistoryPrefix()
    with closing(SQLiteCheckpointStore(tmp_path / "other.db")) as other:
        with closing(SQLiteCheckpointStore(other.path)) as writer:
            _commit(writer, _items())
        state = await other._aload_checkpoint("ns", "thread", prefix=owner)
        assert owner.restore_token is not None
    items = state["messages"]["items"]
    writes = _count_writes(store, monkeypatch)
    await _commit_restored(store, items, owner)
    assert writes.call_count == len(items)
    assert store.load_state("ns", "thread", "next")["messages"]["items"] == items


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["deleted", "edited", "trigger"])
@pytest.mark.parametrize("json_each", [True, False])
async def test_stale_restore_encodes_only_missing_payloads(
    store, monkeypatch, change, json_each
):
    store._has_json_each = json_each
    original = _items(2 * MANIFEST_PAGE_SIZE + 1)
    with closing(SQLiteCheckpointStore(store.path)) as writer:
        _commit(writer, original)
        _commit(writer, original, thread="other")
    owner = HistoryPrefix()
    state = await store._aload_checkpoint("ns", "thread", prefix=owner)
    items = state["messages"]["items"]
    if change == "deleted":
        with store._conn:
            store._conn.execute(
                "DELETE FROM checkpoint_message_items WHERE thread_id=? AND item_ref=?",
                ("thread", store._item_ref(item_payload(items[0]))),
            )
    elif change == "edited":
        items[0]["role"] = "user"
    else:
        store._conn.execute(
            "CREATE TRIGGER reject_insert BEFORE INSERT ON checkpoint_message_items "
            "BEGIN SELECT RAISE(ABORT, 'insert attempted'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="insert attempted"):
            await _commit_restored(store, items, owner)
        assert store.load_state("ns", "thread", "next") is None
        return
    items.extend([_item("new"), {**_item("new"), "item_id": "duplicate-payload"}])
    encode = Mock(wraps=store._encode_item)
    monkeypatch.setattr(store, "_encode_item", encode)
    await _commit_restored(store, items, owner)
    assert encode.call_count == 2
    assert store.load_state("ns", "thread", "next")["messages"]["items"] == items
    assert store.load_state("ns", "other", "first")["messages"]["items"] == original


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", [0, 2])
async def test_deferred_restore_encodes_only_missing_payloads_once(
    tmp_path, monkeypatch, missing
):
    from msgflux.data.stores.providers import sqlite

    path = tmp_path / "deferred.db"
    items = _items(2542)
    with closing(SQLiteCheckpointStore(path)) as writer:
        _commit(writer, items)
    store = SQLiteCheckpointStore(path)
    reader = SQLiteCheckpointStore(path)
    try:
        owner = HistoryPrefix()
        restored = await reader._aload_checkpoint("ns", "thread", prefix=owner)
        timeline = restored["messages"]["items"]
        timeline.extend(_item(f"new-{index}") for index in range(missing))
        prepared = Mock(wraps=sqlite.encode_msgpack_item_prepared)
        monkeypatch.setattr(sqlite, "encode_msgpack_item_prepared", prepared)
        encoded = Mock(wraps=store._encode_item)
        monkeypatch.setattr(store, "_encode_item", encoded)
        monkeypatch.setattr(sqlite, "encode_msgpack_item", encoded)
        await _commit_restored(store, timeline, owner)
        assert prepared.call_count == 0
        assert encoded.call_count == missing
        assert store.load_state("ns", "thread", "next")["messages"]["items"] == timeline
    finally:
        reader.close()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("codec", ["json", "msgpack"])
async def test_stale_restore_reuses_validated_hash_inputs(tmp_path, monkeypatch, codec):
    path = tmp_path / "hashes.db"
    items = _items()
    items[0]["text"] = "ação 模型 " * 1024
    items[1]["details"] = {"z": [True, None, 1e-7, -0.0], "a": "🦉"}
    items.append({**items[0], "item_id": "repeated"})
    with closing(SQLiteCheckpointStore(path, item_codec=codec)) as writer:
        _commit(writer, items)
    with closing(SQLiteCheckpointStore(path, item_codec=codec)) as store:
        owner = HistoryPrefix()
        restored = await store._aload_checkpoint("ns", "thread", prefix=owner)
        timeline = restored["messages"]["items"]
        timeline.append(_item("new"))
        expected = fingerprint_items(timeline, 0)[1]
        with store._conn:
            store._conn.execute("UPDATE checkpoint_message_items SET updated_at=0")

        def redundant(*args, **kwargs):
            pytest.fail("a private full rebuild should prepare hash inputs only once")

        with monkeypatch.context() as patch:
            patch.setattr(
                "msgflux.data.stores.providers.sqlite.fingerprint_state", redundant
            )
            patch.setattr(
                "msgflux.data.stores.providers.sqlite.item_payload_ref", redundant
            )
            patch.setattr(
                "msgflux.data.stores.providers.sqlite.build_manifest", redundant
            )
            await _commit_restored(store, timeline, owner)
        assert store._last_history.hash_state.hexdigest() == expected
        expected_refs = {store._item_ref(item_payload(item)) for item in timeline}
        assert {
            row[0]
            for row in store._conn.execute(
                "SELECT item_ref FROM checkpoint_message_items"
            )
        } == expected_refs
        assert store.load_state("ns", "thread", "next")["messages"]["items"] == timeline


@pytest.mark.asyncio
async def test_stale_restore_discards_partial_digest_for_legacy_values(store):
    with closing(SQLiteCheckpointStore(store.path)) as writer:
        _commit(writer, _items())
    owner = HistoryPrefix()
    state = await store._aload_checkpoint("ns", "thread", prefix=owner)
    with store._conn:
        store._conn.execute("UPDATE checkpoint_message_items SET updated_at=0")
    items = state["messages"]["items"]
    items[-1]["legacy"] = ("one", "two")
    await _commit_restored(store, items, owner)
    assert store._last_history is None
    saved = store.load_state("ns", "thread", "next")
    assert saved["messages"]["items"][-1]["legacy"] == ["one", "two"]


@pytest.mark.asyncio
async def test_stale_restore_rejects_duplicate_before_publication(store):
    with closing(SQLiteCheckpointStore(store.path)) as writer:
        _commit(writer, _items())
    owner = HistoryPrefix()
    state = await store._aload_checkpoint("ns", "thread", prefix=owner)
    with store._conn:
        store._conn.execute("UPDATE checkpoint_message_items SET updated_at=0")
    items = state["messages"]["items"]
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        await _commit_restored(store, [*items, items[0]], owner)
    assert store.load_state("ns", "thread", "next") is None


async def _restore_after_restart(store, items):
    with closing(SQLiteCheckpointStore(store.path)) as writer:
        _commit(writer, items)
    state = await store._aload_checkpoint("ns", "thread", prefix=HistoryPrefix())
    assert store._restored_manifest is not None
    return state["messages"]["items"]


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [129, 256, 257])
async def test_restored_manifest_only_writes_suffix(store, monkeypatch, length):
    items = _items(length)
    items[0]["text"] = "histórico" * 100
    items[-1]["item_id"] = "z"
    restored = await _restore_after_restart(store, items)
    restored.append(_item("a"))
    writes = _count_writes(store, monkeypatch)
    commit = _commit(store, restored, "next")
    assert writes.call_count == 1
    # A restored prefix contributes its size without encoding its rows again.
    (size,) = store._conn.execute(
        "SELECT sum(length(item)) FROM checkpoint_message_items"
    ).fetchone()
    assert store._last_history.payload_size == size
    assert store._restored_manifest is None
    assert (
        store._last_history.hash_state.hexdigest() == fingerprint_items(restored, 0)[1]
    )
    rows = Mock(wraps=store._item_rows)
    monkeypatch.setattr(store, "_item_rows", rows)
    tail = store.append_state("ns", "thread", "next", [_item("b")], base=commit.base)
    rows.assert_not_called()
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        store.append_state("ns", "thread", "next", [_item("z")], base=tail.base)
    assert store.delete_run("ns", "thread", "first")
    assert store.load_state("ns", "thread", "next")["messages"]["items"] == [
        *restored,
        _item("b"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["nested", "order", "external", "local", "schema"])
async def test_changed_restored_manifest_falls_back(store, monkeypatch, change):
    items = await _restore_after_restart(store, _items())
    if change == "nested":
        items[1]["tool_calls"][0]["arguments"]["value"] = "edited"
    elif change == "order":
        items.reverse()
    elif change == "schema":
        store._conn.execute("CREATE TABLE changed (value INTEGER)")
    else:
        connection = (
            sqlite3.connect(store.path) if change == "external" else store._conn
        )
        try:
            with connection:
                connection.execute("DELETE FROM checkpoint_message_items")
        finally:
            if connection is not store._conn:
                connection.close()
    writes = _count_writes(store, monkeypatch)
    _commit(store, items, "next")
    assert writes.call_count == len(items)
    assert store.load_state("ns", "thread", "next")["messages"]["items"] == items


@pytest.mark.asyncio
async def test_restored_manifest_rejects_duplicate_suffix(store):
    items = await _restore_after_restart(store, _items())
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        _commit(store, [*items, items[0]], "next")
    assert store.load_state("ns", "thread", "next") is None


@pytest.mark.asyncio
async def test_restored_archive_checks_external_corruption_before_append(store):
    items = await _restore_after_restart(store, _items())
    commit = _commit(store, items, "next")
    assert store._verified_archive is not None
    with closing(sqlite3.connect(store.path)) as other, other:
        other.execute("UPDATE checkpoint_message_items SET item='[]'")
    with pytest.raises(ValueError, match="missing or corrupted"):
        store.append_state("ns", "thread", "next", [_item("x")], base=commit.base)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suffix", "scan_prefix"),
    [([], False), ([_item("x2")], False), ([_item("a")], True)],
)
async def test_private_history_reuses_only_verified_id_ranges(
    store, monkeypatch, suffix, scan_prefix
):
    from msgflux.data.stores.providers import sqlite

    items = _verified_history(store)
    owner = HistoryPrefix()
    store._committed_history_digest(store._last_history.base, owner=owner)
    scans = []
    timeline = items + suffix
    original = sqlite.islice

    def observe(source, *args):
        if source is timeline:
            scans.append(args)
        return original(source, *args)

    monkeypatch.setattr(sqlite, "islice", observe)
    result = await store._acommit_snapshot(
        "ns",
        "thread",
        "second",
        {"messages": {"items": timeline}},
        expected_revision=0,
        branch_id=None,
        head_item_id=None,
        extension_state=None,
        event=None,
        saved=owner.saved,
    )
    assert scans == ([(len(items),)] if scan_prefix else [])
    assert (
        store._last_history.hash_state.hexdigest() == fingerprint_items(timeline, 0)[1]
    )
    assert store.load_state("ns", "thread", "second") == result.state


@pytest.mark.parametrize("suffix", [[_item("0")], [_item("x2"), _item("x2")]])
def test_verified_archive_rejects_duplicate_ids_in_fresh_run(store, suffix):
    items = _verified_history(store)
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        _commit(store, items + suffix, "second")
    assert store.load_state("ns", "thread", "second") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["none", "edited", "legacy", "payload", "other_read", "malformed", "exposed"],
)
async def test_private_manifest_proof_after_restart(store, monkeypatch, change):
    from msgflux.data.stores.providers import sqlite as provider

    with closing(SQLiteCheckpointStore(store.path)) as writer:
        _commit(writer, _items())
    with store._conn:
        if change == "legacy":
            store._conn.execute(
                "UPDATE checkpoints SET state=json_remove(state, '$._messages.history_proof')"
            )
        elif change == "malformed":
            store._conn.execute(
                "UPDATE checkpoints SET state=json_set(state, '$._messages.history_proof', 42)"
            )
        elif change == "payload":
            # Valid JSON at an incorrect content address must not qualify.
            store._conn.execute(
                """UPDATE checkpoint_message_items SET item='{"role":"assistant"}'
                   WHERE rowid=1"""
            )

    owner = HistoryPrefix()
    state = await store._aload_checkpoint("ns", "thread", prefix=owner)
    items = state["messages"]["items"]
    if change == "edited":
        items[0]["role"] = "user"
    elif change == "exposed":
        owner.expose()
    elif change == "other_read":
        await store._aload_checkpoint("ns", "thread", prefix=HistoryPrefix())
    items.append(_item("new"))
    rebuild = Mock(wraps=provider._build_pages)
    monkeypatch.setattr(provider, "_build_pages", rebuild)
    writes = _count_writes(store, monkeypatch)
    await _commit_restored(store, items, owner)
    assert rebuild.call_count == int(
        change in {"legacy", "other_read", "malformed", "exposed"}
    )
    assert writes.call_count == (len(items) if change in {"edited", "payload"} else 1)
    assert store.load_state("ns", "thread", "next")["messages"]["items"] == items
    assert store._last_history.hash_state.hexdigest() == fingerprint_items(items, 0)[1]


def test_stream_format_follows_only_the_reused_sqlite_prefix(store):
    items = [
        {"type": "message", "item_id": str(i)} for i in range(MANIFEST_PAGE_SIZE + 1)
    ]
    first = _commit(store, items)
    original = store._last_history.stream_format
    original.counts = (len(items), 0)
    suffix = {
        "type": "reasoning",
        "role": "assistant",
        "text": "thinking",
        "item_id": "r",
    }
    store.append_state("ns", "thread", "first", [suffix], base=first.base)
    appended = store._last_history.stream_format
    assert appended is not original
    assert appended.through == len(items)
    items.append(suffix)
    _commit(store, items, "next")
    inherited = store._last_history.stream_format
    appended.counts = (len(items), 0)
    assert inherited.through == len(items) - 1
    items[0] = {"role": "assistant", "content": "legacy", "item_id": "0"}
    _commit(store, items, "changed")
    assert store._last_history.stream_format.through == 0


@pytest.mark.parametrize("extra", [1, MANIFEST_PAGE_SIZE])
def test_verified_run_hands_partial_page_to_next_append(store, monkeypatch, extra):
    previous = _verified_history(store)
    items = previous + [_item(f"y{i:03}") for i in range(extra)]
    read = Mock(wraps=store._read_manifest_segment)
    monkeypatch.setattr(store, "_read_manifest_segment", read)
    second = _commit(store, items, "second")
    store.append_state("ns", "thread", "second", [_item("z")], base=second.base)
    read.assert_not_called()
    assert len(store._head_cache) == 1
    assert store.load_state("ns", "thread", "first")["messages"]["items"] == previous
    assert store.load_state("ns", "thread", "second")["messages"]["items"] == [
        *items,
        _item("z"),
    ]


def test_cached_partial_page_cannot_hide_external_corruption(store, monkeypatch):
    items = _verified_history(store)
    head = store._last_history.manifest["head"]
    assert head in store._head_cache
    with closing(sqlite3.connect(store.path)) as writer, writer:
        writer.execute(
            "UPDATE checkpoint_manifest_segments SET data=? WHERE segment_ref=?",
            (b"{}", head),
        )
    # A fresh run can rebuild from its supplied history. Reading the damaged
    # original must still fail even while its decoded head remains cached.
    writes = _count_writes(store, monkeypatch)
    second = _commit(store, [*items, _item("x2")], "second")
    assert writes.call_count == len(items) + 1
    assert store.load_state("ns", "thread", "second") == second.state
    with pytest.raises(ValueError, match="digest mismatch"):
        store.load_state("ns", "thread", "first")


def test_partial_page_rollback_keeps_previous_history(store, monkeypatch):
    items = _verified_history(store)
    previous = store._last_history
    with monkeypatch.context() as patch:
        patch.setattr(
            store, "_capture_archive", Mock(side_effect=RuntimeError("abort"))
        )
        with pytest.raises(RuntimeError, match="abort"):
            _commit(store, [*items, _item("x2")], "failed")
    assert store._last_history is previous
    assert store.load_state("ns", "thread", "failed") is None
    retry = _commit(store, [*items, _item("x3")], "retry")
    assert store.load_state("ns", "thread", "retry") == retry.state
