"""Revision commits read only the previous checkpoint envelope."""

import json
import sqlite3
from copy import deepcopy

import msgspec
import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import (
    CheckpointConflictError,
    InMemoryCheckpointStore,
    SQLiteCheckpointStore,
)

NAMESPACE = "agent"
THREAD = "thread"
RUN = "run"


@pytest.fixture(params=["memory", "sqlite"])
def store(request, tmp_path):
    if request.param == "sqlite":
        instance = SQLiteCheckpointStore(str(tmp_path / "checkpoints.sqlite3"))
    else:
        instance = InMemoryCheckpointStore()
    try:
        yield instance
    finally:
        close = getattr(instance, "close", None)
        if close is not None:
            close()


def _messages(content="hello", *, count=1):
    return ChatMessages(
        [{"role": "user", "content": f"{content}-{index}"} for index in range(count)],
        namespace=NAMESPACE,
        thread_id=THREAD,
    )._to_state()


def _state(content="hello", *, count=1):
    return {"status": "running", "messages": _messages(content, count=count)}


def _stored_state(store):
    if isinstance(store, SQLiteCheckpointStore):
        row = store._conn.execute(
            "SELECT state FROM checkpoints "
            "WHERE namespace=? AND thread_id=? AND run_id=?",
            (NAMESPACE, THREAD, RUN),
        ).fetchone()
        return json.loads(row[0])
    return store._data[NAMESPACE][THREAD][RUN]["state"]


def _write_stored_state(store, state):
    if isinstance(store, SQLiteCheckpointStore):
        store._conn.execute(
            "UPDATE checkpoints SET state=? "
            "WHERE namespace=? AND thread_id=? AND run_id=?",
            (json.dumps(state), NAMESPACE, THREAD, RUN),
        )
        store._conn.commit()
    else:
        store._data[NAMESPACE][THREAD][RUN]["state"] = state


def _commit_count(store):
    if isinstance(store, SQLiteCheckpointStore):
        return store._conn.execute(
            "SELECT COUNT(*) FROM checkpoint_commits "
            "WHERE namespace=? AND thread_id=? AND run_id=?",
            (NAMESPACE, THREAD, RUN),
        ).fetchone()[0]
    return len(store._data[NAMESPACE][THREAD][RUN].get("commits", []))


def _item_refs(store):
    return [
        entry["item_ref"] for entry in _stored_state(store)["_messages"]["item_entries"]
    ]


def _replace_payload(store, item_ref, *, sqlite_item, memory_item):
    if isinstance(store, SQLiteCheckpointStore):
        store._conn.execute(
            "UPDATE checkpoint_message_items SET item=? "
            "WHERE namespace=? AND thread_id=? AND item_ref=?",
            (sqlite_item, NAMESPACE, THREAD, item_ref),
        )
        store._conn.commit()
    else:
        store._message_items[NAMESPACE][THREAD][item_ref] = memory_item


def _corrupt_payload(store, item_ref):
    _replace_payload(
        store,
        item_ref,
        sqlite_item="{invalid json",
        memory_item=b"\xc1",
    )


def _drop_payloads(store):
    if isinstance(store, SQLiteCheckpointStore):
        store._conn.execute(
            "DELETE FROM checkpoint_message_items WHERE namespace=? AND thread_id=?",
            (NAMESPACE, THREAD),
        )
        store._conn.commit()
    else:
        store._message_items[NAMESPACE][THREAD].clear()


def _first_commit(store, *, state=None):
    return store.commit_state(
        NAMESPACE,
        THREAD,
        RUN,
        _state() if state is None else state,
        expected_revision=0,
    )


def test_commit_does_not_hydrate_previous_state(store, monkeypatch):
    first = _first_commit(store)

    def fail(*args, **kwargs):
        raise AssertionError("commit must not hydrate the previous state")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_denormalize_state", fail)
        second = store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            {"status": "paused"},
            expected_revision=first.revision,
        )

    assert second.revision == first.revision + 1
    assert store.load_state(NAMESPACE, THREAD, RUN)["status"] == "paused"


def test_sqlite_commit_validates_prior_payloads_in_bounded_batches(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "envelope.sqlite3"))
    try:
        _first_commit(store, state=_state(count=1200))
        statements = []
        store._conn.set_trace_callback(statements.append)
        try:
            commit = store.commit_state(
                NAMESPACE,
                THREAD,
                RUN,
                {"status": "paused"},
                expected_revision=1,
            )
        finally:
            store._conn.set_trace_callback(None)

        assert commit.revision == 2
        payload_queries = [
            statement
            for statement in statements
            if "CROSS JOIN checkpoint_message_items" in statement
            or "LEFT JOIN checkpoint_message_items" in statement
            or "SELECT item_ref, item FROM checkpoint_message_items" in statement
        ]
        assert len(payload_queries) == 3
        expected = "json_each(" if store._has_json_each else " IN ("
        assert all(expected in statement for statement in payload_queries)
        assert not [
            statement
            for statement in statements
            if "SELECT item FROM checkpoint_message_items" in statement
        ]
    finally:
        store.close()


def test_commit_inherits_previous_branch_head_and_extensions(store):
    first = store.commit_state(
        NAMESPACE,
        THREAD,
        RUN,
        _state(),
        expected_revision=0,
        branch_id="review",
        head_item_id="head-1",
        extension_state={"budget": {"remaining": 2}},
    )
    second = store.commit_state(
        NAMESPACE,
        THREAD,
        RUN,
        {"status": "paused"},
        expected_revision=first.revision,
    )

    envelope = second.state["_checkpoint"]
    assert envelope["revision"] == 2
    assert envelope["stream_id"] == first.state["_checkpoint"]["stream_id"]
    assert envelope["branch_id"] == "review"
    assert envelope["head_item_id"] == "head-1"
    assert envelope["extensions"] == {"budget": {"remaining": 2}}
    assert store.load_state(NAMESPACE, THREAD, RUN)["_checkpoint"] == envelope


def test_commit_upgrades_legacy_state_without_envelope(store):
    store.save_state(NAMESPACE, THREAD, RUN, _state())
    assert "_checkpoint" not in _stored_state(store)

    commit = store.commit_state(
        NAMESPACE,
        THREAD,
        RUN,
        {"status": "paused"},
        expected_revision=0,
    )

    assert commit.revision == 1
    assert commit.state["_checkpoint"]["branch_id"] is None
    assert store.load_state(NAMESPACE, THREAD, RUN)["status"] == "paused"


@pytest.mark.parametrize(
    ("checkpoint", "match"),
    [
        ({"schema_version": 2}, "schema version"),
        ({"revision": -1}, "revision"),
        ({"branch_id": 4}, "branch_id"),
        ("not-a-mapping", "mapping"),
    ],
)
def test_corrupt_previous_envelope_rejects_commit(store, checkpoint, match):
    _first_commit(store)
    stored = _stored_state(store)
    stored["_checkpoint"] = checkpoint
    _write_stored_state(store, stored)
    before = deepcopy(_stored_state(store))

    with pytest.raises(ValueError, match=match):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            {"status": "paused"},
            expected_revision=1,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ("not-an-entry", "entry is corrupted"),
        ({"item_id": "missing-ref"}, "missing or corrupted"),
    ],
)
def test_corrupt_previous_manifest_rejects_commit(store, entry, match):
    _first_commit(store)
    stored = _stored_state(store)
    stored["_messages"]["item_entries"] = [entry]
    _write_stored_state(store, stored)
    before = deepcopy(_stored_state(store))

    with pytest.raises(ValueError, match=match):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            {"status": "paused"},
            expected_revision=1,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


def test_missing_previous_item_rejects_commit(store):
    _first_commit(store)
    _drop_payloads(store)
    before = deepcopy(_stored_state(store))

    with pytest.raises(ValueError, match="missing or corrupted"):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            {"status": "paused"},
            expected_revision=1,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


def test_commit_rejects_corrupt_previous_payload_even_when_replaced(store):
    _first_commit(store, state=_state("old"))
    old_ref = _item_refs(store)[0]
    _corrupt_payload(store, old_ref)
    before = deepcopy(_stored_state(store))

    with pytest.raises(ValueError):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            _state("replacement"),
            expected_revision=1,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


def test_commit_rejects_retained_corrupt_payload(store):
    _first_commit(store, state=_state("old"))
    old_ref = _item_refs(store)[0]
    _corrupt_payload(store, old_ref)
    before = deepcopy(_stored_state(store))

    with pytest.raises(ValueError):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            _state("old"),
            expected_revision=1,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert _item_refs(store) == [old_ref]
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


def test_commit_rejects_wrong_shaped_previous_payload(store):
    _first_commit(store, state=_state("old"))
    old_ref = _item_refs(store)[0]
    _replace_payload(
        store,
        old_ref,
        sqlite_item=json.dumps("not-an-item"),
        memory_item=msgspec.msgpack.encode("not-an-item"),
    )
    before = deepcopy(_stored_state(store))

    with pytest.raises(ValueError, match="missing or corrupted"):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            _state("replacement"),
            expected_revision=1,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


def test_sqlite_commit_failure_after_validation_rolls_back(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "rollback.sqlite3"))
    try:
        _first_commit(store)
        before = deepcopy(_stored_state(store))
        store._conn.execute(
            "CREATE TRIGGER fail_commit BEFORE INSERT ON checkpoint_commits "
            "BEGIN SELECT RAISE(ABORT, 'injected'); END"
        )
        store._conn.commit()

        with pytest.raises(sqlite3.IntegrityError, match="injected"):
            store.commit_state(
                NAMESPACE,
                THREAD,
                RUN,
                {"status": "paused"},
                expected_revision=1,
                event={"event_type": "should.not.persist"},
            )

        assert _stored_state(store) == before
        assert store.load_events(NAMESPACE, THREAD, RUN) == []
        assert _commit_count(store) == 1

        store._conn.execute("DROP TRIGGER fail_commit")
        store._conn.commit()
        assert (
            store.commit_state(
                NAMESPACE,
                THREAD,
                RUN,
                {"status": "paused"},
                expected_revision=1,
            ).revision
            == 2
        )
    finally:
        store.close()


def test_commit_cas_uses_the_previous_envelope(store):
    first = _first_commit(store)
    with pytest.raises(CheckpointConflictError, match="expected 0, found 1"):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            {"status": "paused"},
            expected_revision=0,
            event={"event_type": "stale"},
        )

    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1
    second = store.commit_state(
        NAMESPACE,
        THREAD,
        RUN,
        {"status": "paused"},
        expected_revision=first.revision,
    )
    assert second.revision == 2


@pytest.mark.parametrize("expected_revision", [True, -1, 1.0, "1"])
def test_invalid_expected_revision_rolls_back(store, expected_revision):
    _first_commit(store)
    before = deepcopy(_stored_state(store))

    with pytest.raises(ValueError, match="expected_revision"):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            {"status": "paused"},
            expected_revision=expected_revision,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


def test_invalid_new_state_rolls_back(store):
    _first_commit(store)
    before = deepcopy(_stored_state(store))
    bad = {
        "status": "running",
        "messages": {
            "items": [
                {"item_id": "duplicate", "role": "user", "content": "one"},
                {"item_id": "duplicate", "role": "user", "content": "two"},
            ]
        },
    }

    with pytest.raises(ValueError, match="Duplicate"):
        store.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            bad,
            expected_revision=1,
            event={"event_type": "should.not.persist"},
        )

    assert _stored_state(store) == before
    assert store.load_events(NAMESPACE, THREAD, RUN) == []
    assert _commit_count(store) == 1


def test_sqlite_independent_connections_use_the_durable_envelope(tmp_path):
    path = str(tmp_path / "concurrent.sqlite3")
    first, second = SQLiteCheckpointStore(path), SQLiteCheckpointStore(path)
    try:
        commit = _first_commit(first)
        with pytest.raises(CheckpointConflictError):
            second.commit_state(
                NAMESPACE,
                THREAD,
                RUN,
                {"status": "paused"},
                expected_revision=0,
            )
        resumed = second.commit_state(
            NAMESPACE,
            THREAD,
            RUN,
            {"status": "paused"},
            expected_revision=commit.revision,
        )
        assert resumed.revision == 2
        assert second.load_state(NAMESPACE, THREAD, RUN)["status"] == "paused"
    finally:
        first.close()
        second.close()


def test_sqlite_prior_validation_streams_unique_payloads_in_manifest_order(
    tmp_path, monkeypatch
):
    store = SQLiteCheckpointStore(tmp_path / "prior.db")
    try:
        state = _state(count=4)
        items = state["messages"]["items"]
        items[2]["content"] = items[0]["content"]
        _first_commit(store, state=state)
        original = store._item_rows
        decode = store._decode_item_payload
        decoded = []

        def rows(*args):
            for ref, text in reversed(list(original(*args))):
                yield ref, text
                assert decoded[-1] == ref

        def observe(namespace, thread_id, ref, text):
            decoded.append(ref)
            return decode(namespace, thread_id, ref, text)

        monkeypatch.setattr(store, "_item_rows", rows)
        monkeypatch.setattr(store, "_decode_item_payload", observe)
        ids = []
        store._commit_envelope_from_state(
            NAMESPACE, THREAD, _stored_state(store), collect_item_ids=ids
        )
        assert len(decoded) == len(set(decoded)) == 3
        assert ids == [item["item_id"] for item in items]
    finally:
        store.close()


def test_sqlite_batch_preserves_exact_keys_and_thread_scope(tmp_path):
    store = SQLiteCheckpointStore(str(tmp_path / "keys.db"))
    try:
        keys = ['a"b', "ç\\β", "a", "a\0b"]
        store._conn.executemany(
            "INSERT INTO checkpoint_message_items "
            "(namespace, thread_id, item_ref, item, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, 0, 0)",
            [(NAMESPACE, THREAD, key, key) for key in keys]
            + [(NAMESPACE, "other", "missing", "wrong")],
        )
        for batch in (keys[:1], keys[:3], keys):
            assert dict(store._item_rows(NAMESPACE, THREAD, batch)) == {
                key: key for key in batch
            }
        # A gap in the middle must not shift the following payload.
        batch = [keys[0], "missing", keys[1]]
        found = store._fetch_item_texts(NAMESPACE, THREAD, batch)
        assert found == {keys[0]: keys[0], keys[1]: keys[1]}
        if store._has_json_each:
            assert all(key is batch[batch.index(key)] for key in found)
        entries = [{"item_ref": key} for key in [*keys[:3], "missing"]]
        with pytest.raises(ValueError, match=r"missing or corrupted.*'missing'"):
            list(store._iter_message_items(NAMESPACE, THREAD, entries))
    finally:
        store.close()


def test_sqlite_batch_falls_back_only_for_missing_json_each(tmp_path, monkeypatch):
    store = SQLiteCheckpointStore(str(tmp_path / "fallback.db"))
    try:
        execute = store._conn.execute
        attempts = []

        def unavailable(sql, args=()):
            if "json_each(" in sql:
                attempts.append(sql)
                if len(attempts) == 1:
                    raise sqlite3.OperationalError("database is locked")
                raise sqlite3.OperationalError("no such table: json_each")
            return execute(sql, args)

        monkeypatch.setattr(store._conn, "execute", unavailable)
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            store._item_rows(NAMESPACE, THREAD, ["a", "b"])
        for _ in range(2):
            assert not list(store._item_rows(NAMESPACE, THREAD, ["a", "b"]))
        assert len(attempts) == 2
    finally:
        store.close()


def test_sqlite_revision_reads_each_segment_once_and_keeps_id_order(
    tmp_path, monkeypatch
):
    store = SQLiteCheckpointStore(str(tmp_path / "segments.db"))
    try:
        state = _state(count=1200)
        items = state["messages"]["items"]
        items[-1]["content"] = items[0]["content"]
        _first_commit(store, state=state)
        stored = _stored_state(store)
        read = store._read_manifest_segment
        seen = []

        def record(namespace, thread_id, ref):
            seen.append(ref)
            return read(namespace, thread_id, ref)

        monkeypatch.setattr(store, "_read_manifest_segment", record)
        ids = []
        store._commit_envelope_from_state(
            NAMESPACE, THREAD, stored, collect_item_ids=ids
        )
        assert ids == [item["item_id"] for item in items]
        assert (
            len(seen)
            == len(set(seen))
            == store._conn.execute(
                "SELECT count(*) FROM checkpoint_manifest_segments"
            ).fetchone()[0]
        )

        # Fail after earlier batches have already validated their payloads.
        with store._conn:
            store._conn.execute(
                "UPDATE checkpoint_manifest_segments SET data=? WHERE segment_ref=?",
                (b"{}", seen[-1]),
            )
        with pytest.raises(ValueError, match="digest mismatch"):
            store.commit_state(
                NAMESPACE, THREAD, RUN, {"status": "paused"}, expected_revision=1
            )
        assert _stored_state(store) == stored
        assert _commit_count(store) == 1
    finally:
        store.close()


@pytest.mark.parametrize("use_json", [False, True])
def test_sqlite_restore_in_manifest_order_with_gaps_and_aliases(
    tmp_path, monkeypatch, use_json
):
    store = SQLiteCheckpointStore(str(tmp_path / "restore.db"))
    try:
        _first_commit(store, state=_state(count=3))
        entries = _stored_state(store)["_messages"]["item_entries"]
        store._has_json_each = use_json
        query = store._json_batch_rows

        def reversed_rows(*args):
            rows = query(*args)
            return None if rows is None else reversed(list(rows))

        monkeypatch.setattr(store, "_json_batch_rows", reversed_rows)
        restored = list(store._iter_message_items(NAMESPACE, THREAD, entries))
        assert [item["content"] for item in restored] == [
            "hello-0",
            "hello-1",
            "hello-2",
        ]
        gap = [entries[0], {"item_ref": "missing"}, entries[2]]
        with pytest.raises(ValueError, match=r"missing or corrupted.*'missing'"):
            next(store._iter_message_items(NAMESPACE, THREAD, gap))
        repeated = list(
            store._iter_message_items(NAMESPACE, THREAD, [*entries, entries[0]])
        )
        assert repeated[0] == repeated[-1]
        assert repeated[0] is not repeated[-1]
    finally:
        store.close()


def test_batch_refs_keep_order_validation_and_custom_readers(tmp_path, monkeypatch):
    from msgflux.data.stores.providers import sqlite

    store = SQLiteCheckpointStore(str(tmp_path / "refs.db"))
    try:
        batch = [{"item_ref": ref} for ref in ("ação", "a", "ação")]
        assert store._batch_item_refs(NAMESPACE, THREAD, batch) == ["ação", "a"]
        with pytest.raises(ValueError, match="Checkpoint message entry is corrupted"):
            store._batch_item_refs(NAMESPACE, THREAD, [*batch, None])
        with pytest.raises(ValueError, match="missing or corrupted"):
            store._batch_item_refs(NAMESPACE, THREAD, [*batch, {"item_ref": ""}])

        def unexpected(*_args):
            raise AssertionError("Custom readers must handle every entry")

        monkeypatch.setattr(sqlite, "_distinct_strings", unexpected)
        monkeypatch.setattr(
            store, "_entry_ref", lambda _ns, _tid, entry: entry["item_ref"].upper()
        )
        assert store._batch_item_refs(NAMESPACE, THREAD, batch) == ["AÇÃO", "A"]
    finally:
        store.close()
