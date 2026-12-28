"""Cursor boundaries in saved conversation pages."""

import pytest

from msgflux._private.chat_items import item_payload
from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores.history import history_before


@pytest.mark.parametrize("as_iterator", [False, True])
def test_history_before_excludes_cursor_and_newer_occurrences(as_iterator):
    newest_first = [{"item_id": name} for name in ("a3", "u3", "a2", "u2", "a1", "u1")]
    source = iter(newest_first) if as_iterator else newest_first
    assert [item["item_id"] for item in history_before(source, "a2")] == [
        "u2",
        "a1",
        "u1",
    ]


def test_history_cursor_survives_full_checkpoint_commit(checkpoint_store):
    store = checkpoint_store
    namespace, thread_id, run_id = "agent", "thread", "run"
    history = ChatMessages(thread_id=thread_id, namespace=namespace)
    for turn in range(70):
        history.add_user(f"Prompt {turn}")
        history.add_assistant(f"Answer {turn}")
    state = {"status": "running", "messages": history._to_state()}
    first = store.commit_state(namespace, thread_id, run_id, state)
    recent = store.load_history_page(namespace, thread_id, limit=2)
    assert isinstance(recent.at_item_id, str)
    earlier = store.load_history_page(
        namespace, thread_id, limit=2, at_item_id=recent.at_item_id
    )

    current = store.load_state(namespace, thread_id, run_id)
    rewritten = store.commit_state(
        namespace, thread_id, run_id, current, expected_revision=first.revision
    )
    assert rewritten.revision == first.revision + 1
    assert store.load_history_page(namespace, thread_id, limit=2) == recent
    assert (
        store.load_history_page(
            namespace, thread_id, limit=2, at_item_id=recent.at_item_id
        )
        == earlier
    )

    # Reconstructing the same payloads with new IDs creates new occurrences.
    rebuilt = ChatMessages(
        (
            {key: value for key, value in item.items() if key != "item_id"}
            for item in history
        ),
        namespace=namespace,
        thread_id=thread_id,
    )
    store.commit_state(
        namespace,
        thread_id,
        run_id,
        {"status": "running", "messages": rebuilt._to_state()},
        expected_revision=rewritten.revision,
    )
    with pytest.raises(ValueError, match="at_item_id no longer exists"):
        store.load_history_page(
            namespace, thread_id, limit=2, at_item_id=recent.at_item_id
        )


@pytest.mark.parametrize("codec", ["msgpack", "json"])
@pytest.mark.parametrize("older_turns", [1, 64])
def test_sqlite_history_page_reads_only_requested_occurrences(
    tmp_path, codec, older_turns
):
    store = SQLiteCheckpointStore(tmp_path / "page.db", item_codec=codec)
    try:
        items = [
            {
                "item_id": str(i),
                "role": "assistant" if i % 2 else "user",
                "content": str(i),
            }
            for i in range(older_turns * 2)
        ]
        items[-1]["content"] = "x" * (512 * 1024)
        older = items[-1]
        recent = [
            {"item_id": "u", "role": "user", "content": "prompt"},
            {"item_id": "a", "role": "assistant", "content": [{"text": "same"}]},
            {"item_id": "b", "role": "assistant", "content": [{"text": "same"}]},
        ]
        store.commit_state(
            "agent", "thread", "run", {"messages": {"items": items + recent}}
        )
        # The page boundary is in the manifest. The previous payload must be
        # checked only once the caller requests that older page.
        with store._conn:
            deleted = store._conn.execute(
                "DELETE FROM checkpoint_message_items WHERE item_ref=?",
                (store._item_ref(item_payload(older)),),
            )
            assert deleted.rowcount == 1
        page = store.load_history_page("agent", "thread", limit=1)
        assert page.items == tuple(recent)
        assert page.at_item_id == "u"
        page.items[1]["content"][0]["text"] = "edited"
        assert page.items[2] == recent[2]
        with pytest.raises(ValueError, match="missing or corrupted"):
            store.load_history_page(
                "agent", "thread", limit=1, at_item_id=page.at_item_id
            )
        with pytest.raises(ValueError, match="missing or corrupted"):
            store.load_state("agent", "thread", "run")
        oldest = store.load_history_page("agent", "thread", limit=1, at_item_id="0")
        assert oldest.items == () and oldest.at_item_id is None
    finally:
        store.close()


@pytest.fixture
def segmented_history(tmp_path, monkeypatch):
    store = SQLiteCheckpointStore(tmp_path / "seek.db")
    try:
        items = [
            {"item_id": str(i), "role": "user", "content": f"message {i}"}
            for i in range(1024)
        ]
        store.commit_state("agent", "thread", "run", {"messages": {"items": items}})
        reads = []
        read = store._read_manifest_segment

        def observe(namespace, thread_id, ref):
            reads.append(ref)
            return read(namespace, thread_id, ref)

        monkeypatch.setattr(store, "_read_manifest_segment", observe)
        yield store, items, reads
    finally:
        store.close()


def test_seek_rechecks_boundary_segment_and_stops_at_oldest(segmented_history):
    store, items, reads = segmented_history
    cursor = None
    for end in range(len(items), 0, -128):
        reads.clear()
        page = store.load_history_page("agent", "thread", limit=128, at_item_id=cursor)
        assert page.items == tuple(items[end - 128 : end])
        # At an exact boundary the cursor, returned items and lookahead
        # occupy three segments. The walker also verifies the last parent.
        assert len(reads) <= 4
        cursor = page.at_item_id
    assert cursor is None


def test_seek_positions_expire_and_are_bounded(segmented_history, monkeypatch):
    from msgflux.data.stores import _history_seek

    store, items, reads = segmented_history
    now = 100
    monkeypatch.setattr(_history_seek, "monotonic", lambda: now)

    def seek(index):
        reads.clear()
        page = store.load_history_page(
            "agent", "thread", limit=2, at_item_id=str(index)
        )
        assert page.items == tuple(items[index - 2 : index])
        return len(reads)

    assert seek(60) == 8
    assert seek(60) == 1
    assert seek(58) == 1
    now += _history_seek._POSITION_TTL_SECONDS
    assert seek(60) == 8
    for index in range(100, 100 + _history_seek._MAX_POSITIONS):
        seek(index)
    assert seek(60) == 8


@pytest.mark.parametrize("external", [True, False])
def test_seek_never_skips_corrupted_prefix(segmented_history, external):
    store, _, reads = segmented_history
    store.load_history_page("agent", "thread", limit=1, at_item_id="60")
    head = reads[0]
    writer = SQLiteCheckpointStore(store.path) if external else store
    try:
        with writer._conn:
            writer._conn.execute(
                "UPDATE checkpoint_manifest_segments SET data=? WHERE segment_ref=?",
                (b"damaged", head),
            )
        with pytest.raises(ValueError, match="digest mismatch"):
            store.load_history_page("agent", "thread", limit=1, at_item_id="60")
    finally:
        if external:
            writer.close()


def test_seek_bypasses_borrowed_transaction_and_schema_changes(segmented_history):
    store, _, reads = segmented_history

    def seek(cursor):
        reads.clear()
        store.load_history_page("agent", "thread", limit=1, at_item_id=cursor)
        return len(reads)

    assert seek("60") == 8
    store._conn.execute("BEGIN")
    try:
        assert seek("60") == 8
        assert seek("80") == 8
        assert store._conn.in_transaction
    finally:
        store._conn.rollback()
    assert seek("80") == 8
    assert seek("80") == 1
    store._conn.execute("CREATE TABLE other(value TEXT)")
    assert seek("80") == 8


def test_seek_does_not_reuse_cursor_across_threads(segmented_history):
    store, items, reads = segmented_history
    store.commit_state("agent", "other", "run", {"messages": {"items": items}})
    store.load_history_page("agent", "thread", limit=2, at_item_id="60")
    reads.clear()
    page = store.load_history_page("agent", "other", limit=2, at_item_id="60")
    assert len(reads) == 8
    assert page.items == tuple(items[58:60])


def test_seek_bypasses_writable_blob_connections(segmented_history):
    store, _, reads = segmented_history
    store.load_history_page("agent", "thread", limit=1, at_item_id="60")
    with store._conn.blobopen("checkpoint_manifest_segments", "data", 1):
        pass
    reads.clear()
    store.load_history_page("agent", "thread", limit=1, at_item_id="60")
    assert len(reads) == 8


@pytest.mark.parametrize("codec", ["json", "msgpack"])
def test_large_page_stops_before_missing_payload_and_detaches_repeated_tools(
    tmp_path, codec
):
    store = SQLiteCheckpointStore(tmp_path / "bounded.db", item_codec=codec)
    try:
        older = {"item_id": "older", "role": "user", "content": "unavailable"}
        recent = []
        for i in range(40):
            recent.extend(
                [
                    {"item_id": f"u{i}", "role": "user", "content": str(i)},
                    {
                        "item_id": f"tool{i}",
                        "type": "function_call_output",
                        "call_id": "same",
                        "output": {"data": [1]},
                    },
                    {"item_id": f"a{i}", "role": "assistant", "content": "answer"},
                    {"item_id": f"t{i}", "type": "turn", "event": "complete"},
                ]
            )
        store.commit_state(
            "agent", "thread", "run", {"messages": {"items": [older, *recent]}}
        )
        with store._conn:
            deleted = store._conn.execute(
                "DELETE FROM checkpoint_message_items WHERE item_ref=?",
                (store._item_ref(item_payload(older)),),
            )
            assert deleted.rowcount == 1
        page = store.load_history_page("agent", "thread", limit=40)
        assert page.items == tuple(recent)
        assert page.at_item_id == "u0"
        page.items[1]["output"]["data"].clear()
        assert page.items[5]["output"]["data"] == [1]
        with pytest.raises(ValueError, match="missing or corrupted"):
            store.load_history_page(
                "agent", "thread", limit=40, at_item_id=page.at_item_id
            )
    finally:
        store.close()


def test_large_page_batches_without_crossing_cursor(segmented_history, monkeypatch):
    store, items, _ = segmented_history
    queries = []
    store._conn.set_trace_callback(
        lambda sql: queries.append(sql) if "FROM json_each(" in sql else None
    )
    try:
        page = store.load_history_page("agent", "thread", limit=32, at_item_id="144")
    finally:
        store._conn.set_trace_callback(None)
    assert page.items == tuple(items[112:144])
    assert page.at_item_id == "112"
    if store._has_json_each:
        assert len(queries) == 1
    restored = []
    original = store._restore_history_item

    def custom(namespace, thread_id, entry):
        restored.append(entry["item_id"])
        return original(namespace, thread_id, entry)

    monkeypatch.setattr(store, "_restore_history_item", custom)
    earlier = store.load_history_page(
        "agent", "thread", limit=32, at_item_id=page.at_item_id
    )
    assert earlier.items == tuple(items[80:112])
    assert restored == [str(i) for i in range(111, 79, -1)]


def test_large_page_fetches_oversized_blob_separately(tmp_path):
    from msgflux.data.stores.providers.sqlite import _HISTORY_BATCH_BLOB_BYTES

    store = SQLiteCheckpointStore(tmp_path / "large.db", item_codec="msgpack")
    try:
        items = [
            {"item_id": str(i), "role": "user", "content": str(i)} for i in range(32)
        ]
        items[8]["content"] = "x" * _HISTORY_BATCH_BLOB_BYTES
        store.commit_state("agent", "thread", "run", {"messages": {"items": items}})
        queries = []
        store._conn.set_trace_callback(queries.append)
        try:
            page = store.load_history_page("agent", "thread", limit=32)
        finally:
            store._conn.set_trace_callback(None)
        assert page.items == tuple(items)
        if store._has_json_each:
            assert (
                sum(
                    "SELECT item FROM checkpoint_message_items" in sql
                    for sql in queries
                )
                == 1
            )
    finally:
        store.close()


def test_large_page_falls_back_on_reordered_or_missing_rows(
    segmented_history, monkeypatch
):
    store, items, _ = segmented_history
    query = store._json_batch_rows

    def backwards(*args):
        rows = query(*args)
        return reversed(list(rows)) if rows is not None else None

    with monkeypatch.context() as patch:
        patch.setattr(store, "_json_batch_rows", backwards)
        assert store.load_history_page("agent", "thread", limit=32).items == tuple(
            items[-32:]
        )
    with store._conn:
        store._conn.execute(
            "DELETE FROM checkpoint_message_items WHERE item_ref=?",
            (store._item_ref(item_payload(items[-3])),),
        )
    with pytest.raises(ValueError, match="missing or corrupted"):
        store.load_history_page("agent", "thread", limit=32)


def test_cursor_reuses_only_verified_segment_bytes(segmented_history, monkeypatch):
    from msgflux.data.stores import _manifest

    store, items, reads = segmented_history
    first = store.load_history_page("agent", "thread", limit=12)
    positions = store._history_positions
    assert len(positions._segments) == 2
    reads.clear()
    digest = _manifest._ref_for
    checked = []

    def record(raw):
        checked.append(raw)
        return digest(raw)

    monkeypatch.setattr(_manifest, "_ref_for", record)
    second = store.load_history_page(
        "agent", "thread", limit=24, at_item_id=first.at_item_id
    )
    assert second.items == tuple(items[-36:-12])
    assert len(reads) == 2
    assert not checked

    # Simulate different bytes under an unchanged reference and read stamp.
    monkeypatch.setattr(store, "_read_manifest_segment", lambda *_: b"damaged")
    with pytest.raises(ValueError, match="digest mismatch"):
        store.load_history_page(
            "agent", "thread", limit=24, at_item_id=second.at_item_id
        )
    assert checked == [b"damaged"]


def test_cursor_drops_segments_at_end_and_skips_oversized_pages(
    segmented_history, monkeypatch
):
    from msgflux.data.stores import _manifest

    store, items, _ = segmented_history
    positions = store._history_positions
    first = store.load_history_page("agent", "thread", limit=1000)
    assert len(positions._segments) == 2
    last = store.load_history_page(
        "agent", "thread", limit=24, at_item_id=first.at_item_id
    )
    assert last.items == tuple(items[:24])
    assert last.at_item_id is None
    assert not positions._segments
    monkeypatch.setattr(_manifest, "_MAX_CURSOR_SEGMENT_BYTES", 1)
    assert store.load_history_page("agent", "thread", limit=12).items == tuple(
        items[-12:]
    )
    assert not positions._segments


@pytest.mark.parametrize("codec", ["json", "msgpack"])
@pytest.mark.parametrize("count", [1, 50])
def test_chatml_page_preserves_cursor_before_oldest_user(tmp_path, codec, count):
    store = SQLiteCheckpointStore(tmp_path / "turns.db", item_codec=codec)
    try:
        chat = ChatMessages(thread_id="thread", namespace="agent")
        for i in range(count):
            chat.begin_turn(metadata={"index": i})
            chat.add_user(f"question {i}")
            chat.add_assistant(f"answer {i}")
            chat.end_turn()
        state = chat._to_state()
        store.commit_state("agent", "thread", "run", {"messages": state})
        read = store.load_history_page
        raw = read("agent", "thread", limit=count)
        visible = read("agent", "thread", limit=count, _chatml=True)
        assert visible.items == tuple(x for x in raw.items if x["type"] != "turn")
        assert len(visible.items) == count * 2
        assert visible.at_item_id == raw.at_item_id == state["items"][1]["item_id"]
        older = read(
            "agent", "thread", limit=count, at_item_id=visible.at_item_id, _chatml=True
        )
        assert older.items == () and older.at_item_id is None
        assert (
            store.load_state("agent", "thread", "run")["messages"]["items"]
            == state["items"]
        )
    finally:
        store.close()


def test_chatml_page_crosses_batches_of_appended_turn_markers(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "append.db")
    try:
        key = ("agent", "thread", "run")
        items = [
            {"item_id": f"u{i}", "role": "user", "content": str(i)} for i in range(130)
        ]
        store.commit_state(*key, {"messages": {"items": items}})
        markers = [
            {"item_id": f"t{i}", "type": "turn", "event": "pause"} for i in range(32)
        ]
        tail = store.load_tail(*key)
        store.append_state(*key, markers, base=tail.base)
        page = store.load_history_page(*key[:2], limit=24, _chatml=True)
        assert page.items == tuple(items[-24:])
        assert page.at_item_id == "u106"
        assert store.load_history_page(*key[:2], limit=24).items == tuple(
            items[-24:] + markers
        )
        assert store.load_state(*key)["messages"]["items"] == items + markers
    finally:
        store.close()
