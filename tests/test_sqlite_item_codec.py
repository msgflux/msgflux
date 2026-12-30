"""Mixed-format histories, content addressing and version checks for SQLite."""

import datetime
import math
import sys

import msgspec
import pytest

from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores._item_codec import decode_item_blob, encode_msgpack_item
from msgflux.data.stores._json import decode_json_text, encode_json_text
from msgflux.data.stores.incremental import item_payload_ref
from tests.test_checkpoint_handoff import _capture, _read, _seed

_RUN = ("ns", "thread", "run")


def _message(index, content):
    return {"item_id": f"item-{index}", "role": "user", "content": content}


def _rows(store):
    return dict(
        store._conn.execute(
            "SELECT item_ref, item FROM checkpoint_message_items WHERE thread_id='thread'"
        )
    )


def test_unknown_codec_does_not_create_a_file(tmp_path):
    path = tmp_path / "test.db"
    with pytest.raises(ValueError, match="item_codec"):
        SQLiteCheckpointStore(path, item_codec="other")
    assert not path.exists()


@pytest.mark.parametrize(
    "value",
    [
        2**64,
        -(2**63) - 1,
        datetime.date(2026, 4, 1),
        (1, 2),
        b"bytes",
        {3: "x"},
        float("inf"),
        float("nan"),
    ],
)
def test_fallback_keeps_original_json(value):
    item = {"content": value}
    encoded = encode_msgpack_item(item)
    assert isinstance(encoded, str)
    assert encoded == encode_json_text(item)


def test_nested_unicode_and_numeric_boundaries():
    text = "Ação 📙" * 5000
    size = sys.getsizeof(text)
    numeric = [None, True, False, 1, 1.0, -0.0, sys.float_info.max, 2**64 - 1, -(2**63)]
    item = {"content": text, "meta": numeric}
    binary = encode_msgpack_item(item)
    if sys.implementation.name == "cpython":
        assert sys.getsizeof(text) == size
    assert msgspec.msgpack.decode(binary) == [1, item]
    result = decode_item_blob(binary)
    assert result == item
    assert list(map(type, result["meta"])) == list(map(type, numeric))
    assert math.copysign(1, result["meta"][5]) < 0
    for _ in range(12):
        item = {"next": [item]}
    assert decode_item_blob(encode_msgpack_item(item)) == item


def test_native_validation_only_skips_proven_frames(tmp_path, monkeypatch):
    from msgflux.data.stores import _item_codec
    from msgflux.data.stores.providers import sqlite

    if _item_codec._msgpack_map is None:
        pytest.skip("Requires the optional MessagePack guard")
    store = SQLiteCheckpointStore(tmp_path / "frames.db")
    try:
        _seed(store, text="plain")
        refs = [
            row[0]
            for row in store._conn.execute(
                "SELECT item_ref FROM checkpoint_message_items"
            )
        ]
        assert refs
        seen = []

        def observe(data):
            seen.append(data)
            return decode_item_blob(data)

        monkeypatch.setattr(sqlite, "decode_item_blob", observe)
        store._validate_item_batch("service-test", "t", [], refs)
        assert not seen
        # A valid array16 envelope is outside the compact guard regardless
        # of whether the installed guard supports Unicode strings.
        frame = b"\xdc\x00\x02" + msgspec.msgpack.encode([1, {"text": "ação"}])[1:]
        assert decode_item_blob(frame) == {"text": "ação"}
        with store._conn:
            store._conn.execute(
                "UPDATE checkpoint_message_items SET item=?",
                (frame,),
            )
        store._validate_item_batch("service-test", "t", [], refs)
        assert len(seen) == len(refs)
    finally:
        store.close()


@pytest.mark.parametrize(
    "bad",
    [
        b"\x92\x01",
        msgspec.msgpack.encode([1, {}, "extra"]),
        msgspec.msgpack.encode([1, {}]) + b"junk",
        b"\x92\x02\x80",
        msgspec.msgpack.encode([True, {}]),
        msgspec.msgpack.encode([1, []]),
        msgspec.msgpack.encode([1, {"a": [{"b": b"data"}]}]),
        msgspec.msgpack.encode([1, {"a": [{1: "x"}]}]),
        msgspec.msgpack.encode([1, {"a": float("nan")}]),
        msgspec.msgpack.encode([1, {"a": float("inf")}]),
        msgspec.msgpack.encode([1, {"a": [[[[[[[b"binary"]]]]]]]}]),
        msgspec.msgpack.encode([1, {"a": msgspec.msgpack.Ext(1, b"ext")}]),
    ],
)
def test_invalid_item_never_publishes_an_append(tmp_path, bad):
    store = SQLiteCheckpointStore(tmp_path / "invalid.db", item_codec="msgpack")
    try:
        ack = store.commit_state(*_RUN, {"messages": {"items": [_message(0, "seed")]}})
        with store._conn:
            store._conn.execute("UPDATE checkpoint_message_items SET item=?", (bad,))
        with pytest.raises(ValueError):
            store.load_state(*_RUN)
        with pytest.raises(ValueError):
            store.append_state(*_RUN, [_message(1, "delta")], base=ack.base)
        # Grouped writes report a failed savepoint before the batch finishes.
        # A locked public read waits for the writer to release the connection.
        assert store.load_tail(*_RUN, limit=0).base == ack.base
        assert not store._conn.in_transaction
        assert list(_rows(store).values()) == [bad]
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("group_commit", [True, False])
async def test_mixed_segmented_run_deduplicates_reopens_and_forks(
    tmp_path, group_commit
):
    path = tmp_path / "mixed.db"
    history = [_message(i, f"seed {i}") for i in range(132)]
    store = SQLiteCheckpointStore(path, item_codec="json")
    try:
        ack = store.commit_state(
            *_RUN, {"status": "running", "messages": {"items": history}}
        )
        original = _rows(store)
        assert len(original) == len(history)
        assert all(isinstance(row, str) for row in original.values())
    finally:
        store.close()

    store = SQLiteCheckpointStore(path, group_commit=group_commit)
    try:
        assert store.load_state(*_RUN) == ack.state
        delta = [
            _message(132, "seed 0"),
            _message(133, ["ação", {"ok": True}]),
            _message(134, 2**90),
        ]
        tail = await store.aappend_state(
            *_RUN, delta, base=ack.base, event={"event_type": "saved"}
        )
        history.extend(delta)
        rows = _rows(store)
        assert original.items() <= rows.items()
        assert len(rows) == len(original) + 2
        assert sum(isinstance(x, bytes) for x in rows.values()) == 1
        for ref, data in rows.items():
            payload = (
                decode_item_blob(data)
                if isinstance(data, bytes)
                else decode_json_text(data)
            )
            assert item_payload_ref(payload) == ref
        assert store.load_events(*_RUN) == [{"event_type": "saved"}]
        assert store.load_tail(*_RUN, limit=3).state["messages"]["items"] == delta
        assert (await store._aload_checkpoint(*_RUN))["messages"]["items"] == history
        assert store.read_commits(*_RUN).snapshot["messages"]["items"] == history
        assert store.load_history_page(*_RUN[:2], limit=3).items == tuple(delta)
    finally:
        store.close()

    store = SQLiteCheckpointStore(path, item_codec="json")
    try:
        assert store.load_state(*_RUN)["messages"]["items"] == history
        store.append_state(*_RUN, [_message(135, delta[1]["content"])], base=tail.base)
        assert _rows(store) == rows
        fork = store.fork_run(
            *_RUN, target_thread_id="copy", target_run_id="fork", at_item_id="item-133"
        )
        assert fork["messages"]["items"] == history[:134]
        assert store._conn.execute(
            "SELECT COUNT(*) FROM checkpoint_message_items WHERE thread_id='copy' AND typeof(item)='blob'"
        ).fetchone() == (0,)
    finally:
        store.close()


def test_binary_handoff_keeps_occurrences_independent(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "items.db")
    try:
        _seed(store, text="informação")
        transfer = _capture(store)
        assert len(transfer.rows) == 140
        assert isinstance(transfer.rows[0][0], bytes)
        restored = _read(store, transfer)["messages"]["items"]
        assert not transfer.rows
        restored[0]["content"][0]["text"] = "edit"
        assert restored[1]["content"][0]["text"] == "informação"
    finally:
        store.close()


@pytest.mark.parametrize("manager", ["shared", "thread", "runtime"])
def test_managed_checkpoints_default_to_messagepack(tmp_path, manager):
    from contextlib import ExitStack

    from msgflux.runtime import RuntimeResources, SQLiteAgentBackend
    from msgflux.runtime.agent_resources import AgentResources

    with ExitStack() as resources:
        if manager == "runtime":
            store = RuntimeResources(tmp_path).checkpoint_store("thread")
            resources.callback(store.close)
        else:
            if manager == "shared":
                owner = SQLiteAgentBackend(tmp_path)
                resources.callback(owner.close)
            else:
                owner = AgentResources(tmp_path)
            binding = owner.bind("thread", namespace="ns")
            resources.callback(binding.close)
            store = binding.checkpoint_store
        item = _message(0, "ação")
        store.commit_state(
            *_RUN, {"messages": {"items": [item]}}, event={"event_type": "saved"}
        )
        [row] = _rows(store).values()
        assert isinstance(row, bytes)
        assert msgspec.msgpack.decode(row) == [1, {"role": "user", "content": "ação"}]
        assert store.load_state(*_RUN)["messages"]["items"] == [item]
        assert store.load_events(*_RUN) == [{"event_type": "saved"}]
        assert store._conn.execute(
            "SELECT typeof(state) FROM checkpoints"
        ).fetchone() == ("text",)


@pytest.mark.parametrize("boundary", [None, "99"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_fork_only_consumes_private_decodes(tmp_path, monkeypatch, boundary, wrapped):
    from msgflux.data.stores import base

    store = SQLiteCheckpointStore(tmp_path / "fork.db")
    source = ("service-test", "t", "previous")
    try:
        _seed(store)
        original = store.load_state(*source)
        exposed = []
        decode = store._denormalize_state

        def borrowed(*args, **kwargs):
            state = decode(*args, **kwargs)
            exposed.append(state)
            return state

        def unexpected_copy(value):
            pytest.fail("native fork should not deep-copy a private decoded tree")

        with monkeypatch.context() as patch:
            if wrapped:
                patch.setattr(store, "_denormalize_state", borrowed)
            else:
                patch.setattr(base, "deepcopy", unexpected_copy)
            result = store.fork_run(
                *source,
                target_thread_id="copy",
                target_run_id="fork",
                at_item_id=boundary,
            )
        if wrapped:
            assert exposed[0] == original
        items = result["messages"]["items"]
        assert items == original["messages"]["items"][: 100 if boundary else None]
        items[0]["content"][0]["text"] = "changed"
        assert store.load_state(*source) == original
        assert (
            store.load_state("service-test", "copy", "fork")["messages"]["items"][0]
            == original["messages"]["items"][0]
        )
    finally:
        store.close()


@pytest.mark.parametrize("indexed", [False, True])
def test_validation_preserves_mixed_rows_and_first_missing_ref(
    tmp_path, monkeypatch, indexed
):
    from msgflux.data.stores.providers import sqlite

    store = SQLiteCheckpointStore(tmp_path / "validate.db")
    try:
        store.commit_state(
            *_RUN, {"messages": {"items": [_message(i, str(i)) for i in range(3)]}}
        )
        refs = list(_rows(store))
        with store._conn:
            store._conn.execute(
                "UPDATE checkpoint_message_items SET item=? WHERE item_ref=?",
                ('{"text":"legacy"}', refs[1]),
            )
        if not indexed:
            monkeypatch.setattr(sqlite, "validate_indexed_items", None)
        store._validate_item_batch(*_RUN[:2], [], refs)
        missing = [refs[0], "first", *refs[1:], "second"]
        with pytest.raises(ValueError, match="missing or corrupted") as error:
            store._validate_item_batch(*_RUN[:2], [], missing)
        assert str(error.value).endswith("/'first'")

        # A decoder error must still surface before the missing-key check.
        with store._conn:
            store._conn.execute(
                "UPDATE checkpoint_message_items SET item=? WHERE item_ref=?",
                ("[]", refs[1]),
            )
        with pytest.raises(ValueError, match="missing or corrupted") as error:
            store._validate_item_batch(*_RUN[:2], [], missing)
        assert str(error.value).endswith(repr(refs[1]))
    finally:
        store.close()


@pytest.mark.parametrize("repeat", [False, True])
def test_capture_manifest_order_budget_and_repeated_refs(tmp_path, monkeypatch, repeat):
    from msgflux._private.checkpoint_handoff import HistoryHandoff
    from msgflux.data.stores.providers import sqlite

    store = SQLiteCheckpointStore(tmp_path / "capture.db")
    try:
        store.commit_state(
            *_RUN, {"messages": {"items": [_message(i, str(i)) for i in range(3)]}}
        )
        refs = list(_rows(store))
        with store._conn:
            store._conn.execute(
                "UPDATE checkpoint_message_items SET item=? WHERE item_ref=?",
                ('{"text":"雪"}', refs[1]),
            )
        payloads = _rows(store)
        # JSON decoding can populate the UTF-8 cache before handoff accounting.
        store._decode_item_payload(*_RUN[:2], refs[1], payloads[refs[1]])
        order = [2, 1, 2, 0] if repeat else [2, 1, 0]
        batch = [
            {"item_ref": refs[i], "item_id": f"ação😀-{pos}"}
            for pos, i in enumerate(order)
        ]
        keys = store._batch_item_refs(*_RUN[:2], batch)
        assert keys == [refs[2], refs[1], refs[0]]
        expected = HistoryHandoff()
        for entry in batch:
            expected.add(payloads[entry["item_ref"]], entry["item_id"], validated=True)
        cost = HistoryHandoff().remaining - expected.remaining
        native = sqlite.capture_indexed_items
        calls = []

        def trace(rows, *args):
            calls.append(True)
            return native(reversed(list(rows)), *args)

        if native is not None:
            monkeypatch.setattr(sqlite, "capture_indexed_items", trace)
        for budget in (cost + 1, cost, 1):
            result = HistoryHandoff(remaining=budget)
            store._validate_item_batch(*_RUN[:2], batch, keys, result)
            assert result.rows == (expected.rows if budget > cost else [])
            assert result.remaining == max(0, budget - cost)
        if native is not None and store._has_json_each:
            assert len(calls) == (0 if repeat else 3)
        with store._conn:
            store._conn.execute(
                "UPDATE checkpoint_message_items SET item='[]' WHERE item_ref=?",
                (refs[1],),
            )
        with pytest.raises(ValueError, match="missing or corrupted") as error:
            store._validate_item_batch(
                *_RUN[:2], batch, keys, HistoryHandoff(remaining=1)
            )
        assert str(error.value).endswith(repr(refs[1]))
    finally:
        store.close()


def test_restore_binds_decoder_once_and_detaches_deep_repeated_payloads(
    tmp_path, monkeypatch
):
    from msgflux.data.stores.providers import sqlite

    store = SQLiteCheckpointStore(tmp_path / "deep.db")
    try:
        content = {"nested": [[[[[[["value"]]]]]]]}
        items = [_message(i, content) for i in range(132)]
        store.commit_state(*_RUN, {"messages": {"items": items}})
        assert len(_rows(store)) == 1
        decoder = sqlite.typed_item_decoder
        calls = []

        def bind():
            calls.append(True)
            return decoder()

        monkeypatch.setattr(sqlite, "typed_item_decoder", bind)
        restored = store.load_state(*_RUN)["messages"]["items"]
        assert calls == [True]
        assert restored == items
        restored[0]["content"]["nested"].clear()
        assert restored[1]["content"] == content

        calls.clear()
        page = store.load_history_page(*_RUN[:2], limit=32)
        if store._has_json_each:
            assert calls == [True]
        assert page.items == tuple(items[-32:])
        page.items[0]["content"]["nested"].clear()
        assert page.items[1]["content"] == content
    finally:
        store.close()


def _hint(store, run="run"):
    row = store._conn.execute(
        "SELECT state FROM checkpoints WHERE run_id=?", (run,)
    ).fetchone()
    return msgspec.json.decode(row[0])["_messages"]["payload_size_hint"]


def test_payload_hint_counts_occurrences_and_resets_on_replacement(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "hint.db")
    try:
        items = [_message(i, "repeated") for i in range(127)]
        ack = store.commit_state(*_RUN, {"messages": {"items": items}})
        size = len(next(iter(_rows(store).values())))
        assert _hint(store) == 127 * size
        store.append_state(
            *_RUN, [_message(127, "repeated"), _message(128, "repeated")], base=ack.base
        )
        assert _hint(store) == 129 * size
        store.commit_state(
            *_RUN, {"messages": {"items": items[:2]}}, expected_revision=2
        )
        assert _hint(store) == 2 * size
    finally:
        store.close()


@pytest.mark.parametrize("fallback", [True, False])
def test_oversized_history_skips_capture_but_validates_every_row(
    tmp_path, monkeypatch, fallback
):
    from msgflux._private.checkpoint_handoff import HistoryHandoff
    from msgflux.data.stores.providers import sqlite

    if fallback:
        monkeypatch.setattr(sqlite, "_install_sqlite_guard", None)
    path = tmp_path / "budget.db"
    store = SQLiteCheckpointStore(path)
    items = [_message(0, "large" * 110000), _message(1, "small")]
    try:
        store.commit_state(*_RUN, {"status": "completed", "messages": {"items": items}})
        assert _hint(store) > HistoryHandoff().remaining
    finally:
        store.close()
    store = SQLiteCheckpointStore(path)
    try:

        def validate():
            transfer = HistoryHandoff()
            store._load_latest_for_validation(
                *_RUN[:2], needs_messages=lambda _: False, capture=transfer
            )
            assert transfer.remaining == 0 and not transfer.rows

        def unexpected(*args):
            pytest.fail("should not start a transfer")

        monkeypatch.setattr(sqlite, "capture_indexed_items", unexpected)
        monkeypatch.setattr(HistoryHandoff, "add", unexpected)
        queries = []
        store._conn.set_trace_callback(queries.append)
        validate()
        store._conn.set_trace_callback(None)
        assert any("msgspec_map(" in q for q in queries) == (
            store._conn.has_frame_guard
            and store._has_json_each
            and sqlite.validate_indexed_items is not None
        )
        with store._conn:
            store._conn.execute(
                "UPDATE checkpoint_message_items SET item=? WHERE length(item)<100",
                (b"bad",),
            )
        with pytest.raises(ValueError):
            validate()
    finally:
        store.close()
