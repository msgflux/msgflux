"""Encoding history must preserve existing wire bytes and ownership."""

import hashlib
import json
import sys

import msgspec
import pytest

from msgflux.data.stores import SQLiteCheckpointStore, _json
from msgflux.data.stores.incremental import item_payload_ref


@pytest.mark.parametrize("unit", ["ação\n", "模型", "🦉", 'é\\"\x00'])
def test_nested_text_uses_transient_utf8_storage(unit):
    text = unit * 8192
    part = {"text": text}
    payload = {"z": [part, part], "a": {"scores": [0.0, -0.0, 1e-7, True, None]}}
    before = sys.getsizeof(text)
    ref = item_payload_ref(payload)
    encoded = _json.encode_json_text(payload)
    prefix, digest = _json.fingerprint_items([payload], 1)
    if sys.implementation.name == "cpython":
        assert sys.getsizeof(text) == before
    assert payload["z"][0] is payload["z"][1] is part
    assert part["text"] is text
    expected = msgspec.json.Encoder(order="sorted").encode(payload)
    assert encoded.encode() == msgspec.json.encode(payload)
    assert ref == "item_" + hashlib.sha256(expected).hexdigest()[:32]
    frame = len(expected).to_bytes(8, "big") + expected
    assert prefix == digest == hashlib.sha256(frame).hexdigest()


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), {"non-native"}, ("tuple",), "\ud800"]
)
def test_legacy_item_ref_keeps_fallback_bytes(value):
    item = {"z": value, "a": "ação" * 2048}
    expected = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
    data = expected.encode("utf-8", "surrogatepass")
    assert _json.encode_json_text(item, sort_keys=True) == expected
    assert item_payload_ref(item) == "item_" + hashlib.sha256(data).hexdigest()[:32]


def test_budget_is_shared_by_nested_values():
    text = "好" * _json._MAX_TRANSIENT_CHARS
    tail = ["é" * 512]
    value = [[text], tail]
    result = _json._prepare(value, transient=True)
    assert result == value
    assert result[1] is tail
    assert _json._prepare(["a" * 1024], transient=True) == ["a" * 1024]
    assert _json._prepare(value, transient=False) is value
    value.append(value)
    assert not _json.is_plain_json(value)
    with pytest.raises(ValueError, match="plain JSON"):
        _json.fingerprint_items([value], 0)


def test_unicode_prefix_reuse_and_nested_edit(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "history.db")
    items = [
        {"item_id": str(i), "role": "user", "content": [{"text": f"{i}" + "á" * 2048}]}
        for i in range(135)
    ]
    try:
        for run in ("initial", "append", "edit"):
            if run == "append":
                items.append({"item_id": "final", "role": "assistant", "content": "ok"})
            if run == "edit":
                items[1]["content"][0]["text"] = "改" * 2048
            store.commit_state("n", "t", run, {"messages": {"items": items}})
            restored = store.load_state("n", "t", run)
            assert restored["messages"]["items"] == items
        original = store.load_state("n", "t", "initial")
        assert (
            original["messages"]["items"][1]["content"][0]["text"] == "1" + "á" * 2048
        )
    finally:
        store.close()


def test_only_eligible_strings_and_their_ancestors_are_copied():
    minimum = _json._MIN_TRANSIENT_CHARS
    shared = {"short": "é" * (minimum - 1), "ascii": "x" * minimum}
    long = "é" * minimum
    item = {"parts": [shared, long], "large": "中" * (_json._MAX_TRANSIENT_CHARS + 1)}
    prepared = _json._prepare(item, transient=True)
    assert prepared == item
    assert prepared["parts"][0] is shared
    assert prepared["parts"][1] is not long
    assert prepared["large"] is item["large"]
    assert _json._prepare(item, transient=False) is item


def test_hash_validation_never_runs_opaque_key_hooks():
    class Key:
        armed = False

        def __hash__(self):
            if self.armed:
                raise AssertionError("unexpected key hash")
            return hash("text")

        def __eq__(self, other):
            if self.armed:
                raise AssertionError("unexpected key comparison")
            return False

    key = Key()
    item = {"text": "é" * 1024, key: 0}
    key.armed = True
    for transient in (True, False):
        with pytest.raises(ValueError, match="plain JSON"):
            _json.fingerprint_items([item], 1, transient=transient)


def test_optional_guard_matches_python(monkeypatch):
    eligible = _json._native_eligible
    if eligible is None:
        pytest.skip("Requires a native msgspec-ext wheel")
    shared = ["hello", None, True, 1.5]
    payload = {"a": shared, "b": shared}
    assert eligible(payload, 512, 262144)
    assert _json._prepare(payload, transient=True) is payload
    text = "é" * 512
    assert _json._prepare(text, transient=False) is text
    assert _json._prepare(text, transient=True) is not text
    values = [payload, {"text": text}, {"x": float("inf")}, {1: "legacy"}]
    encoded = [_json.encode_item_bytes(value) for value in values]
    monkeypatch.setattr(_json, "_native_eligible", None)
    assert encoded == [_json.encode_item_bytes(value) for value in values]


def test_projected_payload_hashes_full_occurrence_and_reuses_private_buffer(
    monkeypatch,
):
    items = [
        {"item_id": 'a"b', "content": "🦉" * 8192, "meta": {"item_id": "nested"}},
        {"item_id": "c", "text": "short"},
        {"a": "last", "item_id": "d"},
    ]
    scratch = bytearray()
    expected = hashlib.sha256()
    for item in items:
        encoded = _json.encode_canonical_json(item)
        expected.update(len(encoded).to_bytes(8, "big"))
        expected.update(encoded)
    for omit in (_json._omit_string, None):
        monkeypatch.setattr(_json, "_omit_string", omit)
        digest = hashlib.sha256()
        for item in items:
            result = _json._projected_payload(digest, item, scratch)
            assert (result is scratch) == (omit is not None)
            assert result == _json.encode_canonical_json(
                {k: v for k, v in item.items() if k != "item_id"}
            )
        assert digest.digest() == expected.digest()


@pytest.mark.parametrize("codec", ["msgpack", "json"])
def test_builtin_checkpoint_codecs_prepare_each_item_once(monkeypatch, codec):
    from msgflux.data.stores._item_codec import encode_msgpack_item

    store = SQLiteCheckpointStore(":memory:", item_codec=codec)
    items = [
        {
            "item_id": f"id-{index}",
            "role": "user" if index % 2 == 0 else "assistant",
            "content": "é" * 1000 + str(index),
        }
        for index in range(8)
    ]
    expected = []
    for item in items:
        payload = {key: value for key, value in item.items() if key != "item_id"}
        encoded = (
            encode_msgpack_item(payload)
            if codec == "msgpack"
            else _json.encode_json_text(payload)
        )
        expected.append((item_payload_ref(payload), encoded))
    calls = []
    original = _json._prepare

    def count_prepare(value, *, transient):
        if type(value) is dict and ("content" in value or "value" in value):
            calls.append(True)
        return original(value, transient=transient)

    monkeypatch.setattr(_json, "_prepare", count_prepare)
    try:
        entries, payloads = store._prepare_append_items(
            "ns", "thread", items, start_index=0
        )
    finally:
        store.close()
    assert len(calls) == len(items)
    assert [entry["item_ref"] for entry in entries] == [ref for ref, _ in expected]
    assert [payloads[ref] for ref, _ in expected] == [
        encoded for _, encoded in expected
    ]


@pytest.mark.parametrize(
    "value",
    [float("inf"), {"non-native"}, ("tuple",), "\ud800", 1 << 1000],
)
def test_prepared_sqlite_encoding_keeps_legacy_fallback_bytes(value, tmp_path):
    from msgflux.data.stores._item_codec import encode_msgpack_item

    store = SQLiteCheckpointStore(str(tmp_path / "legacy.db"))
    item = {"item_id": "legacy", "value": value, "text": "ação" * 1000}
    payload = {"value": value, "text": "ação" * 1000}
    expected_ref = item_payload_ref(payload)
    expected = encode_msgpack_item(payload)
    try:
        entries, payloads = store._prepare_append_items(
            "ns", "thread", [item], start_index=0
        )
    finally:
        store.close()
    assert entries[0]["item_ref"] == expected_ref
    assert payloads[expected_ref] == expected
