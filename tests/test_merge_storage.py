import sqlite3

import msgspec
import pytest

from msgflux.runtime.service import (
    CoalescePolicy,
    ServiceThread,
    SQLiteServiceStore,
)

from tests.test_subscription_coalescing import _add

_BODY_LIMIT = 1_048_576


def _preliminary(key, now, sid, data):
    return {
        "subscription_id": sid,
        "events": [{"event_id": key, "timestamp": now, "data": data}],
    }


@pytest.mark.parametrize("char", ["x", "é", "🚀"])
def test_merge_body_limit_uses_encoded_bytes(char):
    store = SQLiteServiceStore()
    store.bind_thread(ServiceThread("t", "agent", None))
    policy = CoalescePolicy("merge", 5, 50)
    try:
        first = _add(store, policy, "a", 10, data={"blob": char * 50_000})
        first_size = len(msgspec.json.encode(first.payload))
        empty = len(
            msgspec.json.encode(_preliminary("b", 11, "listener", {"blob": ""}))
        )
        unit = len(char.encode())
        pad = (_BODY_LIMIT - first_size - empty) // unit
        under = first_size + len(
            msgspec.json.encode(_preliminary("b", 11, "listener", {"blob": char * pad}))
        )
        over = first_size + len(
            msgspec.json.encode(
                _preliminary("b", 11, "listener", {"blob": char * (pad + 1)})
            )
        )
        assert under <= _BODY_LIMIT < over

        merged = _add(store, policy, "b", 11, data={"blob": char * pad})
        assert merged.delivery_id == "a"
        assert merged.available_at == 15
        assert merged.payload["event_count"] == 2
        assert [e["event_id"] for e in merged.payload["events"]] == ["a", "b"]

        split = _add(store, policy, "c", 12, data={"blob": "z"})
        assert split.delivery_id == "c"
        assert split.available_at == 17
        assert split.payload["event_count"] == 1
        assert [e["event_id"] for e in split.payload["events"]] == ["c"]

        claimed, _ = store.claim_delivery(15)
        assert claimed.delivery_id == "a"
        assert claimed.payload["event_count"] == 2
        assert [e["event_id"] for e in claimed.payload["events"]] == ["a", "b"]
        next_item, _ = store.claim_delivery(17)
        assert next_item.delivery_id == "c"
        assert next_item.payload["event_count"] == 1
        assert [e["event_id"] for e in next_item.payload["events"]] == ["c"]
    finally:
        store.close()


def test_merge_duplicate_after_restart_preserves_batch(tmp_path):
    path = tmp_path / "events.db"
    policy = CoalescePolicy("merge", 10, 10)
    store = SQLiteServiceStore(path)
    try:
        store.bind_thread(ServiceThread("t", "agent", None))
        first = _add(
            store,
            policy,
            "a",
            100,
            expiry=200,
            data={"marker": "original-a"},
        )
        merged = _add(
            store,
            policy,
            "b",
            101,
            expiry=150,
            data={"marker": "original-b"},
        )
        assert first.delivery_id == merged.delivery_id == "a"
        assert merged.expires_at == 150
    finally:
        store.close()

    store = SQLiteServiceStore(path)
    try:
        replay = _add(
            store,
            policy,
            "a",
            102,
            expiry=999,
            data={"marker": "replayed-a"},
        )
        assert replay.delivery_id == "a"
        assert replay.available_at == 110
        assert replay.expires_at == 150
        assert replay.payload["event_count"] == 2
        assert [e["event_id"] for e in replay.payload["events"]] == ["a", "b"]
        assert [e["data"]["marker"] for e in replay.payload["events"]] == [
            "original-a",
            "original-b",
        ]

        replay_b = _add(store, policy, "b", 103, expiry=999, data={"marker": "new"})
        assert replay_b.delivery_id == "a"
        assert replay_b.payload == replay.payload
        assert [d.delivery_id for d in store.list_deliveries()] == ["a"]

        appended = _add(
            store,
            policy,
            "c",
            103,
            expiry=120,
            data={"marker": "original-c"},
        )
        assert appended.delivery_id == "a"
        assert appended.available_at == 110
        assert appended.expires_at == 120
        assert appended.payload["event_count"] == 3
        assert [e["event_id"] for e in appended.payload["events"]] == [
            "a",
            "b",
            "c",
        ]

        claimed, _ = store.claim_delivery(110)
        assert claimed.delivery_id == "a"
        assert claimed.payload == appended.payload
    finally:
        store.close()


def test_merge_preserves_nonascii_and_nested_json_across_restart(tmp_path):
    path = tmp_path / "events.db"
    policy = CoalescePolicy("merge", 5, 50)
    first_data = {
        "title": "Ação 日本語 🚀",
        "nested": {
            "items": [1, True, None, {"emoji": "🐍", "ratio": 1.5}],
            "empty": {},
        },
        "quoted": 'linha\n"aspas"\\fim',
        "ключ": "значение",
    }
    second_data = {
        "title": "café",
        "nested": {"deep": [{"label": "λ"}, [], False]},
        "none": None,
    }
    store = SQLiteServiceStore(path)
    try:
        store.bind_thread(ServiceThread("t", "agent", None))
        first = _add(store, policy, "a", 1, expiry=100, data=first_data)
        merged = _add(store, policy, "b", 2, expiry=60, data=second_data)
        assert merged.delivery_id == first.delivery_id == "a"
    finally:
        store.close()

    store = SQLiteServiceStore(path)
    try:
        claimed, _ = store.claim_delivery(6)
        assert claimed.delivery_id == "a"
        assert claimed.available_at == 6
        assert claimed.expires_at == 60
        assert claimed.payload["event_count"] == 2
        assert claimed.payload["events"] == [
            {"event_id": "a", "timestamp": 1, "data": first_data},
            {"event_id": "b", "timestamp": 2, "data": second_data},
        ]
    finally:
        store.close()


def test_merge_append_rolls_back_when_member_trigger_fails():
    store = SQLiteServiceStore()
    store.bind_thread(ServiceThread("t", "agent", None))
    policy = CoalescePolicy("merge", 5, 50)
    try:
        first = _add(store, policy, "a", 100, expiry=200, data={"n": 1})
        assert first.delivery_id == "a"
        store._connection.execute(
            """CREATE TRIGGER fail_append BEFORE INSERT ON service_event_members
            WHEN NEW.dedupe_key='b'
            BEGIN SELECT RAISE(ABORT,'append failed'); END"""
        )
        with pytest.raises(sqlite3.IntegrityError):
            _add(store, policy, "b", 101, expiry=150, data={"n": 2})

        unchanged = _add(
            store,
            policy,
            "a",
            102,
            expiry=120,
            data={"marker": "duplicate"},
        )
        assert unchanged.delivery_id == "a"
        assert unchanged.available_at == 105
        assert unchanged.expires_at == 200
        assert unchanged.payload["event_count"] == 1
        assert unchanged.payload["events"] == [
            {"event_id": "a", "timestamp": 100, "data": {"n": 1}}
        ]

        store._connection.execute("DROP TRIGGER fail_append")
        appended = _add(store, policy, "b", 103, expiry=150, data={"n": 2})
        assert appended.delivery_id == "a"
        assert appended.available_at == 105
        assert appended.expires_at == 150
        assert appended.payload["event_count"] == 2
        assert [e["event_id"] for e in appended.payload["events"]] == ["a", "b"]
    finally:
        store.close()


def test_merge_uses_earliest_expiry_and_becomes_due_immediately():
    store = SQLiteServiceStore()
    store.bind_thread(ServiceThread("t", "agent", None))
    policy = CoalescePolicy("merge", 5, 50)
    try:
        first = _add(store, policy, "a", 100, expiry=120)
        assert first.available_at == 105 and first.expires_at == 120

        later_expiry = _add(store, policy, "b", 101, expiry=130)
        assert later_expiry.delivery_id == "a"
        assert later_expiry.available_at == 105
        assert later_expiry.expires_at == 120

        earlier_expiry = _add(store, policy, "c", 102, expiry=115)
        assert earlier_expiry.delivery_id == "a"
        assert earlier_expiry.available_at == 105
        assert earlier_expiry.expires_at == 115

        immediate = _add(store, policy, "d", 103, expiry=104)
        assert immediate.delivery_id == "a"
        assert immediate.available_at == 103
        assert immediate.expires_at == 104
        assert immediate.payload["event_count"] == 4

        claimed, _ = store.claim_delivery(103)
        assert claimed.delivery_id == "a"
        assert claimed.available_at == 103
        assert claimed.expires_at == 104
        assert [e["event_id"] for e in claimed.payload["events"]] == [
            "a",
            "b",
            "c",
            "d",
        ]
    finally:
        store.close()


def test_ordered_claim_and_append_after_vacuum(tmp_path):
    path = tmp_path / "events.db"
    store = SQLiteServiceStore(path)
    store.bind_thread(ServiceThread("t", "agent", None))
    policy = CoalescePolicy("merge", 10, 50)
    try:
        later = _add(store, policy, "a", 200, sid="later", expiry=400)
        later_batch = _add(store, policy, "b", 201, sid="later", expiry=400)
        earlier = _add(store, policy, "x", 100, sid="earlier", expiry=300)
        earlier_batch = _add(store, policy, "y", 101, sid="earlier", expiry=300)
        assert later_batch.delivery_id == later.delivery_id == "a"
        assert earlier_batch.delivery_id == earlier.delivery_id == "x"
        assert earlier_batch.available_at == 110
        assert later_batch.available_at == 210

        store._connection.execute("VACUUM")

        appended = _add(store, policy, "z", 102, sid="earlier", expiry=300)
        assert appended.delivery_id == "x"
        assert appended.available_at == 110
        assert appended.payload["event_count"] == 3
        assert [e["event_id"] for e in appended.payload["events"]] == [
            "x",
            "y",
            "z",
        ]

        first, _ = store.claim_delivery(210)
        assert first.delivery_id == "x"
        assert first.payload["event_count"] == 3
        assert [e["event_id"] for e in first.payload["events"]] == ["x", "y", "z"]

        second, _ = store.claim_delivery(210, active_threads=("t",))
        assert second.delivery_id == "a"
        assert second.payload["event_count"] == 2
        assert [e["event_id"] for e in second.payload["events"]] == ["a", "b"]
    finally:
        store.close()


def test_open_inline_window_survives_schema_upgrade(tmp_path):
    path = tmp_path / "legacy.db"
    policy = CoalescePolicy("merge", 60, 3)
    store = SQLiteServiceStore(path)
    try:
        store.bind_thread(ServiceThread("t", "agent"))
        first = _add(store, policy, "a", 100, expiry=200)
        db = store._connection
        # Recreate the previous journal representation, including its index.
        db.execute(
            "UPDATE service_deliveries SET payload=?",
            (msgspec.json.encode(first.payload),),
        )
        db.executescript("""
            DROP INDEX service_member_delivery;
            ALTER TABLE service_event_members DROP COLUMN body;
            ALTER TABLE service_event_members DROP COLUMN ordinal;
            ALTER TABLE service_deliveries DROP COLUMN merge_bytes;
            CREATE INDEX service_member_delivery ON service_event_members(delivery_id);
        """)
    finally:
        store.close()

    store = SQLiteServiceStore(path)
    try:
        assert _add(store, policy, "a", 101).payload == first.payload
        _add(store, policy, "b", 102)
        third = _add(store, policy, "c", 103, expiry=210)
        assert third.expires_at == 200
        assert [m["event_id"] for m in third.payload["events"]] == ["a", "b", "c"]
        header, size = store._connection.execute(
            "SELECT payload,merge_bytes FROM service_deliveries"
        ).fetchone()
        assert len(header) + size == len(msgspec.json.encode(third.payload))
        assert msgspec.json.decode(header)["events"] == first.payload["events"]
        assert store.claim_delivery(103)[0].payload == third.payload
    finally:
        store.close()


@pytest.mark.parametrize("single", ["latest", "debounce"])
def test_policy_switch_preserves_pending_windows(single):
    store = SQLiteServiceStore()
    store.bind_thread(ServiceThread("t", "agent", None))
    try:
        merge = CoalescePolicy("merge", 10)
        first = _add(store, merge, "a", 10)
        second = _add(store, CoalescePolicy(single, 10), "b", 11)
        third = _add(store, merge, "c", 12)
        assert len({first.delivery_id, second.delivery_id, third.delivery_id}) == 3
        assert _add(store, merge, "a", 13).payload == first.payload
        assert second.payload["event_id"] == "b"
        assert third.payload["event_count"] == 1
    finally:
        store.close()
