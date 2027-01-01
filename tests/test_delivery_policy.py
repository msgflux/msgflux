"""Bounded dispatch, recovery fences and metadata-only operations."""

import sqlite3
from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import msgspec
import pytest

from msgflux.runtime.service import (
    AgentService,
    DeliveryPolicy,
    SQLiteServiceStore,
    ServiceConflictError,
    ServiceThread,
    ThreadDelivery,
)
from msgflux.runtime.service.local import build_manifest_service
from tests.test_thread_delivery import _until


@pytest.mark.parametrize(
    "values",
    [
        {"max_attempts": 0},
        {"max_attempts": True},
        {"max_active_runs": 0},
        {"max_agent_event_runs": True},
        {"initial_delay": 0},
        {"max_delay": float("inf")},
        {"max_delay": 0.1},
    ],
)
def test_delivery_policy_validation(values):
    with pytest.raises(ValueError):
        DeliveryPolicy(**values)


def _new(store, *, budget=2):
    service = AgentService(
        store=store,
        delivery_policy=DeliveryPolicy(
            max_attempts=budget, initial_delay=0.01, max_delay=0.02
        ),
    )
    service.register("a", lambda _: pytest.fail("unexpected factory load"))
    service.register("b", lambda _: pytest.fail("unexpected factory load"))
    return service


@pytest.mark.asyncio
async def test_dead_letter_persists_and_retries_without_reusing_attempt(tmp_path):
    path = tmp_path / "state.db"
    service = _new(SQLiteServiceStore(path))
    try:
        await service.open_thread("a", thread_id="t")
        service._steer_thread = AsyncMock(
            side_effect=RuntimeError("private credential")
        )
        item = await service.enqueue_delivery(
            "t",
            "private input",
            source="board",
            payload={"secret": "private payload"},
            deduplication_key="private key",
        )
        key = item.delivery_id
        await _until(
            lambda: service.store.inspect_delivery(key).status == "dead_letter"
        )
        assert service._steer_thread.await_count == 2
        info = await service.inspect_delivery(key)
        assert info.last_error == "dispatch_error"
        assert info.attempts == 2 and info.next_attempt is None
        assert b"private" not in msgspec.json.encode(info)
        assert (await service.agents_status())[0].dead_letters == 1
        assert await service.agent_activity("a") == (info,)
        assert not await service.agent_activity("b")
        with pytest.raises(ValueError):
            await service.list_deliveries(limit=201)
    finally:
        await service.aclose()
        service.store.close()

    service = _new(SQLiteServiceStore(path))
    try:
        await service.start()
        assert await service.list_deliveries(failed=True) == (info,)
        service._steer_thread = AsyncMock(
            return_value=SimpleNamespace(status="started", run_id="result")
        )
        retried = await service.retry_delivery(key)
        assert retried.status == "pending" and retried.attempts == 2
        with pytest.raises(ServiceConflictError):
            await service.retry_delivery(key)
        await _until(lambda: service.store.inspect_delivery(key).status == "delivered")
        delivered = await service.inspect_delivery(key)
        assert delivered.attempts == 3 and delivered.run_id == "result"
        assert delivered.last_error is None
        assert not await service.list_deliveries(failed=True)
        with pytest.raises(ServiceConflictError):
            await service.retry_delivery(key)
    finally:
        await service.aclose()
        service.store.close()


@pytest.mark.parametrize("active_threads", [(), ("another",)])
def test_lost_ack_after_prompt_commit_is_reconciled_before_dead_letter(active_threads):
    store = SQLiteServiceStore()
    try:
        store.bind_thread(ServiceThread("t", "a"))
        store.enqueue_delivery(
            ThreadDelivery("key", "t", "test", "input", 0, "pending"), "d"
        )
        policy = DeliveryPolicy(max_attempts=1)
        item, _ = store.claim_delivery(1, policy=policy)
        receipt = store.admit("t", item.delivery_id, "input", "space").receipt
        assert (
            store.claim_delivery(62, policy=policy, active_threads=active_threads)[0]
            is None
        )
        info = store.inspect_delivery("key")
        assert info.status == "delivered" and info.run_id == receipt.run_id
        with pytest.raises(ServiceConflictError):
            store.retry_delivery("key")
    finally:
        store.close()


def test_fence_after_lease_expiry_and_replay():
    store = SQLiteServiceStore()
    try:
        now = time()
        store.bind_thread(ServiceThread("t", "a"))
        store.enqueue_delivery(
            ThreadDelivery("key", "t", "test", "input", 0, "pending"), "d"
        )
        policy = DeliveryPolicy(max_attempts=1)
        old, _ = store.claim_delivery(now - 100, policy=policy)
        store.claim_delivery(now, policy=policy)
        assert store.inspect_delivery("key").last_error == "lease_expired"
        store.retry_delivery("key")
        latest, _ = store.claim_delivery(now + 1, policy=policy)
        store.finish_delivery(old, "pending", now + 2)
        assert store.inspect_delivery("key").status == "dispatching"
        store.finish_delivery(latest, "delivered", now + 3)
        assert store.inspect_delivery("key").status == "delivered"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_delivery_policy_from_manifest(tmp_path):
    path = tmp_path / "service.toml"
    path.write_text("""[defaults]
agent = "a"
[agents.a]
factory = "tests.test_service_extension_composition:create_session"
[delivery]
max_attempts = 3
initial_delay = 0.5
max_delay = 4
max_active_runs = 8
max_agent_event_runs = 2
""")
    service = build_manifest_service(path, tmp_path / "runtime", tmp_path)
    try:
        policy = service.delivery_policy
        assert policy.max_attempts == 3
        assert policy.max_active_runs == 8
        assert policy.max_agent_event_runs == 2
        assert [policy.delay(i) for i in range(1, 6)] == [0.5, 1, 2, 4, 4]
    finally:
        await service.aclose()
        service.store.close()


def test_legacy_delivery_schema_upgrades_without_losing_inputs(tmp_path):

    path = tmp_path / "state.db"
    connection = sqlite3.connect(path)
    connection.execute("""CREATE TABLE service_deliveries (
        delivery_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, source TEXT NOT NULL,
        dedupe_key TEXT NOT NULL, content TEXT NOT NULL, payload BLOB,
        available_at REAL NOT NULL, expires_at REAL, next_attempt REAL NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
        UNIQUE(thread_id, source, dedupe_key))""")
    connection.execute("""INSERT INTO service_deliveries VALUES
        ('old','t','schedule','key','test',NULL,10,NULL,10,'pending',2)""")
    connection.commit()
    connection.close()
    store = SQLiteServiceStore(path)
    try:
        store.bind_thread(ServiceThread("t", "a"))
        info = store.inspect_delivery("old")
        assert info.updated_at == 10 and info.attempts == 2
        item, _ = store.claim_delivery(11)
        assert item.content == "test"
    finally:
        store.close()
