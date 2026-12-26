"""Thread deliveries survive process restarts and respect existing admission gates."""

import asyncio
from time import time
from unittest.mock import AsyncMock

import pytest

from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.runtime.service import AgentSession, SQLiteServiceStore, ServiceBusyError
from tests.test_agent_service import _agent, _response, _service

pytestmark = pytest.mark.asyncio


def _make(store=None):
    checkpoints = InMemoryCheckpointStore()
    agent = _agent("delivery")
    agent.checkpoint_store = checkpoints
    return _service(
        lambda _: AgentSession(agent, checkpoint_store=checkpoints), store=store
    ), agent


async def _enqueue(service, key="key", **kwargs):
    return await service.enqueue_delivery(
        "t", "process", source="test", deduplication_key=key, payload={"n": 1}, **kwargs
    )


async def _until(predicate):
    async with asyncio.timeout(4):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_delivery_restart_and_duplicate(tmp_path):
    path = tmp_path / "journal.db"
    service, _ = _make(SQLiteServiceStore(path))
    await service.open_thread("main", thread_id="t")
    item = await _enqueue(service, available_at=time() + 0.05)
    assert item == await _enqueue(service)
    await service.aclose()
    service.store.close()

    service, agent = _make(SQLiteServiceStore(path))
    try:
        await service.start()
        await _until(
            lambda: (
                (row := service.store.get("t", item.delivery_id))
                and row.receipt.status == "completed"
            )
        )
        assert (await service.wait("t", item.delivery_id)).status == "completed"
        assert (await _enqueue(service)).status == "delivered"
        assert agent.generator.aforward.await_count == 1
        assert "untrusted" in service.store.get("t", item.delivery_id).prompt
    finally:
        await service.aclose()
        service.store.close()


async def test_expiry_retry_and_delete():
    service, _ = _make()
    await service.open_thread("main", thread_id="t")
    try:
        service._steer_thread = AsyncMock(side_effect=ServiceBusyError("sealed"))
        await _enqueue(service, expires_at=time() - 1)
        item = await _enqueue(service, "busy")
        await _until(lambda: service._steer_thread.await_count == 1)
        assert (await _enqueue(service)).status == "expired"
        retry = await _enqueue(service, "busy")
        assert retry.status == "pending"
        assert retry.delivery_id == item.delivery_id
        service.store.delete_thread("t")
        assert service.store.claim_delivery(time() + 120)[0] is None
        with pytest.raises(KeyError):
            await _enqueue(service)
    finally:
        await service.aclose()


async def test_delivery_to_running_thread_keeps_provenance():
    service, agent = _make()
    ready = asyncio.Event()
    release = asyncio.Event()

    async def answer(**kwargs):
        ready.set()
        await release.wait()
        return _response("done")

    agent.generator.aforward = AsyncMock(side_effect=answer)
    await service.open_thread("main", thread_id="t")
    try:
        await service.prompt("t", "start", request_id="first")
        await asyncio.wait_for(ready.wait(), 3)
        item = await _enqueue(service)
        async with asyncio.timeout(3):
            while (await _enqueue(service)).status != "delivered":
                await asyncio.sleep(0.01)
        assert service.store.get("t", item.delivery_id) is None
        release.set()
        assert (await service.wait("t", "first")).status == "completed"
    finally:
        release.set()
        await service.aclose()
