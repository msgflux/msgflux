"""Thread deliveries survive process restarts and respect existing admission gates."""

import asyncio
from time import time
from unittest.mock import AsyncMock, Mock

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


async def test_capacity_preserves_budget_expiry_and_live_steering():
    from msgflux.runtime.service import DeliveryPolicy

    agent = _agent()
    service = _service(
        lambda thread: AgentSession(agent if thread.thread_id == "t" else _agent())
    )
    service.delivery_policy = DeliveryPolicy(
        max_active_runs=1, max_attempts=1, initial_delay=30
    )
    ready, release = asyncio.Event(), asyncio.Event()

    async def answer(**kwargs):
        ready.set()
        await release.wait()
        return _response("done")

    agent.generator.aforward = AsyncMock(side_effect=answer)
    try:
        for name in ("t", "other"):
            await service.open_thread("main", thread_id=name)
        await service.prompt("t", "start", request_id="first")
        await asyncio.wait_for(ready.wait(), 3)

        async def send(key, **kwargs):
            return await service.enqueue_delivery(
                "other", "wake", source="schedule", deduplication_key=key, **kwargs
            )

        queued = await send("queued")
        expired = await send("expiry", expires_at=time() + 0.1)
        steer = await _enqueue(service)

        def status(item):
            return service.store.list_deliveries(delivery_id=item.delivery_id)[0]

        await _until(lambda: status(expired).status == "expired")
        assert status(steer).status == "delivered"
        assert status(queued).attempts == 0
        assert status(queued).status == "pending"
        assert "other" not in service._sessions
        release.set()
        await service.wait("t", "first")
        await _until(lambda: status(queued).status == "delivered")
        assert status(queued).attempts == 1
        assert (await service.wait("other", queued.delivery_id)).status == "completed"
    finally:
        release.set()
        await service.aclose()
        service.store.close()


async def test_delivery_during_end_turn_and_human_wake_after_completion():
    from msgflux.nn import Agent
    from msgflux.tools.config import tool_config
    from tests.test_agent_steering_completion import _tool_response

    entered, release = asyncio.Event(), asyncio.Event()
    requests = []

    @tool_config(tool_kind="end_turn")
    async def end_turn() -> str:
        """Finish silently after the test releases the tool."""
        entered.set()
        await release.wait()
        return "Done"

    async def generate(**kwargs):
        requests.append(kwargs["messages"].to_chatml())
        return _tool_response("end_turn", f"finish-{len(requests)}")

    agent = Agent(
        name="waiting",
        model=Mock(model_type="chat_completion"),
        tools=[end_turn],
        checkpoint_store=InMemoryCheckpointStore(),
    )
    agent.generator.aforward = AsyncMock(side_effect=generate)
    service = _service(lambda _: AgentSession(agent))
    try:
        await service.open_thread("main", thread_id="t")
        await service.prompt("t", "start", request_id="first")
        await asyncio.wait_for(entered.wait(), 3)
        item = await _enqueue(service)
        await _until(
            lambda: (
                service.store.list_deliveries(delivery_id=item.delivery_id)[0].status
                == "delivered"
            )
        )
        release.set()
        assert (await service.wait("t", "first")).status == "completed"
        assert len(requests) == 2
        assert "process" in str(requests[1])
        human = await service.steer_thread("t", "wake from human")
        assert human.status == "started"
        assert (await service.wait("t", human.request_id)).status == "completed"
        assert len(requests) == 3
        assert "wake from human" in str(requests[2])
    finally:
        release.set()
        await service.aclose()
        service.store.close()
