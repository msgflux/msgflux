"""Agent event routing with lazy thread creation and durable identity."""

import asyncio
from time import time
from unittest.mock import AsyncMock, Mock

import pytest

from msgflux.runtime.service import (
    AgentService,
    EventPage,
    SourceEvent,
    SQLiteServiceStore,
)
from tests.test_thread_subscriptions import _wait

pytestmark = pytest.mark.asyncio


def _service(store, source):
    service = AgentService(store=store)
    service.register("alice", Mock())
    service.register("bob", Mock())
    service.register_event_source("test", source)
    service.enqueue_delivery = AsyncMock()
    return service


def _page(cursor, *items):
    return EventPage(
        tuple(SourceEvent(str(i), time(), item) for i, item in enumerate(items)),
        cursor,
    )


@pytest.mark.parametrize("routing", ["inbox", "conversation"])
async def test_agent_route_restart_and_scope(tmp_path, routing):
    path = tmp_path / "service.db"
    cursors = []
    trigger = asyncio.Event()

    async def source(sub, cursor):
        cursors.append(cursor)
        yield _page(cursor)
        await trigger.wait()
        yield _page("next", {"thread": "a"}, {"thread": "b"}, {"thread": "a"})
        await asyncio.Event().wait()

    store = SQLiteServiceStore(path)
    service = _service(store, source)
    try:
        sub = await service.subscribe_agent(
            "alice", server="board", event="posts", source="test", routing=routing
        )
        assert sub.status == "starting"
        await _wait(lambda: sub.subscription_id in service._subscriptions.ready)
        assert (await service.list_agent_subscriptions("alice"))[0].status == "active"
        assert not store.threads()
        trigger.set()
        await _wait(lambda: service.enqueue_delivery.await_count == 3)
        a, b, c = [call.args[0] for call in service.enqueue_delivery.await_args_list]
        assert a == c
        assert (a == b) == (routing == "inbox")
        assert a != "a" and store.thread(a).agent_id == "alice"
        assert not store.thread(a).interactive
        assert not await service.list_thread_subscriptions(a)
        assert not await service.list_agent_subscriptions("bob")
        with pytest.raises(KeyError):
            await service.unsubscribe_agent("bob", sub.subscription_id)
    finally:
        await service.aclose()
        store.close()

    store = SQLiteServiceStore(path)
    service = _service(store, source)
    try:
        service.start_subscriptions()
        await _wait(lambda: service.enqueue_delivery.await_count == 3)
        assert service.enqueue_delivery.await_args.args[0] == a
        assert cursors == [None, "next"]
        await service.unsubscribe_agent("alice", sub.subscription_id)
        assert not await service.list_agent_subscriptions("alice")
        await service.subscribe_agent(
            "bob", server="board", event="posts", source="test", routing=routing
        )
        await _wait(lambda: service.enqueue_delivery.await_count == 6)
        assert (
            store.thread(service.enqueue_delivery.await_args.args[0]).agent_id == "bob"
        )
    finally:
        await service.aclose()
        store.close()


async def test_bad_route_cannot_fall_back_or_select_host_thread():
    async def source(sub, cursor):
        yield _page(
            "next",
            {},
            {"thread": True},
            {"thread": " "},
            {"thread": {}},
            {"thread": "private"},
        )
        await asyncio.Event().wait()

    store = SQLiteServiceStore()
    service = _service(store, source)
    try:
        await service.open_thread("alice", thread_id="private")
        kwargs = {
            "server": "board",
            "event": "posts",
            "source": "test",
            "routing": "conversation",
        }
        with pytest.raises(KeyError):
            await service.subscribe_agent("missing", **kwargs)
        with pytest.raises(ValueError):
            await service.subscribe_agent("alice", conversation_key="address", **kwargs)
        await service.subscribe_agent("alice", once=True, **kwargs)
        await _wait(lambda: not service._subscriptions.tasks)
        service.enqueue_delivery.assert_awaited_once()
        assert service.enqueue_delivery.await_args.args[0] != "private"
        assert not await service.list_agent_subscriptions("alice")
    finally:
        await service.aclose()
        store.close()
