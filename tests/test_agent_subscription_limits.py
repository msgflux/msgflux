"""Manifest reconciliation, bounded agent intake and conversation concurrency."""

import asyncio
from time import time

import pytest

from msgflux.runtime.service import (
    EventPage,
    SQLiteServiceStore,
    ServiceBusyError,
    ServiceThread,
    ThreadDelivery,
)
from msgflux.runtime.service.local import build_manifest_service
from tests.test_agent_subscriptions import _page, _service
from tests.test_thread_subscriptions import _wait

pytestmark = pytest.mark.asyncio


async def test_manifest_preserves_cursor_and_dynamic_rows(tmp_path):
    path = tmp_path / "config.toml"
    base = """[defaults]
agent="alice"
[agents.alice]
factory="tests.test_service_extension_composition:create_session"
"""
    sub = """[[agents.alice.subscriptions]]
source="test"
server="board"
event="messages"
arguments={agent="alice"}
routing="conversation"
conversation_key="data.thread"
"""
    seen = []

    async def source(rule, cursor):
        if rule.event == "messages":
            seen.append(cursor)
        yield EventPage((), "last")
        await asyncio.Event().wait()

    for index in range(3):
        path.write_text(base + (sub if index < 2 else ""))
        service = build_manifest_service(path, tmp_path / "runtime", tmp_path)
        try:
            service.register_event_source("test", source)
            await service.start()
            if not index:
                await service.subscribe_agent(
                    "alice", source="test", server="board", event="other"
                )
            await _wait(
                lambda service=service, index=index: (
                    len(service._subscriptions.ready) == (2 if index < 2 else 1)
                )
            )
            listeners = await service.list_agent_subscriptions("alice")
            assert len(listeners) == (2 if index < 2 else 1)
            assert not service.store.threads()
        finally:
            await service.aclose()
            service.store.close()
    assert seen == [None, "last"]


async def test_ignore_echo_and_bound_routes_and_workers():
    async def source(rule, cursor):
        yield _page(
            "next",
            {"thread": "echo", "from": "alice"},
            {"thread": "nested", "payload": {"from": "alice"}},
            *({"thread": str(i)} for i in range(257)),
        )
        await asyncio.Event().wait()

    store = SQLiteServiceStore()
    service = _service(store, source)
    try:
        await service.subscribe_agent(
            "alice",
            source="test",
            server="board",
            event="messages",
            routing="conversation",
        )
        await _wait(lambda: service.enqueue_delivery.await_count == 256)
        routes = store._agent_route_threads("alice")
        assert len(routes) == 256
        assert (
            service.enqueue_delivery.await_args_list[0].kwargs["payload"]["event_id"]
            == "2"
        )
        service._workers.update(
            {(tid, "request"): object() for tid in sorted(routes)[:4]}
        )
        delivery = ThreadDelivery(
            "d",
            "thread",
            "test_event",
            "content",
            time(),
            "pending",
            payload={"subscription_id": "test", "agent_id": "alice"},
        )
        with pytest.raises(ServiceBusyError):
            service._check_agent_capacity(delivery)
        service._workers.popitem()
        service._check_agent_capacity(delivery)
    finally:
        service._workers.clear()
        await service.aclose()
        store.close()


async def test_persisted_intake_bounds_are_per_agent():
    store = SQLiteServiceStore()
    try:
        now = time()
        store._route_agent("inbox", ServiceThread("t", "alice"))
        for i in range(60):
            assert store._agent_busy("alice", now) == (i >= 32)
            store.enqueue_delivery(
                ThreadDelivery(str(i), "t", "test_event", "x", now, "pending"), str(i)
            )
        for _ in range(60):
            item, _ = store.claim_delivery(now)
            store.finish_delivery(item, "delivered", now)
        assert store._agent_busy("alice", now)
        assert not store._agent_busy("bob", now)
        assert not store._agent_busy("alice", now + 61)
    finally:
        store.close()


async def test_nested_board_filters_and_conversation_key():
    async def source(rule, cursor):
        yield _page(
            "next",
            {"payload": {"thread": "wrong", "from": "other"}},
            {"data.payload.from": "sender", "payload": {"thread": "shadow"}},
            {"payload": {"thread": "correct", "from": "sender"}},
        )
        await asyncio.Event().wait()

    store = SQLiteServiceStore()
    service = _service(store, source)
    try:
        await service.subscribe_agent(
            "alice",
            source="test",
            server="board",
            event="messages",
            filters={"data.payload.from": "sender"},
            routing="conversation",
            conversation_key="data.payload.thread",
        )
        await _wait(lambda: service.enqueue_delivery.await_count == 1)
        assert len(store.threads()) == 1
        assert service.enqueue_delivery.await_args.kwargs["payload"]["event_id"] == "2"
    finally:
        await service.aclose()
        store.close()
