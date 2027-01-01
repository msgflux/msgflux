"""Manifest reconciliation, bounded agent intake and conversation concurrency."""

import asyncio
from time import time

import pytest

from msgflux.runtime.service import (
    AgentService,
    CoalescePolicy,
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


async def test_concurrent_subscriptions_respect_each_agents_pending_limit(tmp_path):
    store = SQLiteServiceStore(tmp_path / "agents.db")
    service = AgentService(store=store)
    gate = asyncio.Event()
    finished = set()

    def dormant(_):
        pytest.fail("Coalescing windows should still be pending")

    async def source(sub, cursor):
        await gate.wait()
        yield _page("done", {"value": sub.subscription_id})
        finished.add(sub.subscription_id)
        await asyncio.Event().wait()

    service.register_event_source("test", source)
    try:
        for agent, count in (("alice", 33), ("bob", 2)):
            service.register(agent, dormant)
            for _ in range(count):
                await service.subscribe_agent(
                    agent,
                    source="test",
                    server="s",
                    event="post",
                    coalesce=CoalescePolicy("merge", 60),
                )
        gate.set()
        await _wait(lambda: len(finished) == 35)
        for agent, expected in (("alice", 32), ("bob", 2)):
            rows = store._subscriptions(agent, agent=True)
            assert all(row["cursor"] == "done" for row in rows)
            assert sum(row["last_sent"] is not None for row in rows) == expected
            assert len(store.list_deliveries(agent_id=agent)) == expected
        assert not service._sessions
    finally:
        await service.aclose()
        store.close()


async def test_queued_once_listener_observes_previous_commit():
    store = SQLiteServiceStore()
    gates = [asyncio.Event(), asyncio.Event()]

    async def source(sub, cursor):
        yield _page(cursor)
        await gates[int(sub.once)].wait()
        yield _page("done", {"value": 1})
        await asyncio.Event().wait()

    service = _service(store, source)
    try:
        store._route_agent(
            "inbox", ServiceThread("t", "alice", account_name=service.default_account)
        )
        for i in range(31):
            store.enqueue_delivery(
                ThreadDelivery(str(i), "t", "test", "x", time() + 600, "pending"),
                str(i),
            )
        await service.subscribe_agent(
            "alice",
            source="test",
            server="s",
            event="post",
            coalesce=CoalescePolicy("merge", 60),
        )
        once = await service.subscribe_agent(
            "alice", source="test", server="s", event="post", once=True
        )
        await _wait(lambda: len(service._subscriptions.ready) == 2)
        for gate in gates:
            gate.set()
        await _wait(
            lambda: all(
                row["cursor"] == "done" for row in store._subscriptions(agent=True)
            )
        )
        rows = {row["subscription_id"]: row for row in store._subscriptions(agent=True)}
        assert rows[once.subscription_id]["last_sent"] is None
        service.enqueue_delivery.assert_not_awaited()
        assert len(store.list_deliveries()) == 32
    finally:
        await service.aclose()
        store.close()


async def test_cancelled_admission_releases_agent_for_next_listener(monkeypatch):
    store = SQLiteServiceStore()
    waiting = asyncio.Event()
    blocked = asyncio.Event()
    finished = asyncio.Event()

    async def source(sub, cursor):
        if sub.event == "second":
            await waiting.wait()
        yield _page("done", {"value": sub.event})
        finished.set()
        await asyncio.Event().wait()

    service = _service(store, source)
    queue = service._subscriptions._events
    submit = queue.submit

    async def hold_first(update):
        if not waiting.is_set():
            waiting.set()
            await blocked.wait()
        return await submit(update)

    monkeypatch.setattr(queue, "submit", hold_first)
    try:
        store._route_agent(
            "inbox", ServiceThread("t", "alice", account_name=service.default_account)
        )
        subs = [
            await service.subscribe_agent(
                "alice",
                source="test",
                server="s",
                event=name,
                coalesce=CoalescePolicy("merge", 60),
            )
            for name in ("first", "second")
        ]
        await asyncio.wait_for(waiting.wait(), 2)
        await service.unsubscribe_agent("alice", subs[0].subscription_id)
        await asyncio.wait_for(finished.wait(), 2)
        (row,) = store._subscriptions(agent=True)
        assert row["subscription_id"] == subs[1].subscription_id
        assert row["cursor"] == "done"
        assert len(store.list_deliveries()) == 1
    finally:
        await service.aclose()
        store.close()


async def test_existing_agent_routes_share_one_event_commit(tmp_path):
    from tests.test_subscription_cursor_batch import _trace_commits

    store = SQLiteServiceStore(tmp_path / "routes.db")
    gate = asyncio.Event()
    finished = set()

    async def source(sub, cursor):
        await gate.wait()
        yield _page("done", {"value": 1})
        finished.add(sub.agent_id)
        await asyncio.Event().wait()

    service = _service(store, source)
    try:
        for agent in ("alice", "bob"):
            store._route_agent(
                "inbox",
                ServiceThread(agent, agent, account_name=service.default_account),
            )
            await service.subscribe_agent(
                agent,
                source="test",
                server="s",
                event="post",
                coalesce=CoalescePolicy("merge", 60),
            )
        commits = _trace_commits(store._connection)
        gate.set()
        await _wait(lambda: len(finished) == 2)
        assert len(commits) == 2  # One event transaction and one cursor transaction.
        assert len(store.list_deliveries()) == 2
        service.enqueue_delivery.assert_not_awaited()
    finally:
        store._connection.set_trace_callback(None)
        await service.aclose()
        store.close()
