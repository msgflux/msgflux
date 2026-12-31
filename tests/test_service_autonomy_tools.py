"""Optional host-opted-in autonomy tools stay bound to one service thread."""

from __future__ import annotations

import asyncio
import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from msgflux.runtime.service.autonomy import autonomy_tools

pytestmark = pytest.mark.asyncio


class _FakeService:
    def __init__(self):
        self.calls = []
        self.subscriptions = []
        self.schedules = []

    async def subscribe_thread(self, thread_id, **options):
        self.calls.append(("subscribe", thread_id, options))
        item = SimpleNamespace(
            thread_id=thread_id,
            subscription_id="sub-1",
            status="active",
            **options,
        )
        self.subscriptions.append(item)
        return item

    async def list_thread_subscriptions(self, thread_id):
        self.calls.append(("list_subscriptions", thread_id))
        return tuple(self.subscriptions)

    async def unsubscribe_thread(self, thread_id, subscription_id):
        self.calls.append(("unsubscribe", thread_id, subscription_id))
        self.subscriptions.clear()

    async def schedule_thread(self, thread_id, content, schedule):
        self.calls.append(("schedule", thread_id, content, schedule))
        item = SimpleNamespace(
            delivery_id="delivery-1",
            thread_id=thread_id,
            source="schedule",
            content=content,
            available_at=1000.0,
            status="pending",
            expires_at=None,
        )
        self.schedules.append(item)
        return item

    async def list_schedules(self, thread_id):
        self.calls.append(("list_schedules", thread_id))
        return tuple(self.schedules)

    async def cancel_schedule(self, thread_id, delivery_id):
        self.calls.append(("cancel", thread_id, delivery_id))
        return SimpleNamespace(
            delivery_id=delivery_id,
            thread_id=thread_id,
            source="schedule",
            content="",
            available_at=0.0,
            status="cancelled",
            expires_at=None,
        )


def _tools(service, **kwargs):
    return {
        tool.__name__: tool
        for tool in autonomy_tools(
            service,
            "thread-1",
            servers={"host": ["build"]},
            **kwargs,
        )
    }


async def test_opt_in_allowlist_and_fixed_thread_binding():
    service = _FakeService()
    tools = _tools(service)
    assert set(tools) == {
        "subscribe_thread",
        "schedule_thread",
        "list_subscriptions",
        "unsubscribe_thread",
        "list_schedules",
        "cancel_schedule",
    }

    with pytest.raises(ValueError, match="not allowlisted"):
        await tools["subscribe_thread"]("other", "build")
    with pytest.raises(ValueError, match="not allowlisted"):
        await tools["subscribe_thread"]("host", "other")

    arguments = {"scope": ["a"]}
    sub = await tools["subscribe_thread"](
        "host",
        "build",
        arguments=arguments,
        filters={"ok": True},
        once=True,
        expires_in=60,
        event_ttl=30,
        min_interval=5,
    )
    arguments["scope"].append("mutated")
    assert sub["thread_id"] == "thread-1"
    assert sub["subscription_id"] == "sub-1"
    call = service.calls[-1]
    assert call[0] == "subscribe"
    assert call[1] == "thread-1"
    assert call[2]["source"] == "mcp"
    assert call[2]["arguments"] == {"scope": ["a"]}
    assert call[2]["filters"] == {"ok": True}
    assert call[2]["once"] is True
    assert call[2]["expires_at"] is not None
    assert call[2]["event_ttl"] == 30.0
    assert call[2]["min_interval"] == 5.0

    listed = await tools["list_subscriptions"]()
    assert listed["thread_id"] == "thread-1"
    assert listed["subscriptions"][0]["subscription_id"] == "sub-1"
    assert "arguments" not in listed["subscriptions"][0]
    assert "filters" not in listed["subscriptions"][0]

    await tools["unsubscribe_thread"]("sub-1")
    assert service.calls[-1] == ("unsubscribe", "thread-1", "sub-1")


async def test_schedule_bounds_and_controls():
    service = _FakeService()
    tools = _tools(service, max_content_chars=20, max_schedule_delay=3600)

    scheduled = await tools["schedule_thread"]("follow up", "10m")
    assert scheduled["delivery_id"] == "delivery-1"
    assert scheduled["thread_id"] == "thread-1"
    assert service.calls[-1] == ("schedule", "thread-1", "follow up", "10m")

    for content, schedule, error in [
        ("", "10m", ValueError),
        ("x" * 21, "10m", ValueError),
        ("\x00bad", "10m", ValueError),
        ("ok", "2h", ValueError),
        ("ok", "", ValueError),
        ("ok", "not-a-time", ValueError),
        ("ok", (datetime.now(UTC) + timedelta(hours=2)).isoformat(), ValueError),
    ]:
        with pytest.raises(error):
            await tools["schedule_thread"](content, schedule)

    listed = await tools["list_schedules"]()
    assert listed["schedules"][0]["delivery_id"] == "delivery-1"
    assert "content" not in listed["schedules"][0]
    assert listed["schedules"][0]["content_preview"] == "follow up"

    cancelled = await tools["cancel_schedule"]("delivery-1")
    assert cancelled["status"] == "cancelled"
    assert service.calls[-1] == ("cancel", "thread-1", "delivery-1")


async def test_caps_payloads_and_list_truncation():
    service = _FakeService()
    tools = _tools(
        service,
        max_arguments_chars=16,
        max_subscriptions=1,
        max_schedules=1,
        max_list_items=1,
    )
    with pytest.raises(ValueError, match="at most 16"):
        await tools["subscribe_thread"]("host", "build", arguments={"x": "y" * 20})
    with pytest.raises(TypeError, match="dictionary"):
        await tools["subscribe_thread"]("host", "build", filters=["bad"])
    with pytest.raises(TypeError, match="boolean"):
        await tools["subscribe_thread"]("host", "build", once="yes")
    with pytest.raises(ValueError, match="must be <="):
        await tools["subscribe_thread"]("host", "build", expires_in=10**9)

    await tools["subscribe_thread"]("host", "build")
    with pytest.raises(ValueError, match="subscription limit"):
        await tools["subscribe_thread"]("host", "build")
    service.subscriptions.extend(
        [SimpleNamespace(**vars(service.subscriptions[0])) for _ in range(2)]
    )
    listed = await tools["list_subscriptions"]()
    assert len(listed["subscriptions"]) == 1 and listed["truncated"] is True
    service.subscriptions.clear()

    await tools["schedule_thread"]("hello", "1m")
    with pytest.raises(ValueError, match="schedule limit"):
        await tools["schedule_thread"]("again", "1m")
    service.schedules.extend([service.schedules[0], service.schedules[0]])
    listed_schedules = await tools["list_schedules"]()
    assert len(listed_schedules["schedules"]) == 1
    assert listed_schedules["truncated"] is True


async def test_rejects_bad_construction_allowlists_and_loop():
    service = _FakeService()
    with pytest.raises(ValueError, match="events"):
        autonomy_tools(service, "t", servers=["host"])
    with pytest.raises(ValueError, match="omitted"):
        autonomy_tools(service, "t", servers={"host": ["build"]}, events=["build"])
    with pytest.raises(ValueError, match="thread_id"):
        autonomy_tools(service, "", servers={"host": ["build"]})
    with pytest.raises(TypeError, match="subscribe_thread"):
        autonomy_tools(SimpleNamespace(), "t", servers={"host": ["build"]})
    with pytest.raises(ValueError, match="max_list_items"):
        autonomy_tools(
            service,
            "t",
            servers={"host": ["build"]},
            max_list_items=0,
        )
    list_tools = autonomy_tools(service, "t", servers=["host"], events=["build"])
    assert len(list_tools) == 6


async def test_cross_loop_call_is_event_loop_safe_and_cancellable():
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    class SlowService(_FakeService):
        async def schedule_thread(self, thread_id, content, schedule):
            calls.append(("schedule", thread_id, content, schedule))
            started.set()
            await release.wait()

    service = SlowService()
    tools = {
        tool.__name__: tool
        for tool in autonomy_tools(service, "thread-1", servers={"host": ["build"]})
    }

    def run_in_other_loop():
        async def invoke():
            return await tools["schedule_thread"]("later", "1m")

        return asyncio.run(invoke())

    task = asyncio.create_task(asyncio.to_thread(run_in_other_loop))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert calls == [("schedule", "thread-1", "later", "1m")]

    closed = asyncio.new_event_loop()
    closed.close()
    with pytest.raises(RuntimeError, match="closed"):
        autonomy_tools(
            service,
            "thread-1",
            servers={"host": ["build"]},
            loop=closed,
        )


async def test_rejects_call_after_loop_stops():
    holder = {}
    ready = threading.Event()
    stop = threading.Event()

    def other_thread():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        holder["loop"] = loop
        ready.set()
        stop.wait()
        loop.close()

    thread = threading.Thread(target=other_thread)
    thread.start()
    ready.wait()
    tools = {
        tool.__name__: tool
        for tool in autonomy_tools(
            _FakeService(),
            "thread-1",
            servers={"host": ["build"]},
            loop=holder["loop"],
        )
    }
    stop.set()
    thread.join()
    with pytest.raises(RuntimeError, match="not running"):
        await tools["schedule_thread"]("later", "1m")
    with pytest.raises(RuntimeError, match="closed"):
        autonomy_tools(
            _FakeService(),
            "thread-1",
            servers={"host": ["build"]},
            loop=holder["loop"],
        )


async def test_concurrent_worker_schedules_share_one_cap():
    service = _FakeService()
    schedule = _tools(service, max_schedules=1)["schedule_thread"]

    def invoke():
        return asyncio.run(schedule("later", "1m"))

    results = await asyncio.gather(
        asyncio.to_thread(invoke), asyncio.to_thread(invoke), return_exceptions=True
    )
    assert len(service.schedules) == 1
    assert sum(isinstance(result, ValueError) for result in results) == 1
