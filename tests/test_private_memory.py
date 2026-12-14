import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from msgflux._private import memory
from tests.test_agent_service import _agent


@pytest.fixture
def fake_trim(monkeypatch):
    calls = []
    monkeypatch.setattr(memory, "_resolved", True)
    monkeypatch.setattr(memory, "_malloc_trim", calls.append)
    monkeypatch.setattr(memory, "_scheduler", memory._TrimScheduler())
    return calls


def test_release_is_throttled_process_wide(fake_trim, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(memory, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    assert memory.release_freed_memory(background=False) is True
    assert memory.release_freed_memory(background=False) is False
    clock[0] += memory.TRIM_INTERVAL_SECONDS
    assert memory.release_freed_memory(background=False) is True
    assert fake_trim == [0, 0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc only")
def test_env_switch_disables_trim(monkeypatch):
    monkeypatch.setenv("MSGFLUX_MALLOC_TRIM", "0")
    monkeypatch.setattr(memory, "_resolved", False)
    monkeypatch.setattr(memory, "_malloc_trim", None)
    monkeypatch.setattr(memory, "_scheduler", memory._TrimScheduler())

    assert memory.release_freed_memory(background=False) is False


@pytest.fixture
def worker(monkeypatch, fake_trim):
    clock = SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now

    def advance(seconds):
        clock.now += seconds

    clock.sleep = advance
    thread = Mock()
    monkeypatch.setattr(memory, "Thread", thread)
    monkeypatch.setattr(memory, "time", clock)

    def run():
        kwargs = thread.call_args.kwargs
        kwargs["target"](*kwargs["args"])

    return clock, thread, run


def test_completions_share_one_worker_and_extend_wait(worker, fake_trim):
    clock, thread, run = worker
    with ThreadPoolExecutor(max_workers=8) as pool:
        starts = list(pool.map(lambda _: memory.release_freed_memory(), range(64)))
    assert sum(starts) == 1
    assert not fake_trim
    clock.now += 0.75
    assert not memory.release_freed_memory()
    assert not memory.release_freed_memory(background=False)
    thread.return_value.start.assert_called_once()
    run()
    assert clock.now == 101.75
    assert fake_trim == [0]
    assert not memory.release_freed_memory(background=False)
    assert memory.release_freed_memory()


def test_overlapping_runs_wait_for_last_exit(worker, fake_trim):
    clock, thread, run = worker
    assert memory.release_freed_memory()
    with memory.agent_activity():
        clock.now += 1
        run()
        assert not fake_trim
        with memory.agent_activity():
            assert not memory.release_freed_memory()
            assert not memory.release_freed_memory(background=False)
        clock.now += 30
        thread.return_value.start.assert_called_once()
    assert thread.return_value.start.call_count == 2
    run()
    assert clock.now == 132
    assert fake_trim == [0]


def test_new_run_between_wakes_resets_delay(worker, fake_trim):
    clock, thread, run = worker
    assert memory.release_freed_memory()
    with pytest.raises(ValueError, match="failed"), memory.agent_activity():
        clock.now += 0.5
        raise ValueError("failed")
    thread.return_value.start.assert_called_once()
    run()
    assert clock.now == 101.5
    assert fake_trim == [0]


def test_request_during_trim_schedules_one_followup(worker, monkeypatch):
    clock, thread, run = worker
    calls = []

    def trim(pad):
        calls.append(clock.now)
        if len(calls) == 1:
            assert not memory.release_freed_memory()
            assert not memory.release_freed_memory()

    monkeypatch.setattr(memory, "_malloc_trim", trim)
    assert memory.release_freed_memory()
    run()
    assert thread.return_value.start.call_count == 2
    run()
    assert calls == [101.0, 102.0]


def test_failed_start_allows_retry(worker, fake_trim):
    _, thread, run = worker
    thread.return_value.start.side_effect = [RuntimeError("shutdown"), None]
    assert not memory.release_freed_memory()
    assert memory.release_freed_memory()
    run()
    assert fake_trim == [0]


def test_fork_reset_discards_pending_worker(worker, fake_trim):
    assert memory.release_freed_memory()
    memory._reset_scheduler()
    assert memory.release_freed_memory(background=False)
    assert fake_trim == [0]


def test_worker_does_not_inherit_run_context(monkeypatch, fake_trim):
    finished = Event()
    run = ContextVar("run", default=None)
    observed = []

    def trim(pad):
        observed.append(run.get())
        finished.set()

    monkeypatch.setattr(memory, "_malloc_trim", trim)
    monkeypatch.setattr(memory, "TRIM_INTERVAL_SECONDS", 0.01)
    token = run.set("active")
    try:
        assert memory.release_freed_memory()
        assert finished.wait(3)
    finally:
        run.reset(token)
    assert observed == [None]


def test_missing_trim_does_not_create_a_worker(monkeypatch):
    thread = Mock()
    monkeypatch.setattr(memory, "Thread", thread)
    monkeypatch.setattr(memory, "_resolved", True)
    monkeypatch.setattr(memory, "_malloc_trim", None)
    assert not memory.release_freed_memory()
    thread.assert_not_called()


@pytest.mark.asyncio
async def test_cancelled_agent_releases_deferred_trim(worker, fake_trim):
    _, thread, run = worker
    entered = asyncio.Event()
    agent = _agent()

    async def blocked(*args, **kwargs):
        entered.set()
        await asyncio.Future()

    agent.generator.aforward = blocked
    task = asyncio.create_task(agent.acall("wait"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        await _agent().acall("short")
        thread.assert_not_called()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    thread.return_value.start.assert_called_once()
    run()
    assert fake_trim == [0]
