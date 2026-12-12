"""Check loop selection without replacing the embedding application's policy."""

import asyncio
import subprocess
import sys

import pytest

from msgflux._private import event_loop
from msgflux._private.executor import AsyncWorker
from msgflux.envs import envs


@pytest.mark.parametrize("name", ["asyncio", "uvloop", "zuvloop"])
def test_owned_loops_support_scheduling_and_shutdown(monkeypatch, name):
    if name != "asyncio":
        pytest.importorskip(name)
    monkeypatch.setattr(envs, "event_loop", name)

    async def identify():
        await asyncio.sleep(0)
        return type(asyncio.get_running_loop()).__module__.split(".")[0]

    with asyncio.Runner(loop_factory=event_loop.new_event_loop) as runner:
        assert runner.run(identify()) == name
    worker = AsyncWorker()
    try:
        assert worker.submit(identify()).result(timeout=5) == name
    finally:
        worker.shutdown()
    assert worker.loop.is_closed()


def test_missing_loop_is_only_optional_in_auto_mode(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(event_loop, "import_module", missing)
    monkeypatch.setattr(envs, "event_loop", "auto")
    event_loop.new_event_loop().close()
    for name in ("uvloop", "zuvloop"):
        monkeypatch.setattr(envs, "event_loop", name)
        with pytest.raises(ImportError, match=f"MSGFLUX_EVENT_LOOP={name}"):
            event_loop.new_event_loop()
    monkeypatch.setattr(envs, "event_loop", "invalid")
    with pytest.raises(ValueError, match="MSGFLUX_EVENT_LOOP"):
        event_loop.new_event_loop()


def test_executor_import_leaves_host_policy_untouched():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import asyncio

def unexpected(*args):
    raise AssertionError("changed global event loop policy")

asyncio.set_event_loop_policy = unexpected
import msgflux._private.executor
""",
        ],
        check=True,
    )
