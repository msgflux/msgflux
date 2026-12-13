"""Offline event loop probe with one long history and concurrent short turns."""

import argparse
import asyncio
import gc
import json
import sys
import tempfile
from math import ceil
from pathlib import Path
from statistics import median
from unittest.mock import Mock

from benchmark_checkpoint_poll import _ITEMS_PER_TURN, _turn_items
from benchmark_event_memory import _rss_bytes, positive
from benchmark_service_prompt import _reply

from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore

_TICK_SECONDS = 0.001


async def _sample(service, ids, request_id):
    loop = asyncio.get_running_loop()
    started = loop.time()
    delays = []

    def tick(due):
        nonlocal timer
        current = loop.time()
        delays.append(max(0, current - due) * 1000)
        timer = loop.call_at(current + _TICK_SECONDS, tick, current + _TICK_SECONDS)

    async def turn(thread_id):
        await service.prompt(thread_id, "continue", request_id=request_id)
        result = await service.wait(thread_id, request_id)
        if result.status != "completed":
            raise RuntimeError(f"Unexpected worker status {result.status}")

    timer = loop.call_at(started + _TICK_SECONDS, tick, started + _TICK_SECONDS)
    try:
        await asyncio.gather(*(turn(key) for key in ids))
        elapsed = (loop.time() - started) * 1000
        await asyncio.sleep(_TICK_SECONDS)
    finally:
        timer.cancel()
    return elapsed, max(delays, default=0)


async def measure(root, args):
    journal = SQLiteServiceStore(root / "journal.db")
    service = AgentService(store=journal, cache_policy=None)
    stores = {}

    def factory(thread):
        agent = Agent(
            name="bench",
            model=Mock(model_type="chat_completion"),
            checkpoint_store=stores[thread.thread_id],
        )
        agent.generator.aforward = _reply
        return AgentSession(agent)

    ids = [str(i) for i in range(args.sessions)]
    try:
        service.register("main", factory)
        for key in ids:
            stores[key] = SQLiteCheckpointStore(root / f"history-{key}.db")
            await service.open_thread("main", thread_id=key)
        items = _turn_items(
            args.turns * _ITEMS_PER_TURN, args.payload_bytes, paused=False
        )
        stores["0"].commit_state(
            "bench",
            "0",
            "seed",
            {"status": "completed", "messages": {"items": list(items)}},
        )
        await _sample(service, ids, "warmup")
        gc.collect()
        samples = [await _sample(service, ids, str(i)) for i in range(args.rounds)]
        times, peaks = zip(*samples)
        rss = _rss_bytes()
        gc.collect()
        return {
            "args": vars(args),
            "batch_p50_ms": median(times),
            "max_delay_p50_ms": median(peaks),
            "max_delay_p95_ms": sorted(peaks)[ceil(len(peaks) * 0.95) - 1],
            "max_delay_p99_ms": sorted(peaks)[ceil(len(peaks) * 0.99) - 1],
            "rss_bytes": rss,
            "rss_after_gc_bytes": _rss_bytes(),
        }
    finally:
        await service.aclose()
        for store in stores.values():
            store.close()
        journal.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=positive, default=1)
    parser.add_argument("--turns", type=positive, default=1000)
    parser.add_argument("--payload-bytes", type=positive, default=2700)
    parser.add_argument("--rounds", type=positive, default=7)
    with tempfile.TemporaryDirectory() as folder:
        json.dump(asyncio.run(measure(Path(folder), parser.parse_args())), sys.stdout)
        sys.stdout.write("\n")
