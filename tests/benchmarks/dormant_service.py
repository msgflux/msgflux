"""Measure incremental RSS, tasks and journal size without invoking a model."""

import asyncio
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, time

import psutil

from msgflux.runtime.service import AgentService, SQLiteServiceStore


def dormant(_thread):
    raise AssertionError("A future delivery must not instantiate the agent")


async def benchmark(directory: Path):
    process = psutil.Process()
    store = SQLiteServiceStore(directory / "journal.db")
    service = AgentService(store=store)
    started = perf_counter()

    async def sample(stage):
        await asyncio.sleep(0)
        gc.collect()
        print(
            json.dumps(
                {
                    "stage": stage,
                    "seconds": round(perf_counter() - started, 3),
                    "rss_bytes": process.memory_info().rss,
                    "tasks": len(asyncio.all_tasks()),
                    "loaded_sessions": len(service._sessions),
                    "journal_bytes": sum(p.stat().st_size for p in directory.iterdir()),
                }
            ),
            flush=True,
        )

    try:
        await service.start()
        await sample("baseline")
        for i in range(1000):
            service.register(f"bot_{i}", dormant)
        await sample("1000 registrations")
        for i in range(10000):
            await service.open_thread(f"bot_{i % 1000}", thread_id=f"t_{i}")
        await sample("10000 idle threads")
        due = time() + 86400
        for i in range(5000):
            await service.enqueue_delivery(
                f"t_{i}",
                "wake",
                source="schedule",
                deduplication_key=f"schedule_{i}",
                available_at=due,
            )
        await sample("5000 future deliveries")
    finally:
        await service.aclose()
        store.close()
    await sample("closed")


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        asyncio.run(benchmark(Path(directory)))
