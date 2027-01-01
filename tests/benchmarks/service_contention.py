"""Run a fixed SQLite workload in a fresh process with optional local OTel."""

import argparse
import asyncio
import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil
from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider

from msgflux.runtime.service import (
    AgentService,
    AgentSession,
    DeliveryPolicy,
    SQLiteServiceStore,
)
from tests.test_agent_service import _agent, _response


async def benchmark(directory, agents, rounds, cap, retry):
    store = SQLiteServiceStore(directory / "journal.db")
    service = AgentService(
        store=store,
        delivery_policy=DeliveryPolicy(
            max_active_runs=cap, initial_delay=retry, max_delay=retry
        ),
    )
    started, latencies, runs = {}, {}, {}
    active = peak = 0
    all_started = asyncio.Event()

    def factory(thread):
        agent = _agent(thread.agent_id)

        async def delayed(**kwargs):
            nonlocal active, peak
            key = thread.thread_id
            assert key not in latencies
            latencies[key] = (perf_counter() - started[key]) * 1000
            active += 1
            peak = max(peak, active)
            if len(latencies) == agents * rounds:
                all_started.set()
            try:
                await asyncio.sleep(0.08)
                return _response()
            finally:
                active -= 1

        agent.generator.aforward = delayed
        return AgentSession(agent)

    try:
        names = [f"agent-{i}" for i in range(agents)]
        for name in names:
            service.register(name, factory)
        threads = [
            await service.open_thread(name, thread_id=f"{name}-{i}")
            for i in range(rounds)
            for name in names
        ]
        start = perf_counter()
        for thread in threads:
            key = thread.thread_id
            started[key] = perf_counter()
            runs[key] = await service.enqueue_delivery(
                key, "wake", source="schedule", deduplication_key=key
            )

        async with asyncio.timeout(60):
            await all_started.wait()
            completed = Counter()
            for thread in threads:
                item = runs[thread.thread_id]
                receipt = await service.wait(item.thread_id, item.delivery_id)
                assert receipt.status == "completed"
                completed[thread.agent_id] += 1
        elapsed = perf_counter() - start
        assert completed == dict.fromkeys(names, rounds)
        assert 0 < peak <= cap
        ordered = sorted(latencies.values())
        attempts = sum(
            store.inspect_delivery(item.delivery_id).attempts for item in runs.values()
        )
        return {
            "cap": cap,
            "peak": peak,
            "completed": completed,
            "attempts": attempts,
            "wall_seconds": round(elapsed, 4),
            "rss_bytes": psutil.Process().memory_info().rss,
            "first_call_ms": {
                f"p{p}": round(ordered[math.ceil(p * len(ordered) / 100) - 1], 2)
                for p in (50, 95, 99)
            },
        }
    finally:
        await service.aclose()
        store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--otel", action="store_true")
    parser.add_argument("--agents", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--cap", type=int, default=4)
    parser.add_argument("--retry", type=float, default=0.05)
    args = parser.parse_args()
    if min(args.agents, args.rounds, args.cap, args.retry) <= 0:
        parser.error("All workload parameters must be positive")
    if args.otel:
        reader = InMemoryMetricReader()
        metrics.set_meter_provider(MeterProvider(metric_readers=[reader]))
        trace.set_tracer_provider(TracerProvider())
    with TemporaryDirectory() as directory:
        result = asyncio.run(
            benchmark(Path(directory), args.agents, args.rounds, args.cap, args.retry)
        )
    if args.otel:
        result["outcomes"] = Counter()
        for resource in reader.get_metrics_data().resource_metrics:
            for scope in resource.scope_metrics:
                for metric in scope.metrics:
                    if metric.name == "msgflux.service.delivery.attempts":
                        for point in metric.data.data_points:
                            result["outcomes"][point.attributes["outcome"]] += (
                                point.value
                            )
        assert result["outcomes"].total() == result["attempts"]
    print(json.dumps(result))


if __name__ == "__main__":
    main()
