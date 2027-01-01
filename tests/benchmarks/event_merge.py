"""Benchmark merging external events through real thread subscription delivery."""

import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, time

from msgflux.runtime.service import (
    AgentService,
    CoalescePolicy,
    ServiceThread,
    SourceEvent,
    SQLiteServiceStore,
    ThreadSubscription,
)


async def _measure(service, max_events, events, payload_bytes):
    store = service.store
    store.bind_thread(ServiceThread("t", "main"))
    subscription = ThreadSubscription(
        thread_id="t",
        subscription_id="bench",
        server="host",
        event="notice",
        source="bench",
        coalesce=CoalescePolicy("merge", 60, max_events=max_events),
    )
    expected_ids = [str(index) for index in range(events)]
    sources = [
        SourceEvent(
            event_id,
            100 + index * 0.001,
            {"body": "x" * payload_bytes},
        )
        for index, event_id in enumerate(expected_ids)
    ]

    started = perf_counter()
    for event in sources:
        delivered = await service._subscriptions._deliver(
            subscription, event, last_sent=None
        )
        assert delivered is not None
    elapsed = perf_counter() - started

    # Cancel the dispatcher before yielding so no due batch is ever claimed by it.
    await service._deliveries.close()

    claim_time = time() + 61
    claim_start = perf_counter()
    batches = []
    while True:
        item, _ = store.claim_delivery(claim_time)
        if item is None:
            break
        batches.append(item)
    claim_duration = perf_counter() - claim_start
    claimed_ids = []
    for item in batches:
        payload = item.payload
        assert payload is not None
        members = payload["events"]
        assert payload["event_count"] == len(members)
        assert payload["subscription_id"] == subscription.subscription_id
        assert 0 < len(members) <= max_events
        claimed_ids.extend(member["event_id"] for member in members)
    assert claimed_ids == expected_ids
    assert sum(item.payload["event_count"] for item in batches) == events

    return elapsed, claim_duration, len(batches)


async def _run_once(mode, max_events, events, payload_bytes):
    with TemporaryDirectory() as directory:
        if mode == "memory":
            store = SQLiteServiceStore()
        else:
            store = SQLiteServiceStore(Path(directory) / "journal.db")
            journal_mode = store._connection.execute("PRAGMA journal_mode").fetchone()[
                0
            ]
            assert journal_mode.lower() == "wal", journal_mode
        service = AgentService(store=store)
        try:
            return await _measure(service, max_events, events, payload_bytes)
        finally:
            await service.aclose()
            store.close()


async def benchmark(events, payload_bytes, runs):
    results = []
    for mode in ("memory", "wal"):
        for max_events in (16, 64, 256):
            timings, claims = [], []
            batch_count = None
            for _ in range(runs):
                elapsed, claim, batches = await _run_once(
                    mode, max_events, events, payload_bytes
                )
                timings.append(elapsed)
                claims.append(claim)
                batch_count = batches
            results.append(
                {
                    "store": mode,
                    "max_events": max_events,
                    "events": events,
                    "payload_bytes": payload_bytes,
                    "batches": batch_count,
                    "runs_ms": [round(value * 1000, 3) for value in timings],
                    "claim_ms": round(median(claims) * 1000, 3),
                    "median_ms": round(median(timings) * 1000, 3),
                }
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=256)
    parser.add_argument("--payload-bytes", type=int, default=2048)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if min(args.events, args.payload_bytes, args.runs) <= 0:
        parser.error("All workload parameters must be positive")
    results = asyncio.run(benchmark(args.events, args.payload_bytes, args.runs))
    print(
        json.dumps(
            {
                "events": args.events,
                "payload_bytes": args.payload_bytes,
                "runs": args.runs,
                "results": results,
            }
        )
    )


if __name__ == "__main__":
    main()
