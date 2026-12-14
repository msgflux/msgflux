"""Measure history reuse with many loaded Agent sessions and a local reply."""

import argparse
import asyncio
import gc
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import Mock

from benchmark_checkpoint_poll import _ITEMS_PER_TURN, _turn_items
from benchmark_event_memory import _rss_bytes, positive
from benchmark_service_prompt import _reply

from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.records import ServiceThread


def _seed(path, args):
    store = SQLiteCheckpointStore(path)
    try:
        items = list(
            _turn_items(
                args.turns * _ITEMS_PER_TURN,
                args.payload_bytes,
                paused=False,
                nested=True,
            )
        )
        for index in range(args.sessions):
            store.commit_state(
                "bench",
                str(index),
                "seed",
                {"status": "completed", "messages": {"items": items}},
            )
    finally:
        store.close()


def _rss():
    gc.collect()
    return _rss_bytes()


async def _measure(path, args):
    checkpoints = SQLiteCheckpointStore(path)
    fetch = checkpoints._fetch_item_texts
    payload_reads = 0

    def count_reads(*args, **kwargs):
        nonlocal payload_reads
        payload_reads += 1
        return fetch(*args, **kwargs)

    checkpoints._fetch_item_texts = count_reads
    journal = SQLiteServiceStore(path.with_name("journal.db"))
    service = AgentService(store=journal, cache_policy=None)
    if args.baseline:
        service._reserve_history = lambda _session: None

    def factory(_thread):
        agent = Agent(
            name="bench",
            model=Mock(model_type="chat_completion"),
            checkpoint_store=checkpoints,
        )
        agent.generator.aforward = _reply
        return AgentSession(agent)

    service.register("main", factory)
    ids = [str(i) for i in range(args.sessions)]
    stats = {
        "sessions": args.sessions,
        "turns": args.turns,
        "payload_bytes": args.payload_bytes,
        "baseline": args.baseline,
        "batch": args.batch,
    }
    try:
        for thread in ids:
            journal.bind_thread(ServiceThread(thread, "main"))
            lease = await service.acquire_session(thread)
            await lease.aclose()
        stats["loaded_rss_bytes"] = _rss()
        payload_reads = 0
        await _run_batches(service, ids, args, stats)
        stats["payload_reads"] = payload_reads
        if args.idle_ms:
            stats["idle_ms"] = args.idle_ms
            stats["before_idle_rss_bytes"] = _rss_bytes()
            await asyncio.sleep(args.idle_ms / 1000)
            stats["after_idle_rss_bytes"] = _rss_bytes()
        stats["idle_rss_bytes"] = _rss()
        for thread in ids:
            if not await service.release_session(thread):
                raise RuntimeError("Expected a loaded session")
        stats["released_rss_bytes"] = _rss()
    finally:
        await service.aclose()
        del checkpoints._fetch_item_texts
        checkpoints.close()
        journal.close()
    stats["closed_rss_bytes"] = _rss()
    return stats


async def _run_batches(service, ids, args, stats):
    admissions = []
    completions = []
    transfers = 0
    peak_rows = 0
    for offset in range(0, len(ids), args.batch):
        batch = ids[offset : offset + args.batch]
        start = perf_counter_ns()
        for thread in batch:
            t = perf_counter_ns()
            await service.prompt(thread, "hello", request_id="next")
            admissions.append((perf_counter_ns() - t) / 1e6)
            worker = service._workers.get((thread, "next"))
            history = getattr(worker, "history", None)
            if history is not None and history.rows:
                transfers += 1
                peak_rows = max(peak_rows, len(history.rows))
        for thread in batch:
            receipt = await service.wait(thread, "next")
            if receipt.status != "completed":
                raise RuntimeError(f"Unexpected worker status {receipt.status}")
        completions.append((perf_counter_ns() - start) / 1e6)
    stats.update(
        admit_p50_ms=median(admissions),
        batch_complete_p50_ms=median(completions),
        offered_transfers=transfers,
        peak_pending_rows=peak_rows,
    )
    pending = getattr(service, "_pending_history", None)
    stats["idle_pending_rows"] = len(pending.rows) if pending else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--sessions", type=positive, default=16)
    parser.add_argument("--turns", type=positive, default=128)
    parser.add_argument("--payload-bytes", type=positive, default=1024)
    parser.add_argument("--batch", type=positive, default=1)
    parser.add_argument(
        "--idle-ms",
        type=positive,
        help="Sample RSS before and after an idle interval, ahead of forced GC",
    )
    parser.add_argument(
        "--baseline", action="store_true", help="Read SQLite again after admission"
    )
    args = parser.parse_args()
    if args.seed:
        _seed(args.seed, args)
        return
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "checkpoints.db"
        subprocess.run(  # noqa: S603 - seed a private database in a fresh interpreter
            [
                sys.executable,
                __file__,
                "--seed",
                str(path),
                "--sessions",
                str(args.sessions),
                "--turns",
                str(args.turns),
                "--payload-bytes",
                str(args.payload_bytes),
            ],
            check=True,
        )
        result = asyncio.run(_measure(path, args))
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
