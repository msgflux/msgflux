"""Measure SQLite checkpoint reads with the writer in a separate process."""

import argparse
import gc
import json
import math
import subprocess
import sys
import tempfile
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from benchmark_event_memory import _rss_bytes, positive

from msgflux.data.stores import CheckpointCursor, SQLiteCheckpointStore

_RUN = ("benchmark", "thread", "run")


def _seed(path, count, size, *, admission):
    store = SQLiteCheckpointStore(path)
    try:
        items = [
            {"role": "user", "item_id": str(i), "content": f"{i}:" + "x" * size}
            for i in range(count)
        ]
        status = "completed" if admission else "running"
        commit = store.commit_state(
            *_RUN, {"status": status, "messages": {"items": items}}
        )
        return commit.state["_checkpoint"]["stream_id"]
    finally:
        store.close()


def _reader(store, cursor, args):
    if args.admission:
        from unittest.mock import Mock  # noqa: PLC0415

        from msgflux.nn import Agent  # noqa: PLC0415
        from msgflux.runtime.service import AgentService, AgentSession  # noqa: PLC0415

        agent = Agent(
            name=_RUN[0],
            model=Mock(model_type="chat_completion"),
            checkpoint_store=store,
        )
        session = AgentSession(agent)
        if session.namespace != _RUN[0]:
            raise RuntimeError("Unexpected checkpoint namespace")

        return lambda: AgentService._validate_new_input(session, _RUN[1])

    def read():
        page = store.read_commits(*_RUN, after=None if args.snapshot else cursor)
        if page.cursor != cursor or page.events:
            raise RuntimeError("Unexpected checkpoint position")
        if args.snapshot:
            if len(page.snapshot["messages"]["items"]) != args.items:
                raise RuntimeError("Incomplete snapshot")
        elif page.snapshot is not None:
            raise RuntimeError("Unexpected snapshot")

    return read


def _measure(path, args):
    # Keep writer allocations and the first full snapshot out of reconnect RSS.
    stream_id = subprocess.check_output(  # noqa: S603 - this script seeds a private DB
        [
            sys.executable,
            __file__,
            "--seed",
            str(path),
            "--items",
            str(args.items),
            "--payload-bytes",
            str(args.payload_bytes),
            *(["--admission"] if args.admission else []),
        ],
        text=True,
    ).strip()
    cursor = CheckpointCursor(*_RUN, stream_id, 1)
    store = SQLiteCheckpointStore(path)

    try:
        read = _reader(store, cursor, args)
        conn = store._conn
        if args.cache_kib:
            conn.execute(f"PRAGMA cache_size=-{args.cache_kib}")
        cache_size = conn.execute("PRAGMA cache_size").fetchone()[0]
        gc.collect()
        before = _rss_bytes()
        durations = []
        for _ in range(args.reads):
            start = perf_counter_ns()
            read()
            durations.append((perf_counter_ns() - start) / 1e6)
        gc.collect()
        after = _rss_bytes()
        # Diagnostic only. This is not a normal service operation.
        conn.execute("PRAGMA shrink_memory")
        shrunk = _rss_bytes()
        statements = []
        conn.set_trace_callback(statements.append)
        read()
        conn.set_trace_callback(None)
        tracemalloc.start()
        try:
            read()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    finally:
        store.close()
    return {
        "items": args.items,
        "payload_bytes": args.payload_bytes,
        "reads": args.reads,
        "snapshot": args.snapshot,
        "admission": args.admission,
        "pragma_cache_size": cache_size,
        "p50_ms": median(durations),
        "p95_ms": sorted(durations)[math.ceil(0.95 * len(durations)) - 1],
        "rss_before_bytes": before,
        "rss_after_gc_bytes": after,
        "rss_after_shrink_bytes": shrunk,
        "python_peak_bytes": peak,
        "selects_per_read": sum(
            s.lstrip().upper().startswith("SELECT") for s in statements
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--items", type=positive, default=2048)
    parser.add_argument("--payload-bytes", type=positive, default=4096)
    parser.add_argument("--reads", type=positive, default=20)
    parser.add_argument("--cache-kib", type=positive)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--snapshot", action="store_true")
    mode.add_argument("--admission", action="store_true")
    args = parser.parse_args()
    if args.seed:
        sys.stdout.write(
            _seed(args.seed, args.items, args.payload_bytes, admission=args.admission)
        )
        return
    with tempfile.TemporaryDirectory() as directory:
        result = _measure(Path(directory) / "checkpoint.db", args)
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
