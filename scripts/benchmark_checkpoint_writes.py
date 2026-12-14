"""Measure the first SQLite checkpoint of successive runs in one thread."""

import argparse
import gc
import json
import sys
import tempfile
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from benchmark_checkpoint_poll import _ITEMS_PER_TURN, _turn_items
from benchmark_event_memory import positive

from msgflux._private.checkpoint_write import tracker_from_commit
from msgflux.data.stores import SQLiteCheckpointStore


def _history(args):
    # Generate the history outside the measurement. Every run adds one turn.
    source = _turn_items(
        (args.turns + args.runs + 2) * _ITEMS_PER_TURN,
        args.payload_bytes,
        paused=False,
        nested=True,
    )
    items = [next(source) for _ in range(args.turns * _ITEMS_PER_TURN)]
    if args.unicode:
        # Replace two ASCII bytes with a two-byte character, leaving the
        # encoded length of each message unchanged.
        for item in items:
            if item["type"] == "message":
                part = item["content"][0]
                part["text"] = part["text"][:-2] + "á"
    return source, items


def _text_bytes(items):
    return sum(
        sys.getsizeof(item["content"][0]["text"])
        for item in items
        if item["type"] == "message"
    )


def _measure(store, args):
    source, items = _history(args)
    state = {"status": "completed", "messages": {"items": items}}

    def commit(index):
        ack = store.commit_state(
            "bench", "thread", str(index), state, expected_revision=0
        )
        if tracker_from_commit(ack, store) is None:
            raise RuntimeError("Missing checkpoint tracker")

    def advance():
        items.extend(next(source) for _ in range(_ITEMS_PER_TURN))
        if args.edit:
            items[1]["content"][0]["text"] = str(len(items))

    initial = _text_bytes(items)
    commit(0)
    growth = _text_bytes(items) - initial
    samples = []
    for index in range(1, args.runs + 1):
        advance()
        start = perf_counter_ns()
        commit(index)
        samples.append((perf_counter_ns() - start) / 1e6)

    # Separate allocation and SQL tracing from timing and from each other.
    advance()
    gc.collect()
    tracemalloc.start()
    try:
        commit("peak")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    attempts = 0

    def trace(sql):
        nonlocal attempts
        if sql.startswith("INSERT INTO checkpoint_message_items"):
            attempts += 1

    advance()
    store._conn.set_trace_callback(trace)
    try:
        commit("trace")
    finally:
        store._conn.set_trace_callback(None)
    restored = store.load_state("bench", "thread", "trace")
    if restored["messages"]["items"] != items:
        raise RuntimeError("Restored conversation differs from input")
    return {
        **vars(args),
        "commit_and_tracker_p50_ms": median(samples),
        "python_peak_bytes": peak,
        "initial_text_growth_bytes": growth,
        "final_items": len(items),
        "payload_insert_attempts": attempts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=positive, default=128)
    parser.add_argument("--payload-bytes", type=positive, default=1024)
    parser.add_argument(
        "--unicode", action="store_true", help="Include accents in the initial history"
    )
    parser.add_argument("--runs", type=positive, default=10)
    parser.add_argument(
        "--edit", action="store_true", help="Also change the first user message"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        store = SQLiteCheckpointStore(Path(root) / "checkpoints.db")
        try:
            result = _measure(store, args)
        finally:
            store.close()
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
