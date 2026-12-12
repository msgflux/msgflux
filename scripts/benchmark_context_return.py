"""Compare the cost of a disposable branch and its SQLite return point."""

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
from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.runtime import ContextScopeController


def _save(store, messages, run):
    state = {"status": "completed", "messages": messages._to_state()}
    ack = store.commit_state("bench", "thread", run, state, expected_revision=0)
    if tracker_from_commit(ack, store) is None:
        raise RuntimeError("Could not initialize append tracker")


def _measure(args, *, trace=False):
    source = _turn_items(
        args.turns * _ITEMS_PER_TURN, args.payload_bytes, paused=False, nested=True
    )
    messages = ChatMessages(list(source), thread_id="thread", namespace="bench")
    controller = ContextScopeController()
    with tempfile.TemporaryDirectory() as root:
        store = SQLiteCheckpointStore(Path(root) / "checkpoints.db")
        try:
            gc.collect()
            if trace:
                tracemalloc.start()
            start = perf_counter_ns()
            controller.open(messages, "work", summary="Check results")
            opened = perf_counter_ns()
            if args.edit:
                messages[1]["content"][0]["text"] = "private edit"
            for index in range(args.saves):
                messages.add_user(f"private transcript {index}")
                _save(store, messages, str(index))
            saved = perf_counter_ns()
            controller.close(messages, summary="Verified result")
            _save(store, messages, "final")
            end = perf_counter_ns()
            if trace:
                peak = tracemalloc.get_traced_memory()[1]
            size = store._conn.execute(
                "SELECT length(CAST(state AS BLOB)) FROM checkpoints WHERE run_id = '0'"
            ).fetchone()[0]
            latest = store.load_state("bench", "thread", "final")["messages"]
            if "private" in str(latest["items"]) or "Verified result" not in str(
                latest["items"]
            ):
                raise RuntimeError("Incorrect return to main")
            if trace:
                return {
                    "python_peak_bytes": peak,
                    "active_state_row_bytes": size,
                    "retained_private_metadata": "private" in str(latest["metadata"]),
                }
            return {
                "open_ms": (opened - start) / 1e6,
                "active_ms": (saved - opened) / 1e6,
                "close_and_save_ms": (end - saved) / 1e6,
                "total_ms": (end - start) / 1e6,
            }
        finally:
            if trace:
                tracemalloc.stop()
            store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=positive, default=128)
    parser.add_argument("--payload-bytes", type=positive, default=1024)
    parser.add_argument("--saves", type=positive, default=3)
    parser.add_argument("--rounds", type=positive, default=3)
    parser.add_argument("--edit", action="store_true")
    args = parser.parse_args()
    runs = [_measure(args) for _ in range(args.rounds)]
    metrics = {name: median(run[name] for run in runs) for name in runs[0]}
    sys.stdout.write(
        json.dumps({**vars(args), **metrics, **_measure(args, trace=True)}) + "\n"
    )


if __name__ == "__main__":
    main()
