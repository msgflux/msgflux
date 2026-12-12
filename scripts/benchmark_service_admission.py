"""Measure one SQLite service admission in a fresh process."""

import argparse
import gc
import json
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

from benchmark_event_memory import _rss_bytes, positive

from msgflux.runtime.service import SQLiteServiceStore
from msgflux.runtime.service.records import ServiceBusyError, ServiceThread


def _measure(path: Path, payload_bytes: int, *, busy: bool) -> dict:
    store = SQLiteServiceStore(path)
    try:
        store.bind_thread(ServiceThread("thread", "agent"))
        if busy:
            store.admit("thread", "active", "initial", "main")
        gc.collect()
        before = _rss_bytes()
        prompt = "x" * payload_bytes
        start = perf_counter_ns()
        try:
            store.admit("thread", "measured", prompt, "main")
        except ServiceBusyError:
            if not busy:
                raise
        else:
            if busy:
                raise RuntimeError("The busy thread accepted another request")
        elapsed = perf_counter_ns() - start
        del prompt
        gc.collect()
        after = _rss_bytes()
    finally:
        store.close()
    gc.collect()
    return {
        "payload_bytes": payload_bytes,
        "busy": busy,
        "admit_ms": elapsed / 1e6,
        "rss_before_bytes": before,
        "rss_after_gc_bytes": after,
        "rss_after_close_bytes": _rss_bytes(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-bytes", type=positive, default=8 * 1024 * 1024)
    parser.add_argument("--busy", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "service.sqlite3"
        result = _measure(path, args.payload_bytes, busy=args.busy)
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
