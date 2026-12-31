"""Benchmark one-prepare checkpoint item staging against the previous path."""

import gc
import json
import statistics
import sys
import time
import tracemalloc

from msgflux.data.stores import SQLiteCheckpointStore


def _items(count=400, size=2048, *, use_unicode):
    text = ("é" if use_unicode else "a") * size
    return [
        {
            "item_id": f"item-{index}",
            "role": "user" if index % 2 == 0 else "assistant",
            "content": text,
        }
        for index in range(count)
    ]


def _measure(fn, rounds=4):
    times = []
    peak = 0
    for _ in range(rounds):
        gc.collect()
        tracemalloc.start()
        started = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - started) * 1e3)
        peak = max(peak, tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        del result
    return {"ms": round(statistics.median(times), 3), "peak_mb": round(peak / 1e6, 3)}


def main():
    report = {}
    for use_unicode in (True, False):
        items = _items(use_unicode=use_unicode)

        store = SQLiteCheckpointStore(":memory:")
        try:
            new = _measure(
                lambda store=store, items=items: store._prepare_append_items(
                    "ns", "thread", items, start_index=0
                )
            )
            original = store._prepared_encoder
            store._prepared_encoder = lambda: None
            try:
                old = _measure(
                    lambda store=store, items=items: store._prepare_append_items(
                        "ns", "thread", items, start_index=0
                    )
                )
            finally:
                store._prepared_encoder = original
        finally:
            store.close()
        label = "unicode" if use_unicode else "ascii"
        report[label] = {
            "items": len(items),
            "old": old,
            "new": new,
            "speedup": round(old["ms"] / new["ms"], 2),
        }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
