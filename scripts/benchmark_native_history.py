"""Benchmark native history/snapshot acceleration against Python fallbacks."""

import gc
import json
import statistics
import sys
import time
import tracemalloc

import msgspec

import msgflux.chat_messages as chat_module
from msgflux._private import history_copy
from msgflux.chat_messages import ChatMessages
from msgflux.models.types import ChatCompletionModel
from msgflux.runtime.event_hub import ThreadSnapshot
from msgflux.runtime.service import serialization


def build_history(messages=360, size=4096):
    history = ChatMessages(thread_id="thread", namespace="agent")
    for index in range(messages):
        if index % 5 == 4:
            history.append(
                {
                    "type": "function_call",
                    "call_id": f"call-{index}",
                    "name": "lookup",
                    "arguments": '{"q":1}',
                }
            )
            history.append(
                {
                    "type": "function_call_output",
                    "call_id": f"call-{index}",
                    "output": ("é" if index % 7 == 0 else "a") * size,
                }
            )
        else:
            history.append(
                {
                    "type": "message",
                    "role": "user" if index % 2 == 0 else "assistant",
                    "content": ("x" if index % 3 else "ç") * size,
                }
            )
    return history


def measure(fn, rounds=5):
    times = []
    peak = 0
    for _ in range(rounds):
        gc.collect()
        tracemalloc.start()
        start = time.perf_counter()
        result = fn()
        times.append((time.perf_counter() - start) * 1e3)
        peak = max(peak, tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        del result
    return {"ms": round(statistics.median(times), 3), "peak_mb": round(peak / 1e6, 3)}


def main():
    history = build_history()
    snapshot = ThreadSnapshot("thread", namespace="agent", messages=history)
    plain = ChatMessages(thread_id="thread", namespace="agent")
    for index in range(800):
        plain.append(
            {
                "type": "message",
                "role": "user" if index % 2 == 0 else "assistant",
                "content": ("é" if index % 4 == 0 else "x")
                * (700 if index % 5 == 0 else 20),
            }
        )
    nested = [
        {"type": "message", "content": ["é" * 40, {"nested": [1, 2, None, True]}]}
        for _ in range(800)
    ]

    # Snapshot bytes endpoint: current native path vs pre-change Python/msgspec path.
    new_snapshot = measure(lambda: serialization.encode_snapshot(snapshot))
    old_parts = serialization._snapshot_parts
    old_project = chat_module._project_chatml
    serialization._snapshot_parts = lambda _snapshot: None
    chat_module._project_chatml = None
    try:
        old_snapshot = measure(lambda: serialization.encode_snapshot(snapshot))
    finally:
        serialization._snapshot_parts = old_parts
        chat_module._project_chatml = old_project

    # Snapshot streaming: blocks emitted without retaining the full JSON bytes.
    def consume_blocks():
        count = total = 0
        blocks = serialization.snapshot_block_iter(snapshot)
        if blocks is None:
            raise RuntimeError("snapshot streaming path unavailable")
        for block in blocks:
            count += 1
            total += len(block)
            del block
        return total

    streaming = measure(consume_blocks)

    # Pure-message model request projection: native vs Python list comprehension.
    new_chatml = measure(plain.to_chatml)
    chat_module._project_chatml = None
    try:
        old_chatml = measure(plain.to_chatml)
    finally:
        chat_module._project_chatml = old_project

    # Nested history copy and exact identity comparison.
    new_copy = measure(lambda: history_copy.copy_history_tree(nested), rounds=10)
    old_copy_fn = history_copy._copy_tree
    old_plain_fn = history_copy._plain_tree
    history_copy._copy_tree = None
    history_copy._plain_tree = None
    try:
        old_copy = measure(lambda: history_copy.copy_history_tree(nested), rounds=10)
    finally:
        history_copy._copy_tree = old_copy_fn
        history_copy._plain_tree = old_plain_fn
    copied = history_copy.copy_history_tree(nested)
    new_same = measure(
        lambda: history_copy.same_history_copy(nested, copied), rounds=10
    )
    old_same_fn = history_copy._same_tree
    history_copy._same_tree = None
    try:
        old_same = measure(
            lambda: history_copy.same_history_copy(nested, copied), rounds=10
        )
    finally:
        history_copy._same_tree = old_same_fn

    # Token estimate: current native size path vs pre-change materialize+encode.
    model = ChatCompletionModel()
    new_tokens = measure(lambda: model.count_context_tokens(plain, system_prompt="s"))

    edited = plain.copy()

    def old_tokens():
        payload = edited.materialize_context()
        items = payload.to_items()
        data = msgspec.json.encode(
            {
                "system_prompt": "s",
                "messages": items,
                "tools": None,
            }
        )
        return max(1, (len(data) + 2) // 3)

    old_tokens_result = measure(old_tokens)

    sys.stdout.write(
        json.dumps(
            {
                "snapshot_bytes": {
                    "items": len(history),
                    "old": old_snapshot,
                    "new": new_snapshot,
                    "speedup": round(old_snapshot["ms"] / new_snapshot["ms"], 2),
                    "memory_reduction": round(
                        old_snapshot["peak_mb"] / new_snapshot["peak_mb"], 2
                    ),
                },
                "snapshot_streaming": {
                    "items": len(history),
                    **streaming,
                    "memory_reduction_vs_old_bytes": round(
                        old_snapshot["peak_mb"] / streaming["peak_mb"], 1
                    ),
                },
                "plain_chatml": {
                    "items": len(plain),
                    "old": old_chatml,
                    "new": new_chatml,
                    "speedup": round(old_chatml["ms"] / new_chatml["ms"], 2),
                },
                "history_copy": {
                    "nodes": len(nested),
                    "old": old_copy,
                    "new": new_copy,
                    "speedup": round(old_copy["ms"] / new_copy["ms"], 2),
                    "memory_reduction": round(
                        old_copy["peak_mb"] / new_copy["peak_mb"], 2
                    ),
                },
                "same_history_copy": {
                    "nodes": len(nested),
                    "old": old_same,
                    "new": new_same,
                    "speedup": round(old_same["ms"] / new_same["ms"], 2),
                },
                "count_context_tokens": {
                    "items": len(plain),
                    "old": old_tokens_result,
                    "new": new_tokens,
                    "speedup": round(old_tokens_result["ms"] / new_tokens["ms"], 2),
                    "memory_reduction": round(
                        old_tokens_result["peak_mb"] / new_tokens["peak_mb"], 2
                    ),
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
