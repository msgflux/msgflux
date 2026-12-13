"""Measure Agent saves within one SQLite run as history length and text size vary."""

import argparse
import gc
import json
import sys
import tempfile
import tracemalloc
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import Mock

from benchmark_checkpoint_poll import _ITEMS_PER_TURN, _turn_items
from benchmark_event_memory import positive

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime import (
    AgentRun,
    ExecutionScope,
    agent_run_context,
    execution_context,
)


def _size_text_parts(items, args):
    """Calibrate synthetic text before the run, excluding chat template overhead."""
    from tokenizers import Tokenizer  # noqa: PLC0415

    tokenizer = Tokenizer.from_file(args.tokenizer_json)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    messages = [item for item in items if item["type"] == "message"]
    budget, extra = divmod(args.text_tokens, len(messages))
    line = (
        "Record the result of the previous tool call before processing the next item.\n"
    )
    line_cost = count(line)
    for i, item in enumerate(messages):
        target = budget + (i < extra)
        first, second = item["content"]
        prefix = first["text"] + "\n"
        remaining = target - count(prefix) - count(second["text"])
        if remaining < 0:
            raise ValueError("Insufficient tokens for the requested turn count")
        text = prefix + line * max(0, remaining // line_cost - 1)
        padding = target - count(second["text"]) - count(text)
        first["text"] = text + " data" * padding
        if count(first["text"]) + count(second["text"]) != target:
            raise ValueError("Tokenizer does not support the synthetic padding")
    return sum(
        len(part["text"].encode()) for item in messages for part in item["content"]
    )


def _measure(path, args):
    scope = ExecutionScope(namespace="bench", thread_id="thread", run_id="active")
    run = AgentRun(
        namespace=scope.namespace, thread_id=scope.thread_id, run_id=scope.run_id
    )
    source = list(
        _turn_items(
            args.turns * _ITEMS_PER_TURN,
            args.payload_bytes or 0,
            paused=False,
            nested=True,
        )
    )
    text_bytes = _size_text_parts(source, args) if args.text_tokens else None
    messages = ChatMessages(
        source, thread_id=scope.thread_id, namespace=scope.namespace
    )
    del source
    messages.begin_turn(turn_id=scope.run_id)
    store = SQLiteCheckpointStore(path)
    agent = Agent(
        name=scope.namespace,
        model=Mock(model_type="chat_completion"),
        checkpoint_store=store,
    )
    append = store.append_state
    storage_times = []

    def record(*a, **kwargs):
        start = perf_counter_ns()
        result = append(*a, **kwargs)
        storage_times.append((perf_counter_ns() - start) / 1e6)
        return result

    def save():
        agent._checkpoint_save(messages, {}, status="running")

    def advance(index):
        messages.add_assistant(f"delta {index}")
        if args.edit:
            messages[1]["content"][0]["text"] = f"edit {index}"

    store.append_state = record
    elapsed = []
    try:
        with execution_context(scope=scope), agent_run_context(run):
            save()
            advance(-1)
            start = perf_counter_ns()
            save()
            first_ms = (perf_counter_ns() - start) / 1e6
            for i in range(args.rounds):
                advance(i)
                start = perf_counter_ns()
                save()
                elapsed.append((perf_counter_ns() - start) / 1e6)
            advance(args.rounds)
            gc.collect()
            tracemalloc.start()
            try:
                save()
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
        if len(storage_times) != (0 if args.edit else args.rounds + 2):
            raise RuntimeError("Unexpected number of appends")
    finally:
        del store.append_state
        store.close()

    store = SQLiteCheckpointStore(path)
    try:
        state = store.load_state(scope.namespace, scope.thread_id, scope.run_id)
        if state["messages"] != messages._to_state():
            raise RuntimeError("Reopened history differs from the live conversation")
    finally:
        store.close()
    metrics = {
        **vars(args),
        "first_ms": first_ms,
        "total_ms": median(elapsed),
        "python_peak_bytes": peak,
    }
    if text_bytes is not None:
        metrics["text_bytes"] = text_bytes
    if storage_times:
        metrics["first_store_ms"] = storage_times[0]
        metrics["store_ms"] = median(storage_times[1:-1])
        metrics["agent_ms"] = median(
            t - s for t, s in zip(elapsed, storage_times[1:-1], strict=True)
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=positive, default=512)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--payload-bytes", type=positive)
    size.add_argument("--text-tokens", type=positive)
    parser.add_argument(
        "--tokenizer-json",
        help="Local tokenizer.json for the optional token-count fixture",
    )
    parser.add_argument("--rounds", type=positive, default=5)
    parser.add_argument("--edit", action="store_true")
    args = parser.parse_args()
    if bool(args.tokenizer_json) != bool(args.text_tokens):
        parser.error("--text-tokens and --tokenizer-json must be used together")
    if not args.text_tokens and not args.payload_bytes:
        args.payload_bytes = 4096
    with tempfile.TemporaryDirectory() as root:
        result = _measure(Path(root) / "checkpoints.db", args)
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
