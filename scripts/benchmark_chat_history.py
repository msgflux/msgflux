"""Compare history snapshots and alternating SQLite service turns offline."""

import argparse
import asyncio
import gc
import json
import sys
import tempfile
import tracemalloc
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import Mock, patch

from benchmark_checkpoint_poll import _ITEMS_PER_TURN, _turn_items
from benchmark_event_memory import positive
from benchmark_service_prompt import _reply

import msgflux.chat_messages as chat_module
from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores import base as store_module
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore


def _deepcopy_history(value, *, owner=None):
    # The synthetic inputs are plain trees. Keep ownership eligibility the
    # same for both strategies while changing only the copy operation.
    del owner
    return deepcopy(value)


def _measure(method, rounds):
    elapsed = []
    for _ in range(rounds):
        gc.collect()
        start = perf_counter_ns()
        result = method()
        elapsed.append((perf_counter_ns() - start) / 1e6)
        del result
    gc.collect()
    tracemalloc.start()
    try:
        method()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return {"p50_ms": median(elapsed), "python_peak_bytes": peak}


def _snapshots(messages, rounds):
    target = ChatMessages()
    state = messages._to_state()
    methods = {
        "copy": messages.copy,
        "serialize": messages._to_state,
        "hydrate": lambda: target._hydrate_state(state),
        "publish": lambda: target._replace_from(messages),
        "materialize": messages.materialize_context,
        "chatml": messages.to_chatml,
        "responses": messages.to_responses_input,
    }
    return {name: _measure(method, rounds) for name, method in methods.items()}


async def _service(root, messages, pairs):
    checkpoints = SQLiteCheckpointStore(root / "checkpoints.db")
    journal = SQLiteServiceStore(root / "journal.db")
    service = AgentService(store=journal)

    def factory(_thread):
        agent = Agent(
            name="bench",
            model=Mock(model_type="chat_completion"),
            checkpoint_store=checkpoints,
        )
        agent.generator.aforward = _reply
        return AgentSession(agent)

    async def turn(request_id):
        start = perf_counter_ns()
        await service.prompt("thread", "input" * 100, request_id=request_id)
        result = await service.wait("thread", request_id)
        if result.status != "completed":
            raise RuntimeError(f"Unexpected worker status {result.status}")
        return (perf_counter_ns() - start) / 1e6

    try:
        service.register("main", factory)
        await service.open_thread("main", thread_id="thread")
        checkpoints.commit_state(
            "bench",
            "thread",
            "seed",
            {"status": "completed", "messages": messages._to_state()},
        )
        await turn("warmup")
        # Only change the copy helper between completed requests. Reverse the
        # order each pair so both paths see a similar growing history.
        methods = {"deepcopy": _deepcopy_history, "guarded": chat_module.copy_history}
        timings = {name: [] for name in methods}
        for i in range(pairs):
            order = list(methods)
            if i % 2:
                order.reverse()
            for name in order:
                with (
                    patch.object(chat_module, "copy_history", methods[name]),
                    patch.object(store_module, "copy_history", methods[name]),
                ):
                    timings[name].append(await turn(f"{name}-{i}"))
        return {name: median(samples) for name, samples in timings.items()}
    finally:
        await service.aclose()
        checkpoints.close()
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=positive, default=128)
    parser.add_argument("--payload-bytes", type=positive, default=1024)
    parser.add_argument("--rounds", type=positive, default=9)
    parser.add_argument(
        "--pairs",
        type=positive,
        help="Also compare two copy strategies in the same service",
    )
    args = parser.parse_args()
    items = _turn_items(
        args.turns * _ITEMS_PER_TURN, args.payload_bytes, paused=False, nested=True
    )
    messages = ChatMessages(list(items), thread_id="thread", namespace="bench")
    metrics = {"args": vars(args), "snapshots": _snapshots(messages, args.rounds)}
    if args.pairs:
        with tempfile.TemporaryDirectory() as root:
            metrics["service_p50_ms"] = asyncio.run(
                _service(Path(root), messages, args.pairs)
            )
    sys.stdout.write(json.dumps(metrics) + "\n")


if __name__ == "__main__":
    main()
