"""Offline event-loop probe for exposed-history checkpoint append planning."""

import argparse
import asyncio
import json
import sys
import tempfile
import time
from math import ceil
from pathlib import Path
from unittest.mock import Mock

from msgflux._private.checkpoint_write import tracker_snapshot
from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime import (
    AgentRun,
    ExecutionScope,
    agent_run_context,
    execution_context,
)

_TICK_SECONDS = 0.001


class LoopLagProbe:
    def __init__(self):
        self.delays = []
        self._loop = None
        self._handle = None
        self._stopped = False
        self.started = 0.0

    def _tick(self, due):
        if self._stopped:
            return
        loop = self._loop
        now = loop.time()
        self.delays.append(max(0.0, (now - due) * 1000.0))
        next_due = now + _TICK_SECONDS
        self._handle = loop.call_at(next_due, self._tick, next_due)

    def start(self):
        self._loop = asyncio.get_running_loop()
        self.started = time.perf_counter()
        due = self._loop.time()
        self._handle = self._loop.call_at(due, self._tick, due)

    def stop(self):
        self._stopped = True
        if self._handle is not None:
            self._handle.cancel()
            self._handle = None
        return self.delays


def _percentile(values, percentile):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, ceil(len(ordered) * percentile / 100) - 1))
    return ordered[index]


def _lag_stats(values):
    return {
        "ticks": len(values),
        "max_ms": round(max(values, default=0.0), 3),
        "p50_ms": round(_percentile(values, 50), 3),
        "p95_ms": round(_percentile(values, 95), 3),
    }


def _make_items(count, content_bytes):
    items = []
    for turn_index in range(max(1, count // 4)):
        turn = {"type": "turn", "turn_id": f"r{turn_index}", "index": turn_index}
        items.append({**turn, "event": "start", "item_id": f"a{turn_index}"})
        for offset, role in enumerate(("user", "assistant")):
            index = turn_index * 2 + offset
            text = (
                ("prompt" if role == "user" else "answer")
                + f" {index}:"
                + "x" * content_bytes
            )
            items.append(
                {
                    "type": "message",
                    "role": role,
                    "item_id": f"m{index}",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "text", "text": f"part{index}"},
                    ],
                }
            )
        items.append({**turn, "event": "complete", "item_id": f"d{turn_index}"})
    return items


async def _reply(*_args, **_kwargs):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add("done")
    return response


async def _measure_scenario(root, args, *, expose=False, edit=False):
    store = SQLiteCheckpointStore(
        root / f"{'edit' if edit else 'exposed' if expose else 'native'}.db",
        synchronous="NORMAL",
    )
    scope = ExecutionScope(namespace="bench", thread_id="thread", run_id="run")
    run = AgentRun(namespace="bench", thread_id="thread", run_id="run")
    messages = ChatMessages(
        _make_items(args.items, args.content_bytes),
        thread_id="thread",
        namespace="bench",
    )
    messages.begin_turn(turn_id="run")
    agent = Agent(
        name="bench",
        model=Mock(model_type="chat_completion"),
        checkpoint_store=store,
    )
    agent.generator.aforward = _reply
    try:
        with execution_context(scope=scope), agent_run_context(run):
            agent._checkpoint_save(messages, {}, status="running")
            if expose:
                _ = messages[1]
            tracker, _revision = tracker_snapshot(run)
            if tracker is None:
                raise RuntimeError("initial save did not seed an append tracker")
            walls = []
            round_maxes = []
            delays = []
            for index in range(args.rounds):
                messages.add_assistant(f"delta {index}")
                if edit and index == 0:
                    messages[1]["content"] = [{"type": "text", "text": "edited prefix"}]
                probe = LoopLagProbe()
                probe.start()
                started = time.perf_counter()
                await agent._acheckpoint_save(messages, {}, status="running")
                walls.append((time.perf_counter() - started) * 1000.0)
                await asyncio.sleep(0.001)
                values = probe.stop()
                delays.extend(values)
                round_maxes.append(max(values, default=0.0))
            # Separate steady-state wall timing without a competing 1ms probe.
            steady_walls = []
            for index in range(args.rounds):
                messages.add_assistant(f"steady {index}")
                started = time.perf_counter()
                await agent._acheckpoint_save(messages, {}, status="running")
                steady_walls.append((time.perf_counter() - started) * 1000.0)
            state = store.load_state("bench", "thread", "run")
            if state is None or not state.get("messages"):
                raise RuntimeError("missing final checkpoint state")
            return {
                "label": "edit" if edit else "exposed" if expose else "native",
                "items": args.items,
                "content_bytes": args.content_bytes,
                "rounds": args.rounds,
                "save_wall_under_probe_p50_ms": round(_percentile(walls, 50), 3),
                "save_wall_under_probe_max_ms": round(max(walls), 3),
                "steady_wall_p50_ms": round(_percentile(steady_walls, 50), 3),
                "round_max_p50_ms": round(_percentile(round_maxes, 50), 3),
                "round_max_max_ms": round(max(round_maxes), 3),
                **_lag_stats(delays),
            }
    finally:
        store.close()


async def _run(args):
    scenarios = []
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        scenarios.append(await _measure_scenario(root, args, expose=False))
        scenarios.append(await _measure_scenario(root, args, expose=True))
        scenarios.append(await _measure_scenario(root, args, edit=True))
    json.dump({"results": scenarios}, sys.stdout, indent=2)
    sys.stdout.write("\n")


def _positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", type=_positive, default=2000)
    parser.add_argument("--content-bytes", type=_positive, default=4096)
    parser.add_argument("--rounds", type=_positive, default=3)
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
