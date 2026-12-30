"""Offline event-loop probe for Agent/model request construction."""

import argparse
import asyncio
import gc
import json
import os
import sys
import tempfile
import time
from math import ceil
from pathlib import Path
from unittest.mock import Mock

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.models._http_json import prepare_json
from msgflux.models.providers.openai import OpenAIChatCompletion
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent, Module
from msgflux.nn.modules.tool.definitions import ToolDefinition
from msgflux.nn.modules.tool.registry import ToolRegistry
from msgflux.runtime import ExecutionScope, execution_context
from msgflux.tools import ToolCatalogEntry, ToolCatalogView, ToolRef
from msgflux.tools.specs import DispatchSpec, LoadingSpec

os.environ.setdefault("OPENAI_API_KEY", "offline-benchmark-placeholder")

_TICK_SECONDS = 0.001


class LoopLagProbe:
    """1ms heartbeat measuring how late the event loop wakes it."""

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


async def _measure_async(label, func, *, rounds):
    for _ in range(1):
        result = await func()
        del result
    gc.collect()
    delays = []
    round_maxes = []
    walls = []
    for _ in range(rounds):
        gc.collect()
        probe = LoopLagProbe()
        probe.start()
        started = time.perf_counter()
        try:
            result = await func()
            walls.append((time.perf_counter() - started) * 1000.0)
            await asyncio.sleep(0.0005)
            del result
        finally:
            values = probe.stop()
            delays.extend(values)
            round_maxes.append(max(values, default=0.0))
    return {
        "label": label,
        "rounds": rounds,
        "round_max_p50_ms": round(_percentile(round_maxes, 50), 3),
        "wall_p50_ms": round(_percentile(walls, 50), 3),
        **_lag_stats(delays),
    }


async def _measure_sync(label, func, *, rounds):
    durations = []
    round_maxes = []
    delays = []
    for _ in range(rounds):
        gc.collect()
        probe = LoopLagProbe()
        probe.start()
        started = time.perf_counter()
        result = func()
        durations.append((time.perf_counter() - started) * 1000.0)
        del result
        await asyncio.sleep(0.001)
        values = probe.stop()
        delays.extend(values)
        round_maxes.append(max(values, default=0.0))
    return {
        "label": label,
        "rounds": rounds,
        "duration_p50_ms": round(_percentile(durations, 50), 3),
        "round_max_p50_ms": round(_percentile(round_maxes, 50), 3),
        **_lag_stats(delays),
    }


def _make_items(count, content_bytes):
    items = []
    for turn_index in range(max(1, count // 4)):
        turn = {"type": "turn", "turn_id": f"r{turn_index}", "index": turn_index}
        items.append({**turn, "event": "start", "item_id": f"a{turn_index}"})
        for offset, role in enumerate(("user", "assistant")):
            index = turn_index * 2 + offset
            prefix = "prompt" if role == "user" else "answer"
            text = f"{prefix} {index}:" + "x" * content_bytes
            items.append(
                {
                    "type": "message",
                    "role": role,
                    "item_id": f"m{index}",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "text", "text": f"part{index}"},
                    ],
                    "metadata": {
                        "model": {
                            "name": "model",
                            "usage": {"prompt": 42, "generated": 123},
                        },
                        "flags": ["a", "b", "c"],
                    },
                }
            )
        items.append({**turn, "event": "complete", "item_id": f"d{turn_index}"})
    return items


def _make_history(item_count, content_bytes):
    items = _make_items(item_count, content_bytes)
    with tempfile.TemporaryDirectory() as folder:
        store = SQLiteCheckpointStore(Path(folder) / "cp.db")
        try:
            store.commit_state(
                "bench",
                "thread",
                "run",
                {"status": "completed", "messages": {"items": items}},
            )
            state = store.load_latest_run("bench", "thread")
        finally:
            store.close()
    messages = ChatMessages()
    messages._hydrate_state(state["messages"], take_ownership=True)
    return messages


def _tool_schema(prop_count, desc_chars):
    return {
        "type": "object",
        "properties": {
            f"field_{prop}": {
                "type": "string",
                "description": f"Parameter field_{prop} " + "d" * desc_chars,
            }
            for prop in range(prop_count)
        },
        "required": [f"field_{prop}" for prop in range(min(5, prop_count))],
    }


def _make_catalog(tools, props, desc_chars):
    entries = []
    for index in range(tools):
        schema = _tool_schema(props, desc_chars)
        entries.append(
            ToolCatalogEntry(
                ref=ToolRef(library_id="bench", tool_id=f"tool_{index}"),
                description=f"Benchmark tool {index} " + "x" * desc_chars,
                input_schema=schema,
            )
        )
    return ToolCatalogView(
        library_id="bench", thread_id="thread", entries=tuple(entries)
    )


class _Executor(Module):
    def __call__(self, **_kwargs):
        return None

    async def acall(self, **_kwargs):
        return None


def _make_registry(tools, props, desc_chars):
    definitions = []
    for index in range(tools):
        definitions.append(
            ToolDefinition(
                name=f"tool_{index}",
                executor=_Executor(),
                description=f"Benchmark tool {index} " + "x" * desc_chars,
                input_schema=_tool_schema(props, desc_chars),
                annotations={},
                loading=LoadingSpec(),
                dispatch=DispatchSpec(),
            )
        )
    return ToolRegistry("bench", definitions)


async def _reply(*_args, **_kwargs):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add("done")
    return response


async def _run(args):
    scope = ExecutionScope(namespace="bench", thread_id="thread", run_id="run")
    results = []
    messages = _make_history(args.items, args.content_bytes)
    catalog = _make_catalog(args.tools, args.props, args.desc_chars)
    registry = _make_registry(args.tools, args.props, args.desc_chars)
    responses_model = OpenAIChatCompletion(model_id="gpt-5.6", api_mode="responses")
    chat_model = OpenAIChatCompletion(model_id="gpt-5.6", api_mode="chat_completions")

    results.append(
        await _measure_sync(
            "ToolRegistry.catalog_view_warm",
            lambda: registry.catalog_view("thread"),
            rounds=args.rounds,
        )
    )
    results.append(
        await _measure_sync(
            "catalog.portable_schemas",
            catalog.portable_schemas,
            rounds=args.rounds,
        )
    )
    results.append(
        await _measure_sync(
            "OpenAI.responses._tools_to_responses",
            lambda: responses_model._tools_to_responses(catalog),
            rounds=args.rounds,
        )
    )
    results.append(
        await _measure_sync(
            "OpenAI.responses._build_generation_params",
            lambda: responses_model._build_generation_params(
                messages, "system prompt", None, catalog
            ),
            rounds=args.rounds,
        )
    )
    results.append(
        await _measure_sync(
            "OpenAI.chat._build_generation_params",
            lambda: chat_model._build_generation_params(
                messages, "system prompt", None, catalog
            ),
            rounds=args.rounds,
        )
    )
    chat_params = chat_model._build_generation_params(
        messages, "system prompt", None, catalog
    )
    results.append(
        await _measure_sync(
            "prepare_json.chat_payload",
            lambda: prepare_json(chat_params),
            rounds=args.rounds,
        )
    )

    agent = Agent(name="bench", model=Mock(model_type="chat_completion"))
    agent.generator.aforward = _reply
    agent.tool_library.get_tool_catalog_view = lambda *_args, **_kwargs: catalog
    with execution_context(scope=scope):
        results.append(
            await _measure_async(
                "Agent._aexecute_model",
                lambda: agent._aexecute_model(messages, vars={}, scope=scope),
                rounds=args.rounds,
            )
        )
    json.dump({"results": results}, sys.stdout, indent=2)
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
    parser.add_argument("--tools", type=_positive, default=100)
    parser.add_argument("--props", type=_positive, default=20)
    parser.add_argument("--desc-chars", type=_positive, default=120)
    parser.add_argument("--rounds", type=_positive, default=3)
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
