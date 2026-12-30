"""Offline event-loop probe for HTTP snapshot, SSE initial frame and compression."""

import argparse
import asyncio
import gc
import json
import sys
import tempfile
import time
from math import ceil
from pathlib import Path
from unittest.mock import Mock

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.http import ServiceHTTPConfig, create_service_app
from msgflux.runtime.service.records import ServiceThread

# Placeholder only authenticates in-process ASGI requests; no socket is opened.
_TOKEN = "http-loop-benchmark-token"  # noqa: S105

_TICK_SECONDS = 0.001


class LoopLagProbe:
    def __init__(self):
        self.delays = []
        self._loop = None
        self._handle = None
        self._stopped = False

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


async def _measure(label, func, *, rounds):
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
            await asyncio.sleep(0.0005)
            del result
        finally:
            values = probe.stop()
            delays.extend(values)
            round_maxes.append(max(values, default=0.0))
            walls.append((time.perf_counter() - started) * 1000.0)
    return {
        "label": label,
        "rounds": rounds,
        "round_max_p50_ms": round(_percentile(round_maxes, 50), 3),
        "wall_p50_ms": round(_percentile(walls, 50), 3),
        **_lag_stats(delays),
    }


async def _idle_baseline():
    probe = LoopLagProbe()
    probe.start()
    await asyncio.sleep(0.2)
    return {"label": "idle_baseline", **_lag_stats(probe.stop())}


def _make_items(count, content_bytes, *, nested):
    items = []
    if nested:
        for turn_index in range(max(1, count // 4)):
            turn = {"type": "turn", "turn_id": f"r{turn_index}", "index": turn_index}
            items.append({**turn, "event": "start", "item_id": f"a{turn_index}"})
            for offset, role in enumerate(("user", "assistant")):
                index = turn_index * 2 + offset
                char = "x" if role == "user" else "y"
                text = f"{'prompt' if role == 'user' else 'answer'} {index}:"
                text += char * content_bytes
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
    else:
        for index in range(count):
            role = "user" if index % 2 == 0 else "assistant"
            items.append(
                {
                    "type": "message",
                    "role": role,
                    "item_id": f"m{index}",
                    "content": (
                        ("prompt" if role == "user" else "answer")
                        + f" {index}:"
                        + "x" * content_bytes
                    ),
                }
            )
    return items


def _headers(encoding):
    return [
        (b"host", b"localhost"),
        (b"authorization", f"Bearer {_TOKEN}".encode()),
        (b"accept-encoding", encoding.encode()),
    ]


async def _asgi_request(app, path, *, encoding, stop_after_first_body=False):
    sent = []
    disconnect = asyncio.Event()
    request_sent = False
    first_body = asyncio.Event()

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)
        if message["type"] == "http.response.body" and message.get("body"):
            first_body.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": _headers(encoding),
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    task = asyncio.create_task(app(scope, receive, send))
    if not stop_after_first_body:
        await task
        return sent
    waiter = asyncio.create_task(first_body.wait())
    done, _ = await asyncio.wait((task, waiter), return_when=asyncio.FIRST_COMPLETED)
    if waiter in done:
        waiter.result()
    waiter.cancel()
    if not task.done():
        disconnect.set()
        await asyncio.sleep(0)
        if not task.done():
            task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return sent


def _body_bytes(messages):
    return b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )


async def _reply(*_args, **_kwargs):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add("done")
    return response


async def _run(args):
    results = [await _idle_baseline()]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        store = SQLiteCheckpointStore(root / "checkpoints.db")
        items = _make_items(args.items, args.content_bytes, nested=not args.plain)
        store.commit_state(
            "bench",
            "thread",
            "run",
            {"status": "completed", "messages": {"items": items}},
        )
        state = store.load_latest_run("bench", "thread")
        messages = ChatMessages()
        messages._hydrate_state(state["messages"], take_ownership=True)
        journal = SQLiteServiceStore(root / "journal.db")
        journal.bind_thread(ServiceThread("thread", "main"))
        service = AgentService(store=journal, cache_policy=None)

        def factory(_thread):
            agent = Agent(
                name="bench",
                model=Mock(model_type="chat_completion"),
                checkpoint_store=store,
            )
            agent.generator.aforward = _reply
            return AgentSession(agent)

        service.register("main", factory)
        app = create_service_app(
            service,
            token=_TOKEN,
            http_config=ServiceHTTPConfig(compression=True),
        )
        warm = await service.snapshot("thread")
        del warm
        try:
            for encoding in ("identity", "zstd", "gzip"):
                results.append(
                    await _measure(
                        f"GET_snapshot_{encoding}",
                        lambda encoding=encoding: _asgi_request(
                            app,
                            "/v1/threads/thread/snapshot",
                            encoding=encoding,
                        ),
                        rounds=args.rounds,
                    )
                )
            for encoding in ("identity", "zstd"):
                results.append(
                    await _measure(
                        f"GET_watch_initial_{encoding}",
                        lambda encoding=encoding: _asgi_request(
                            app,
                            "/v1/threads/thread/watch",
                            encoding=encoding,
                            stop_after_first_body=True,
                        ),
                        rounds=args.rounds,
                    )
                )
        finally:
            await service.aclose()
            journal.close()
            store.close()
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
    parser.add_argument("--rounds", type=_positive, default=3)
    parser.add_argument("--plain", action="store_true")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
