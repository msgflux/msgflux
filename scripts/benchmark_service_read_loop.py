"""Offline event-loop probe for AgentService read endpoints and journal contention."""

import argparse
import asyncio
import gc
import json
import sys
import tempfile
import threading
import time
from math import ceil
from pathlib import Path
from unittest.mock import Mock

from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.http import ServiceHTTPConfig, create_service_app
from msgflux.runtime.service.records import ServiceThread

TOKEN = "loop-lag-token"  # noqa: S105
_TICK_SECONDS = 0.001


class LoopLagProbe:
    """1ms timer heartbeat measuring how late the event loop wakes it."""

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

    @property
    def wall_ms(self):
        return (time.perf_counter() - self.started) * 1000.0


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


async def _measure(label, func, *, rounds=3):
    for _ in range(1):
        result = await func()
        del result
    gc.collect()
    all_delays = []
    round_maxes = []
    walls = []
    for _ in range(rounds):
        gc.collect()
        probe = LoopLagProbe()
        probe.start()
        try:
            result = await func()
            # Let an already-due timer record a synchronous block.
            await asyncio.sleep(0.0005)
            del result
        finally:
            delays = probe.stop()
            all_delays.extend(delays)
            round_maxes.append(max(delays, default=0.0))
            walls.append(probe.wall_ms)
    return {
        "label": label,
        "rounds": rounds,
        "round_max_p50_ms": round(_percentile(round_maxes, 50), 3),
        "wall_p50_ms": round(_percentile(walls, 50), 3),
        **_lag_stats(all_delays),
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
                content_index = turn_index * 2 + offset
                text = (
                    ("prompt" if role == "user" else "answer")
                    + f" {content_index}:"
                    + "x" * content_bytes
                )
                items.append(
                    {
                        "type": "message",
                        "role": role,
                        "item_id": f"m{content_index}",
                        "content": [
                            {"type": "text", "text": text},
                            {"type": "text", "text": f"part{content_index}"},
                        ],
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


def _asgi_headers():
    return [
        (b"host", b"localhost"),
        (b"authorization", f"Bearer {TOKEN}".encode()),
        (b"accept-encoding", b"identity"),
    ]


async def _asgi_get(app, path):
    sent = []
    answered = False

    async def receive():
        nonlocal answered
        if not answered:
            answered = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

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
        "headers": _asgi_headers(),
        "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8000),
    }
    await app(scope, receive, send)
    return b"".join(
        message.get("body", b"")
        for message in sent
        if message["type"] == "http.response.body"
    )


async def _reply(*_args, **_kwargs):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add("done")
    return response


def _seed(root, args):
    store = SQLiteCheckpointStore(root / "checkpoints.db", synchronous="NORMAL")
    items = _make_items(args.items, args.content_bytes, nested=not args.plain)
    store.commit_state(
        "bench",
        "thread",
        "run",
        {"status": "completed", "messages": {"items": items}},
    )
    for index in range(args.extra_runs):
        store.commit_state(
            "bench",
            "thread",
            f"extra-{index}",
            {"status": "completed", "messages": {"items": []}},
        )
    journal = SQLiteServiceStore(root / "journal.db")
    journal.bind_thread(ServiceThread("thread", "main"))
    record = journal.admit(
        "thread", "req", "hello", "bench", check_account=False, run_id="run"
    )
    receipt = journal._claim_receipt(record, "owner")
    if receipt is None:
        raise RuntimeError("failed to claim seeded receipt")
    journal.finish(receipt, "owner", "completed")
    for index in range(args.extra_threads):
        journal.bind_thread(ServiceThread(f"extra-thread-{index}", "main"))
    return store, journal


async def _measure_lock_endpoint(store, app, args):
    writer_items = _make_items(
        args.lock_items, args.content_bytes, nested=not args.plain
    )
    writer_error = []
    done = threading.Event()

    def writer():
        try:
            store.commit_state(
                "bench",
                "thread",
                "writer-run",
                {"status": "running", "messages": {"items": writer_items}},
            )
        except BaseException as error:  # pragma: no cover - benchmark guard
            writer_error.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    deadline = time.monotonic() + 2.0
    saw_locked = False
    while time.monotonic() < deadline and not done.is_set():
        if store._lock.acquire(blocking=False):
            store._lock.release()
            await asyncio.sleep(0.0005)
        else:
            saw_locked = True
            break
    if not saw_locked:
        done.wait()
        if writer_error:
            raise writer_error[0]
        raise RuntimeError("checkpoint writer finished before lock contention")
    probe = LoopLagProbe()
    probe.start()
    try:
        started = time.perf_counter()
        body = await _asgi_get(app, "/v1/threads/thread/runs/run/result")
        elapsed = (time.perf_counter() - started) * 1000.0
        await asyncio.sleep(0.001)
    finally:
        delays = probe.stop()
        done.wait()
    if writer_error:
        raise writer_error[0]
    return {
        "label": "run_result_while_writer_holds_checkpoint_lock",
        "wall_ms": round(elapsed, 3),
        "body_bytes": len(body),
        **_lag_stats(delays),
    }


async def _run(args):
    results = [await _idle_baseline()]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        store, journal = _seed(root, args)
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
            token=TOKEN,
            http_config=ServiceHTTPConfig(compression=True),
        )
        lease = await service.acquire_session("thread")
        await lease.aclose()
        try:
            endpoints = [
                ("/v1/threads/thread/status", "status"),
                ("/v1/threads/thread/reasoning-effort", "reasoning_effort"),
                ("/v1/threads/thread/result", "thread_result"),
                ("/v1/threads/thread/runs/run/result", "run_result"),
                ("/v1/threads/thread/runs/run/inspection", "inspect_run"),
                ("/v1/threads/thread/runs/run/activity", "run_activity"),
                ("/v1/threads/thread/runs/run/tool-calls", "run_tool_calls"),
                ("/v1/threads/thread/runs", "list_runs"),
                ("/v1/threads", "list_threads"),
                ("/v1/health", "health"),
            ]
            for path, label in endpoints:
                results.append(
                    await _measure(
                        f"GET_{label}",
                        lambda path=path: _asgi_get(app, path),
                        rounds=args.rounds,
                    )
                )
            if args.lock:
                results.append(await _measure_lock_endpoint(store, app, args))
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
    parser.add_argument("--extra-runs", type=int, default=200)
    parser.add_argument("--extra-threads", type=int, default=500)
    parser.add_argument("--lock-items", type=_positive, default=2000)
    parser.add_argument("--rounds", type=_positive, default=3)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--lock", action="store_true")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
