"""Offline TCP benchmark for the service adapter. Run once per process.

Use uv run --extra service python scripts/benchmark_service_sse.py.
The synthetic source excludes model and storage latency. The client runs in a
separate process so its response buffers do not contribute to the server RSS.
"""

import argparse
import asyncio
import gc
import hashlib
import json
import sys
from contextlib import asynccontextmanager
from http.client import HTTPConnection
from math import ceil
from statistics import median
from time import perf_counter_ns

import uvicorn
from benchmark_event_memory import _rss_bytes, positive

from msgflux._private.event_loop import new_event_loop
from msgflux.runtime.event_hub import EventHub
from msgflux.runtime.events import ExecutionEvent
from msgflux.runtime.service.http import ServiceHTTPConfig, create_service_app
from msgflux.runtime.service.local.runner import _service_socket

_ORIGIN = "http://localhost:3000"
_TOKEN = "offline-benchmark"  # noqa: S105 - synthetic loopback fixture
_HOST = "127.0.0.1"


class _EventSource:
    def __init__(self, events):
        self.events = tuple(
            ExecutionEvent(
                "message.delta",
                "2026-01-01T00:00:00+00:00",
                {"delta": str(i)},
                "run",
                ("agent:root",),
            )
            for i in range(events)
        )

    async def acquire_session(self, _thread_id):
        return self

    async def aclose(self):
        pass

    @asynccontextmanager
    async def watch(self, thread_id, *, event_buffer_limit, limit):
        del limit
        hub = EventHub()
        async with hub.watch(
            thread_id, event_buffer_limit=event_buffer_limit
        ) as watcher:
            for event in self.events:
                hub.publish(thread_id, event)
            # Detach the producer while allowing the observer to drain queued frames.
            await watcher.aclose()
            yield watcher


def _client(args):
    def p95(samples):
        return sorted(samples)[ceil(len(samples) * 0.95) - 1]

    digest = hashlib.sha256()
    first, total = [], []
    client = HTTPConnection(_HOST, args.port, timeout=10)
    try:
        for index in range(args.warmup + args.requests):
            started = perf_counter_ns()
            client.request(
                "GET",
                f"/v1/threads/t-{index}/watch",
                headers={"Authorization": f"Bearer {_TOKEN}", "Origin": _ORIGIN},
            )
            response = client.getresponse()
            if (
                response.status != 200
                or response.getheader("Access-Control-Allow-Origin") != _ORIGIN
            ):
                raise RuntimeError("Unexpected watch response or CORS headers")
            head = response.read(1)
            received = perf_counter_ns()
            body = head + response.read()
            finished = perf_counter_ns()
            if (
                not body.startswith(b"event: snapshot")
                or body.count(b"event: event") != args.events
            ):
                raise RuntimeError("Incomplete SSE response")
            digest.update(body)
            if index >= args.warmup:
                first.append((received - started) / 1e6)
                total.append((finished - started) / 1e6)
    finally:
        client.close()
    return {
        "first_byte_p95_ms": p95(first),
        "complete_p50_ms": median(total),
        "complete_p95_ms": p95(total),
        "sha256": digest.hexdigest(),
    }


async def _measure(args):
    app = create_service_app(
        _EventSource(args.events),
        token=_TOKEN,
        event_buffer_limit=args.events,
        http_config=ServiceHTTPConfig((_ORIGIN,)),
    )
    config = uvicorn.Config(
        app, http="h11", ws="none", access_log=False, log_level="error"
    )
    server = uvicorn.Server(config)
    with _service_socket() as listener:
        listener.bind((_HOST, 0))
        listener.listen()
        listener.setblocking(False)
        port = listener.getsockname()[1]
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("Server stopped during startup")
                await asyncio.sleep(0.01)
            gc.collect()
            initial = _rss_bytes()
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                __file__,
                *sys.argv[1:],
                "--port",
                str(port),
                stdout=asyncio.subprocess.PIPE,
            )
            output, _ = await proc.communicate()
            if proc.returncode:
                raise RuntimeError("SSE benchmark client failed")
            gc.collect()
            return {
                "loop": type(asyncio.get_running_loop()).__module__,
                "events": args.events,
                "warmup": args.warmup,
                "requests": args.requests,
                "initial_rss_bytes": initial,
                "final_rss_bytes": _rss_bytes(),
                **json.loads(output),
            }
        finally:
            server.should_exit = True
            await task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=positive, default=128)
    parser.add_argument("--warmup", type=positive, default=50)
    parser.add_argument("--requests", type=positive, default=500)
    parser.add_argument("--port", type=positive, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.port:
        result = _client(args)
    else:
        with asyncio.Runner(loop_factory=new_event_loop) as runner:
            result = runner.run(_measure(args))
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
