"""Measure HTTP admission with real Agents, a SQLite journal and a local reply."""

import argparse
import asyncio
import gc
import json
import sys
import tempfile
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from math import ceil
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import Mock

from _service_benchmark import HOST, TOKEN, serve
from benchmark_event_memory import _rss_bytes, positive

from msgflux._private.event_loop import new_event_loop
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.http import create_service_app
from msgflux.runtime.service.http.asgi import _MAX_BODY_BYTES
from msgflux.runtime.service.records import ServiceThread

if sys.platform == "linux":
    import resource

_PREFIX = b'{"request_id":"bench","prompt":"'
_SUFFIX = b'"}'


def _client(args):
    body = _PREFIX + b"x" * args.payload_bytes + _SUFFIX
    headers = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
    connections = [
        HTTPConnection(HOST, args.port, timeout=60) for _ in range(args.concurrency)
    ]

    def post(thread_id):
        conn = connections[int(thread_id) % args.concurrency]
        start = perf_counter_ns()
        conn.request("POST", f"/v1/threads/{thread_id}/prompt", body, headers)
        response = conn.getresponse()
        data = response.read()
        elapsed = (perf_counter_ns() - start) / 1e6
        if response.status != 202 or json.loads(data)["thread_id"] != thread_id:
            raise RuntimeError(f"Unexpected admission response ({response.status})")
        return elapsed

    try:
        with ThreadPoolExecutor(args.concurrency) as pool:
            for line in sys.stdin:
                samples = list(pool.map(post, json.loads(line)))
                sys.stdout.write(json.dumps(samples) + "\n")
                sys.stdout.flush()
    finally:
        for conn in connections:
            conn.close()


async def _reply(*_args, **_kwargs):
    # Avoid AsyncMock retaining the model inputs after session release.
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add("done")
    response.reasoning = None
    return response


async def _batch(service, proc, ids, *, ready):
    for thread_id in ids:
        service.store.bind_thread(ServiceThread(thread_id, "main"))
        if ready:
            lease = await service.acquire_session(thread_id)
            await lease.aclose()
    proc.stdin.write(json.dumps(ids).encode() + b"\n")
    await proc.stdin.drain()
    line = await proc.stdout.readline()
    if not line:
        raise RuntimeError("Prompt client stopped before finishing the batch")
    for thread_id in ids:
        receipt = await service.wait(thread_id, "bench")
        if receipt.status != "completed" or not await service.release_session(
            thread_id
        ):
            raise RuntimeError(f"Unsettled session for thread {thread_id}")
    return json.loads(line)


async def _run(service, args, memory):
    app = create_service_app(service, token=TOKEN)
    async with serve(app) as port:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            __file__,
            *sys.argv[1:],
            "--port",
            str(port),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        samples = []
        try:
            gc.collect()
            memory["initial_rss_bytes"] = _rss_bytes()
            if args.mode == "memory":
                tracemalloc.start()
            for batch in range(args.rounds):
                ids = [
                    str(batch * args.concurrency + i) for i in range(args.concurrency)
                ]
                samples.extend(
                    await _batch(service, proc, ids, ready=args.mode == "ready")
                )
            gc.collect()
            memory["final_rss_bytes"] = _rss_bytes()
            if args.mode == "memory":
                memory["final_python_bytes"], memory["peak_python_bytes"] = (
                    tracemalloc.get_traced_memory()
                )
        finally:
            if args.mode == "memory":
                tracemalloc.stop()
            proc.stdin.close()
            await proc.wait()
        if proc.returncode:
            raise RuntimeError("Prompt benchmark client failed")
    return samples


async def _measure(args, path):
    memory = {}
    barrier = asyncio.Barrier(args.concurrency)

    async def factory(thread):
        if args.mode == "memory" and thread.thread_id != "warmup":
            # Sample while every request is decoded and before any Agent is built.
            async with asyncio.timeout(30):
                if barrier.n_waiting == args.concurrency - 1:
                    memory["pending_rss_bytes"] = _rss_bytes()
                    memory["pending_python_bytes"] = tracemalloc.get_traced_memory()[0]
                await barrier.wait()
        agent = Agent(name="bench", model=Mock(model_type="chat_completion"))
        agent.generator.aforward = _reply
        return AgentSession(agent)

    store = SQLiteServiceStore(path)
    service = AgentService(store=store, cache_policy=None)
    try:
        service.register("main", factory)
        store.bind_thread(ServiceThread("warmup", "main"))
        await service.prompt("warmup", "hello", request_id="bench")
        if (await service.wait("warmup", "bench")).status != "completed":
            raise RuntimeError("Warm-up failed")
        await service.release_session("warmup")
        samples = sorted(await _run(service, args, memory))
    finally:
        await service.aclose()
        store.close()
    result = {
        "mode": args.mode,
        "loop": type(asyncio.get_running_loop()).__module__,
        "requests": len(samples),
        "concurrency": args.concurrency,
        "payload_bytes": args.payload_bytes,
        **memory,
    }
    if sys.platform == "linux":
        result["process_peak_rss_bytes"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
    if args.mode != "memory":
        for percentile in (50, 95, 99):
            result[f"admit_p{percentile}_ms"] = samples[
                ceil(len(samples) * percentile / 100) - 1
            ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-bytes", type=positive, default=4096)
    parser.add_argument("--concurrency", type=positive, default=4)
    parser.add_argument("--rounds", type=positive)
    parser.add_argument("--mode", choices=("cold", "ready", "memory"), default="cold")
    parser.add_argument("--port", type=positive, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if len(_PREFIX) + args.payload_bytes + len(_SUFFIX) > _MAX_BODY_BYTES:
        parser.error("The encoded prompt exceeds the service HTTP body limit")
    if args.mode == "memory" and args.rounds not in (1, None):
        parser.error("Memory mode measures a single batch in a fresh process")
    args.rounds = args.rounds or (1 if args.mode == "memory" else 25)
    if args.port:
        _client(args)
        return
    with (
        tempfile.TemporaryDirectory() as directory,
        asyncio.Runner(loop_factory=new_event_loop) as runner,
    ):
        result = runner.run(_measure(args, Path(directory) / "service.db"))
    sys.stdout.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
