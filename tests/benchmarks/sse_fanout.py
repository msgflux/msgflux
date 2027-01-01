"""Benchmark one SSE event fanning out to many subscriptions."""

import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from msgflux.runtime.service import AgentService, CoalescePolicy, SQLiteServiceStore
from msgflux.runtime.service.sse import SSEEventSource
from tests.test_sse_event_source import _SSEServer, _send_sse_head


async def _heartbeat(done):
    gap = 0.0
    last = perf_counter()
    while not done.is_set():
        await asyncio.sleep(0.005)
        now = perf_counter()
        gap = max(gap, now - last)
        last = now
    return gap


async def _subscribe_all(service, listeners, coalesce):
    for i in range(listeners):
        await service.open_thread("bot", thread_id=f"t{i}")
    for i in range(listeners):
        await service.subscribe_thread(
            f"t{i}",
            server="feed",
            source="feed",
            event="notice",
            filters=None if coalesce else {"kind": "only"},
            coalesce=CoalescePolicy("merge", 300) if coalesce else None,
        )
    async with asyncio.timeout(60):
        while len(service._subscriptions.ready) < listeners:
            await asyncio.sleep(0.005)


async def _wait_for_cursors(store, listeners):
    async with asyncio.timeout(60):
        while True:
            saved = store._connection.execute(
                "SELECT COUNT(*) FROM service_subscriptions WHERE cursor='1'"
            ).fetchone()[0]
            if saved == listeners:
                return
            await asyncio.sleep(0.005)


async def _run(directory, server, release, listeners, coalesce):
    store = SQLiteServiceStore(directory / "journal.db")
    journal_mode = store._connection.execute("PRAGMA journal_mode").fetchone()[0]
    assert journal_mode.lower() == "wal", journal_mode
    service = AgentService(store=store)
    loaded = []

    def factory(_thread):
        loaded.append(True)
        raise AssertionError("The benchmark must not load an agent")

    commits = 0
    tracing = False
    done = asyncio.Event()
    beat = None

    def trace(statement):
        nonlocal commits
        if tracing and statement.strip().upper().startswith("COMMIT"):
            commits += 1

    try:
        service.register("bot", factory)
        service.register_event_source("feed", SSEEventSource(server.url))
        store._connection.set_trace_callback(trace)
        await service.start()
        await _subscribe_all(service, listeners, coalesce)
        assert len(server.requests) == 1

        beat = asyncio.create_task(_heartbeat(done))
        await asyncio.sleep(0)
        tracing = True
        started = perf_counter()
        release.set()
        await _wait_for_cursors(store, listeners)
        elapsed = perf_counter() - started
        tracing = False
        done.set()
        gap = await beat

        cursors = [row["cursor"] for row in store._subscriptions()]
        assert len(cursors) == listeners
        assert all(cursor == "1" for cursor in cursors)
        assert len(server.requests) == 1
        members = store._connection.execute(
            "SELECT COUNT(DISTINCT subscription_id) FROM service_event_members"
        ).fetchone()[0]
        assert members == (listeners if coalesce else 0)
        assert not loaded
        assert not service._sessions
        return {
            "listeners": listeners,
            "coalesced_subscriptions": members,
            "fanout_seconds": round(elapsed, 4),
            "event_loop_gap_seconds": round(gap, 4),
            "commits": commits,
            "connections": len(server.requests),
            "loaded_sessions": len(service._sessions),
            "cursors_saved": len(cursors),
        }
    finally:
        tracing = False
        store._connection.set_trace_callback(None)
        if beat is not None:
            done.set()
            beat.cancel()
            await asyncio.gather(beat, return_exceptions=True)
        await service.aclose()
        store.close()


async def benchmark(listeners: int, coalesce: bool = False):
    release = asyncio.Event()

    async def feed(reader, writer, _headers):
        await _send_sse_head(writer)
        await release.wait()
        writer.write(b'id: 1\nevent: notice\ndata: {"kind":"ignored"}\n\n')
        await writer.drain()
        await reader.read()

    with TemporaryDirectory() as directory:
        async with _SSEServer(feed) as server:
            return await _run(Path(directory), server, release, listeners, coalesce)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listeners", type=int, default=1000)
    parser.add_argument("--coalesce", action="store_true")
    args = parser.parse_args()
    if args.listeners <= 0:
        parser.error("--listeners must be positive")
    print(json.dumps(asyncio.run(benchmark(args.listeners, args.coalesce))))


if __name__ == "__main__":
    main()
