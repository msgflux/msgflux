"""Snapshot encoding and large HTTP compression leave the event loop."""

import asyncio
import threading

import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from tests.service_asgi import asgi_client, watch_chunks
from tests.test_agent_service_http_integration import _agent, _response
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.http import create_service_app

TOKEN = "secret"


async def _close_service(service):
    try:
        await service.aclose()
    finally:
        service.store.close()


async def _seeded_service(monkeypatch, history="history " * 10_000):
    import msgflux.runtime.service.http.app as app_module

    threads = []
    original = app_module.encode_snapshot

    def record_thread(snapshot):
        threads.append(threading.current_thread())
        return original(snapshot)

    monkeypatch.setattr(app_module, "encode_snapshot", record_thread)
    agent = _agent(
        lambda **_kwargs: _response("seeded"),
        name="http-offload",
    )
    service = AgentService(store=SQLiteServiceStore())
    service.register("main", lambda _thread: AgentSession(agent))
    try:
        thread = await service.open_thread("main")
        await service.prompt(thread.thread_id, history, request_id="seed")
        assert (await service.wait(thread.thread_id, "seed")).status == "completed"
        app = create_service_app(service, token=TOKEN)
        return service, app, thread, threads
    except BaseException:
        await _close_service(service)
        raise


@pytest.mark.asyncio
async def test_snapshot_route_and_watch_initial_encode_on_worker_thread(
    monkeypatch,
):
    service, app, thread, threads = await _seeded_service(monkeypatch)
    main_thread = threading.current_thread()
    try:
        async with asgi_client(app) as client:
            response = await client.get(
                f"/v1/threads/{thread.thread_id}/snapshot",
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            assert response.status_code == 200
        async with watch_chunks(app, thread.thread_id) as read:
            first = await read()
            assert b"event: snapshot" in first
        assert len(threads) == 2
        assert all(current is not main_thread for current in threads)
    finally:
        await _close_service(service)


@pytest.mark.asyncio
async def test_watch_streaming_snapshot_prepares_on_worker_and_releases(monkeypatch):
    import msgflux.runtime.service.http.app as app_module
    from msgflux.runtime.event_hub import ThreadWatcher

    service, app, thread, _threads = await _seeded_service(monkeypatch)
    main_thread = threading.current_thread()
    threads = []
    released = []
    original_release = ThreadWatcher.release_snapshot

    def record_release(self):
        released.append(self.thread_id)
        original_release(self)

    def stream(_snapshot):
        threads.append(threading.current_thread())

        def blocks():
            assert released == [thread.thread_id]
            yield b'{"streamed":'
            yield b"true}"

        return blocks()

    monkeypatch.setattr(ThreadWatcher, "release_snapshot", record_release)
    monkeypatch.setattr(app_module, "snapshot_block_iter", stream)
    try:
        async with watch_chunks(app, thread.thread_id) as read:
            assert await read() == b"event: snapshot\r\ndata: "
            assert (await read()) + (await read()) == b'{"streamed":true}'
            assert await read() == b"\r\n\r\n"
        assert len(threads) == 1
        assert threads[0] is not main_thread
        assert released == [thread.thread_id]
    finally:
        await _close_service(service)


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["zstd", "gzip"])
async def test_large_snapshot_compression_runs_on_worker_thread(monkeypatch, encoding):
    import msgflux.runtime.service.http.compression as compression_module

    calls = []
    original = compression_module.block_compressor

    def record_compressor(selected):
        compressor = original(selected)

        def tracked(body, more):
            calls.append((selected, len(body), threading.current_thread()))
            return compressor(body, more)

        return tracked

    monkeypatch.setattr(compression_module, "block_compressor", record_compressor)
    service, app, thread, _threads = await _seeded_service(monkeypatch)
    main_thread = threading.current_thread()
    try:
        async with asgi_client(app) as client:
            response = await client.get(
                f"/v1/threads/{thread.thread_id}/snapshot",
                headers={
                    "Authorization": f"Bearer {TOKEN}",
                    "Accept-Encoding": encoding,
                },
            )
            assert response.status_code == 200
            assert response.headers["content-encoding"] == encoding
        large_calls = [
            current
            for selected, length, current in calls
            if selected == encoding and length >= compression_module._OFFLOAD_BODY_BYTES
        ]
        assert large_calls
        assert all(current is not main_thread for current in large_calls)
    finally:
        await _close_service(service)


@pytest.mark.asyncio
async def test_snapshot_encode_joins_worker_on_cancellation(monkeypatch):
    import msgflux.runtime.service.http.app as app_module
    from msgflux.runtime.event_hub import ThreadSnapshot

    entered = threading.Event()
    release = threading.Event()

    def blocked(_snapshot):
        entered.set()
        assert release.wait(2)
        raise RuntimeError("late encoder failure")

    monkeypatch.setattr(app_module, "encode_snapshot", blocked)
    task = asyncio.create_task(
        app_module._encode_snapshot_off_loop(ThreadSnapshot("thread"))
    )
    while not entered.is_set():
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0.01)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_large_compression_joins_worker_on_cancellation(monkeypatch):
    import msgflux.runtime.service.http.compression as compression_module

    entered = threading.Event()
    release = threading.Event()
    original = compression_module.block_compressor

    def blocking_compressor(selected):
        compressor = original(selected)

        def slow(body, more):
            entered.set()
            assert release.wait(2)
            return compressor(body, more)

        return slow

    monkeypatch.setattr(compression_module, "block_compressor", blocking_compressor)

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send(
            {
                "type": "http.response.body",
                "body": b"x" * 100_000,
                "more_body": False,
            }
        )

    async def send(_message):
        pass

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"accept-encoding", b"gzip")],
    }
    middleware = compression_module.compression_middleware(inner)
    task = asyncio.create_task(middleware(scope, None, send))
    while not entered.is_set():
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0.01)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("encoding", ["gzip", "zstd"])
async def test_alternating_small_and_large_compression_matches_worker_bytes(
    encoding,
):
    from msgflux._private.http_compression import block_compressor
    from msgflux.runtime.service.http.compression import compression_middleware

    chunks = [
        (b"small-" * 20, True),
        (b"large-" * 20_000, True),
        (b"tail-" * 20, False),
    ]

    class Inner:
        async def __call__(self, scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            for body, more in chunks:
                await send(
                    {
                        "type": "http.response.body",
                        "body": body,
                        "more_body": more,
                    }
                )

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": [(b"accept-encoding", encoding.encode())],
    }
    middleware = compression_middleware(Inner())
    await middleware(scope, None, send)
    actual = b"".join(
        message.get("body", b"")
        for message in sent
        if message["type"] == "http.response.body"
    )
    compressor = block_compressor(encoding)
    expected = b"".join(compressor(body, more) for body, more in chunks)
    assert actual == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["stream", "fallback"])
async def test_watch_releases_snapshot_when_initial_encoding_fails(
    monkeypatch, failure
):
    import msgflux.runtime.service.http.app as app_module
    from msgflux.runtime.event_hub import ThreadWatcher
    from tests.service_asgi import scope_for

    released = []
    original_release = ThreadWatcher.release_snapshot

    def record_release(self):
        released.append(self.thread_id)
        original_release(self)

    monkeypatch.setattr(ThreadWatcher, "release_snapshot", record_release)
    service, app, thread, _threads = await _seeded_service(monkeypatch)

    def fail(_snapshot):
        raise RuntimeError("snapshot encode failed")

    if failure == "stream":
        monkeypatch.setattr(app_module, "snapshot_block_iter", fail)
    else:
        monkeypatch.setattr(app_module, "snapshot_block_iter", lambda _snapshot: None)
        monkeypatch.setattr(app_module, "encode_snapshot", fail)
    scope = scope_for(
        f"/v1/threads/{thread.thread_id}/watch",
        headers=[(b"authorization", f"Bearer {TOKEN}".encode())],
    )

    async def receive():
        await asyncio.Event().wait()

    async def send(_message):
        pass

    try:
        with pytest.raises(RuntimeError, match="snapshot encode failed"):
            await app(scope, receive, send)
        assert released == [thread.thread_id]
    finally:
        await _close_service(service)
