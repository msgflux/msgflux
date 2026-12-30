"""Snapshot encoding and large HTTP compression leave the event loop."""

import threading

import httpx2
import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from tests.service_asgi import asgi_client, watch_chunks
from tests.test_agent_service_http_integration import _agent, _response
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.http import create_service_app

TOKEN = "secret"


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
        await service.aclose()
        service.store.close()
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
        await service.aclose()
        service.store.close()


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
        await service.aclose()
        service.store.close()
