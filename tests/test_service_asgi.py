"""Native ASGI request boundaries, middleware ordering and ownership."""

import weakref
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from msgflux.runtime.service.http import ServiceHTTPConfig, create_service_app
from msgflux.runtime.service.http import asgi
from tests.service_asgi import asgi_client, scope_for

_AUTH = (b"authorization", b"Bearer secret")


async def _request(app, headers, chunks):
    scope = scope_for("/v1/threads", "POST", headers)
    receive = AsyncMock(side_effect=chunks)
    send = AsyncMock()
    await app(scope, receive, send)
    return [call.args[0] for call in send.await_args_list], receive


@pytest.mark.asyncio
async def test_auth_precedes_body_and_encoding_negotiation():
    service = Mock()
    app = create_service_app(service, token="secret")
    for headers in [[], [_AUTH, _AUTH], [(b"accept-encoding", b"*;q=0")]]:
        messages, receive = await _request(app, headers, [])
        assert messages[0]["status"] == 401
        receive.assert_not_awaited()
    service.open_thread.assert_not_called()


@pytest.mark.asyncio
async def test_declared_and_streamed_body_limits_and_disconnect(monkeypatch):
    monkeypatch.setattr(asgi, "_MAX_BODY_BYTES", 8)
    service = Mock()
    app = create_service_app(service, token="secret")
    messages, receive = await _request(app, [_AUTH, (b"content-length", b"9")], [])
    assert messages[0]["status"] == 413
    receive.assert_not_awaited()
    start = {"type": "http.request", "body": b"{   ", "more_body": True}
    messages, _ = await _request(
        app, [_AUTH], [start, {"type": "http.request", "body": b"    }"}]
    )
    assert messages[0]["status"] == 413
    messages, _ = await _request(app, [_AUTH], [start, {"type": "http.disconnect"}])
    assert not messages
    service.open_thread.assert_not_called()
    service.open_thread = AsyncMock(side_effect=KeyError())
    messages, _ = await _request(
        app, [_AUTH], [start, {"type": "http.request", "body": b"   }"}]
    )
    assert messages[0]["status"] == 404
    service.open_thread.assert_awaited_once()


@pytest.mark.asyncio
async def test_fragmented_prompt_releases_body_before_session_load(monkeypatch):
    buffers = []

    class TrackedBody(bytearray):
        def __init__(self):
            super().__init__()
            buffers.append(weakref.ref(self))

    monkeypatch.setattr(asgi, "bytearray", TrackedBody, raising=False)
    observed = []

    async def prompt(thread_id, text, **kwargs):
        observed.append((thread_id, text, kwargs["request_id"], buffers[0]() is None))
        raise KeyError(thread_id)

    app = create_service_app(Mock(prompt=prompt), token="secret")
    scope = scope_for("/v1/threads/t/prompt", "POST", [_AUTH])
    receive = AsyncMock(
        side_effect=[
            {"type": "http.request", "body": b'{"prompt":"hel', "more_body": True},
            {"type": "http.request", "body": b'lo","request_id":"r"}'},
        ]
    )
    send = AsyncMock()
    await app(scope, receive, send)
    assert observed == [("t", "hello", "r", True)]
    assert send.await_args_list[0].args[0]["status"] == 404


@pytest.mark.asyncio
async def test_single_chunk_is_borrowed_from_middleware():
    body = bytearray(b'{"thread_id":"t"}')
    service = Mock(open_thread=AsyncMock(side_effect=KeyError()))
    messages, _ = await _request(
        create_service_app(service, token="secret"),
        [_AUTH],
        [{"type": "http.request", "body": body}],
    )
    assert messages[0]["status"] == 404
    assert body == b'{"thread_id":"t"}'


@pytest.mark.asyncio
async def test_mount_and_external_middleware_with_combined_vary():
    app = create_service_app(
        Mock(), token="secret", http_config=ServiceHTTPConfig(("https://ui.test",))
    )
    seen = []

    async def mounted(scope, receive, send):
        seen.append(scope["path"])
        await app({**scope, "root_path": "/api"}, receive, send)

    headers = {"Authorization": "Bearer secret", "Origin": "https://ui.test"}
    async with asgi_client(mounted) as client:
        result = await client.post("/api/v1/health", headers=headers)
        assert result.status_code == 405
        assert result.headers["allow"] == "GET"
        assert set(result.headers["vary"].split(", ")) == {"Origin", "Accept-Encoding"}
        result = await client.get(
            "/api/v1/threads/t/watch?limit=1&limit=2", headers=headers
        )
        assert result.status_code == 422
    assert seen == ["/api/v1/health", "/api/v1/threads/t/watch"]


@pytest.mark.asyncio
async def test_lifespan_reports_cleanup_failure_and_redacts_errors():
    service = Mock(
        start=AsyncMock(), aclose=AsyncMock(side_effect=RuntimeError("private"))
    )
    app = create_service_app(service, token="secret", close_service=True)
    receive = AsyncMock(
        side_effect=[{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]
    )
    send = AsyncMock()
    with pytest.raises(RuntimeError, match="private"):
        await app({"type": "lifespan"}, receive, send)
    assert send.await_args.args[0]["type"] == "lifespan.shutdown.failed"
    assert "private" not in str(send.await_args)
    service.aclose.assert_awaited_once()
