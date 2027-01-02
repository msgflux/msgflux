from __future__ import annotations

import asyncio

import httpx2
import msgspec
import pytest

from msgflux.models.transport.http_transport import HTTPTransport
from msgflux.exceptions import ModelProviderHTTPError
from msgflux.models.model_credentials import (
    ModelCredentialResolver,
    ResolvedModelCredentials,
)


class _Credentials(ModelCredentialResolver):
    def __init__(self):
        self.calls = 0

    def resolve(self, owner):
        self.calls += 1
        return ResolvedModelCredentials(
            headers={"Authorization": f"Bearer token-{self.calls}"}
        )


class _AsyncCredentials(_Credentials):
    def resolve(self, owner):
        raise AssertionError("async requests must resolve credentials asynchronously")

    async def aresolve(self, owner):
        self.calls += 1
        return ResolvedModelCredentials(
            headers={"Authorization": f"Bearer async-token-{self.calls}"}
        )


class _BaseURLCredentials(_Credentials):
    def __init__(self, base_url):
        super().__init__()
        self.base_url = base_url

    def resolve(self, owner):
        self.calls += 1
        return ResolvedModelCredentials(
            headers={"Authorization": "Bearer fake-token"},
            base_url=self.base_url,
        )


class _Owner:
    provider = "test"
    model_id = "test-model"

    def __init__(self, credentials=None):
        self.credential_resolver = credentials or _Credentials()
        self.sampling_params = {"base_url": "https://api.example.com/v1"}
        self.abort_checks = 0

    def _raise_if_aborted(self):
        self.abort_checks += 1


class _LazyBody(httpx2.SyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, content):
        self.content = content
        self.closed = False

    def __iter__(self):
        yield self.content[:5]
        yield self.content[5:]

    async def __aiter__(self):
        for chunk in self:
            yield chunk

    def close(self):
        self.closed = True

    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("status", [200, 400, 503])
@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.asyncio
async def test_lazy_stream_http_errors_preserve_provider_error(
    asynchronous, status, structured
):
    content = (
        b'{"error":{"message":"Invalid model","code":"bad_model","param":"model"}}'
        if structured
        else b"upstream failed"
    )
    body = _LazyBody(content)
    responses = []

    def handler(request):
        response = httpx2.Response(
            status, stream=body, headers={"x-request-id": "req-test"}
        )
        responses.append(response)
        return response

    def iterate(response):
        assert not response.is_stream_consumed  # Success is never eagerly buffered.
        return response.iter_bytes()

    async def aiterate(response):
        assert not response.is_stream_consumed
        async for chunk in response.aiter_bytes():
            yield chunk

    async def invoke():
        if asynchronous:
            async with httpx2.AsyncClient(
                transport=httpx2.MockTransport(handler)
            ) as client:
                transport = HTTPTransport(async_client=client, max_retries=0)
                return b"".join(
                    [
                        chunk
                        async for chunk in transport.astream(
                            _Owner(), "/responses", iterate=aiterate
                        )
                    ]
                )
        with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
            transport = HTTPTransport(client=client, max_retries=0)
            return b"".join(transport.stream(_Owner(), "/responses", iterate=iterate))

    if status == 200:
        assert await invoke() == content
    else:
        with pytest.raises(ModelProviderHTTPError) as exc:
            await invoke()
        assert exc.value.status_code == status
        assert exc.value.request_id == "req-test"
        assert exc.value.description == (
            "Invalid model" if structured else responses[0].reason_phrase
        )
        assert exc.value.code == ("bad_model" if structured else None)
    assert body.closed and responses[0].is_closed


def test_http_transport_sends_json_with_request_time_credentials():
    captured = []

    def handler(request):
        captured.append(request)
        return httpx2.Response(200, json={"ok": True})

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    owner = _Owner()
    transport = HTTPTransport(client=client)

    response = transport.request(
        owner,
        "/embeddings",
        headers={"Content-Type": "application/json"},
        json={"model": "test-model", "input": "hello"},
    )

    assert response.json() == {"ok": True}
    assert captured[0].url == "https://api.example.com/v1/embeddings"
    assert captured[0].headers["authorization"] == "Bearer token-1"
    assert msgspec.json.decode(captured[0].content) == {
        "model": "test-model",
        "input": "hello",
    }
    assert owner.abort_checks >= 1
    transport.close()
    assert client.is_closed is False
    client.close()


def test_http_transport_supports_multipart_without_forcing_json_headers():
    captured = []

    def handler(request):
        captured.append(request)
        return httpx2.Response(200, json={"text": "hello"})

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPTransport(client=client)

    transport.request(
        _Owner(),
        "/audio/transcriptions",
        data={"model": "test-model"},
        files={"file": ("sample.wav", b"audio", "audio/wav")},
    )

    assert captured[0].headers["content-type"].startswith("multipart/form-data;")
    assert b"test-model" in captured[0].content
    assert b"audio" in captured[0].content
    client.close()


def test_http_transport_streams_binary_chunks():
    def handler(request):
        return httpx2.Response(200, content=b"abcdef")

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPTransport(client=client)

    chunks = list(
        transport.stream(
            _Owner(),
            "/audio/speech",
            json={"model": "test-model", "input": "hello"},
            iterate=lambda response: response.iter_bytes(chunk_size=3),
        )
    )

    assert chunks == [b"abc", b"def"]
    client.close()


@pytest.mark.asyncio
async def test_http_transport_supports_async_json_requests():
    captured = []

    async def handler(request):
        captured.append(request)
        return httpx2.Response(200, json={"data": []})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    credentials = _AsyncCredentials()
    owner = _Owner(credentials)
    transport = HTTPTransport(async_client=client)

    response = await transport.arequest(
        owner,
        "/embeddings",
        json={"model": "test-model", "input": ["hello"]},
    )

    assert response.json() == {"data": []}
    assert captured[0].headers["authorization"] == "Bearer async-token-1"
    assert credentials.calls == 1
    await transport.aclose()
    assert client.is_closed is False
    await client.aclose()


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("source", ["credential", "sampling"])
@pytest.mark.parametrize("base_url", ["", " \t"])
@pytest.mark.asyncio
async def test_empty_base_urls_fail_before_http_request(
    asynchronous, streaming, source, base_url
):
    captured = []

    def handler(request):
        captured.append(request)
        return httpx2.Response(200, json={})

    owner = _Owner(_BaseURLCredentials(base_url if source == "credential" else None))
    if source == "sampling":
        owner.sampling_params["base_url"] = base_url

    if asynchronous:
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler)
        ) as client:
            transport = HTTPTransport(async_client=client, max_retries=0)
            with pytest.raises(ValueError, match=rf"test {source} base_url.*empty"):
                if streaming:
                    async for _ in transport.astream(
                        owner,
                        "/stream",
                        iterate=lambda response: response.aiter_bytes(),
                    ):
                        pass
                else:
                    await transport.arequest(owner, "/request")
    else:
        with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
            transport = HTTPTransport(client=client, max_retries=0)
            with pytest.raises(ValueError, match=rf"test {source} base_url.*empty"):
                if streaming:
                    list(
                        transport.stream(
                            owner,
                            "/stream",
                            iterate=lambda response: response.iter_bytes(),
                        )
                    )
                else:
                    transport.request(owner, "/request")

    assert captured == []


@pytest.mark.parametrize(
    ("credential_url", "sampling_url", "expected"),
    [
        (None, None, "https://api.openai.com/v1/request"),
        (None, "https://custom.example/v1", "https://custom.example/v1/request"),
        (
            "https://resolved.example/v1",
            "https://custom.example/v1",
            "https://resolved.example/v1/request",
        ),
    ],
)
def test_http_transport_base_url_defaults_and_precedence(
    credential_url, sampling_url, expected
):
    owner = _Owner(_BaseURLCredentials(credential_url))
    owner.sampling_params["base_url"] = sampling_url

    assert (
        HTTPTransport._url(
            owner,
            "/request",
            owner.credential_resolver.resolve(owner),
        )
        == expected
    )


@pytest.mark.parametrize("source", ["credential", "sampling"])
@pytest.mark.parametrize("base_url", ["", " \t"])
def test_absolute_endpoint_does_not_use_base_url(source, base_url):
    owner = _Owner(_BaseURLCredentials(base_url if source == "credential" else None))
    if source == "sampling":
        owner.sampling_params["base_url"] = base_url

    endpoint = "https://explicit.example/v1/request"
    assert (
        HTTPTransport._url(owner, endpoint, owner.credential_resolver.resolve(owner))
        == endpoint
    )


def test_owned_async_client_is_recreated_for_a_new_event_loop():
    transport = HTTPTransport()
    clients = []

    async def capture_client():
        client = transport._get_async_client()
        clients.append(client)
        await client.aclose()

    asyncio.run(capture_client())
    asyncio.run(capture_client())

    assert clients[0] is not clients[1]
    asyncio.run(transport.aclose())
    assert transport._async_client is None


def test_stream_accepts_request_bound_credentials_without_resolving_again():
    captured = []

    def handler(request):
        captured.append(request)
        return httpx2.Response(200, content=b"stream body")

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    credentials = _Credentials()
    owner = _Owner(credentials)
    transport = HTTPTransport(client=client, max_retries=0)
    resolved = ResolvedModelCredentials(
        headers={"Authorization": "Bearer request-bound"}
    )
    try:
        chunks = list(
            transport.stream(
                owner,
                "/stream",
                credentials=resolved,
                iterate=lambda response: response.iter_bytes(),
            )
        )
        assert chunks == [b"stream body"]
        assert captured[0].headers["authorization"] == "Bearer request-bound"
        assert credentials.calls == 0
    finally:
        transport.close()
        client.close()


@pytest.mark.asyncio
async def test_astream_accepts_request_bound_credentials_without_resolving_again():
    captured = []

    async def handler(request):
        captured.append(request)
        return httpx2.Response(200, content=b"stream body")

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    credentials = _AsyncCredentials()
    owner = _Owner(credentials)
    transport = HTTPTransport(async_client=client, max_retries=0)
    resolved = ResolvedModelCredentials(
        headers={"Authorization": "Bearer request-bound"}
    )

    async def iterate(response):
        async for chunk in response.aiter_bytes():
            yield chunk

    try:
        chunks = [
            chunk
            async for chunk in transport.astream(
                owner,
                "/stream",
                credentials=resolved,
                iterate=iterate,
            )
        ]
        assert chunks == [b"stream body"]
        assert captured[0].headers["authorization"] == "Bearer request-bound"
        assert credentials.calls == 0
    finally:
        await transport.aclose()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["task", "signal", "read_error", "complete"])
async def test_buffered_stream_yields_to_cancellation_without_replay(stop):
    from msgflux.exceptions import AbortRequestedError
    from msgflux.models.transport.http_transport import _STREAM_BURST_LIMIT
    from msgflux.runtime import AbortSignal

    signal = AbortSignal()
    owner = _Owner(_AsyncCredentials())
    owner._raise_if_aborted = signal.raise_if_aborted
    body = _LazyBody(b"buffered")
    received = []
    total = _STREAM_BURST_LIMIT * 3

    async def buffered(_response):
        for i in range(total):
            yield i
        if stop == "read_error":
            raise httpx2.ReadError("after data")

    async def consume(transport):
        async for item in transport.astream(owner, "/responses", iterate=buffered):
            received.append(item)
            if item == 0:
                loop = asyncio.get_running_loop()
                if stop == "task":
                    loop.call_soon(asyncio.current_task().cancel)
                elif stop == "signal":
                    loop.call_soon(signal.abort)

    mock = httpx2.MockTransport(lambda _: httpx2.Response(200, stream=body))
    async with httpx2.AsyncClient(transport=mock) as client:
        transport = HTTPTransport(async_client=client, max_retries=2)
        task = asyncio.create_task(consume(transport))
        errors = {
            "task": asyncio.CancelledError,
            "signal": AbortRequestedError,
            "read_error": httpx2.ReadError,
        }
        if stop == "complete":
            await task
        else:
            with pytest.raises(errors[stop]):
                await task
        assert body.closed
    assert owner.credential_resolver.calls == 1
    expected = _STREAM_BURST_LIMIT if stop in ("signal", "task") else total
    assert received == list(range(expected))


@pytest.mark.asyncio
async def test_stream_burst_resets_after_natural_suspension():
    from msgflux.models.transport.http_transport import (
        _STREAM_BURST_LIMIT,
        _StreamBurst,
    )

    burst = _StreamBurst()
    for _ in range(_STREAM_BURST_LIMIT - 1):
        burst.record()
    await asyncio.sleep(0)
    assert burst.count == 0
