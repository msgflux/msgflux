"""Request encoding on the built-in transport, independent of response SSE."""

import asyncio
import gzip
import sys

import httpx2
import pytest

from msgflux.exceptions import AbortRequestedError
from msgflux.models.transport import http_compression as compression
from msgflux.models.transport.http_transport import HTTPTransport
from msgflux.runtime.abort import AbortSignal
from msgflux.runtime.context import execution_context
from tests.models.test_http_transport import _BaseURLCredentials, _Owner

_OPENAI = "https://api.openai.com/v1/responses"
_ANTHROPIC = "https://api.anthropic.com/v1/messages"


@pytest.fixture(autouse=True)
def _enable(monkeypatch):
    monkeypatch.delenv("MSGFLUX_REQUEST_COMPRESSION", raising=False)


@pytest.fixture(scope="module")
def payload():
    return {"messages": [{"role": "user", "content": " ".join(map(str, range(65000)))}]}


def _zstd():
    return pytest.importorskip(
        "compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd"
    )


def _options(payload, provider="openai", url=_OPENAI, **extra):
    return {
        "provider": provider,
        "url": url,
        "headers": {},
        "json": payload,
        "data": None,
        "files": None,
    } | extra


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_native_post_retries_with_exact_frame_and_rotating_credentials(
    monkeypatch, payload, provider, asynchronous, streaming
):
    owner = _Owner()
    owner.provider = provider
    if provider == "openai":
        url, encoding, decode = _OPENAI, "zstd", _zstd().decompress
        payload = {"input": payload["messages"]}
    else:
        url, encoding, decode = _ANTHROPIC, "gzip", gzip.decompress
    base, endpoint = url.rsplit("/", 1)
    owner.sampling_params["base_url"] = base
    expected = httpx2.Request("POST", url, json=payload).content
    frames = []

    def reply(request):
        body = request.content
        assert str(request.url) == url
        assert request.headers["Content-Encoding"] == encoding
        assert request.headers["Content-Type"] == "application/json"
        assert request.headers["Content-Length"] == str(len(body))
        assert "transfer-encoding" not in request.headers
        assert len(body) < len(expected)
        assert decode(body) == expected
        frames.append(body)
        assert request.headers["authorization"] == f"Bearer token-{len(frames)}"
        if len(frames) == 1:
            return httpx2.Response(503, headers={"retry-after": "0"})
        return httpx2.Response(200, content=b"ok")

    transport = HTTPTransport(max_retries=1)
    sink = httpx2.MockTransport(reply)
    if asynchronous:
        async with httpx2.AsyncClient(transport=sink) as client:
            monkeypatch.setattr(transport, "_get_async_client", lambda: client)
            if streaming:
                events = transport.astream(
                    owner, endpoint, json=payload, iterate=lambda r: r.aiter_lines()
                )
                assert [line async for line in events] == ["ok"]
            else:
                assert (
                    await transport.arequest(owner, endpoint, json=payload)
                ).content == b"ok"
    else:
        with httpx2.Client(transport=sink) as client:
            monkeypatch.setattr(transport, "_get_client", lambda: client)
            if streaming:
                events = transport.stream(
                    owner, endpoint, json=payload, iterate=lambda r: r.iter_lines()
                )
                assert list(events) == ["ok"]
            else:
                assert transport.request(owner, endpoint, json=payload).content == b"ok"
    assert len(frames) == 2 and frames[0] == frames[1]


@pytest.mark.parametrize(
    ("provider", "url"), [("anthropic", _ANTHROPIC), ("openai", _OPENAI)]
)
@pytest.mark.asyncio
async def test_large_replay_has_bounded_cache_and_immutable_snapshot(
    monkeypatch, provider, url, payload
):
    decode = gzip.decompress if provider == "anthropic" else _zstd().decompress
    monkeypatch.setattr(compression, "_REPLAY_BYTES", 1)
    data = {"messages": list(payload["messages"])}
    expected = httpx2.Request("POST", url, json=data).content
    asyncio.get_running_loop().call_soon(data["messages"].clear)
    options = await HTTPTransport()._arequest_kwargs(**_options(data, provider, url))
    assert not data["messages"]
    stream = options["content"]
    assert stream.body.cached is None
    for _ in range(2):
        chunks = [c async for c in stream]
        assert len(chunks) > 1
        assert sum(map(len, chunks)) == int(options["headers"]["Content-Length"])
        assert decode(b"".join(chunks)) == expected


@pytest.mark.parametrize(
    "extra",
    [
        {"url": "https://api.openai.com/v1/chat/completions"},
        {"url": "https://api.openai.com.example.com/v1/responses"},
        {"url": "https://chatgpt.com/backend-api/codex/responses"},
        {"provider": "other"},
        {"provider": "anthropic", "url": "https://gateway.example/v1/messages"},
        {"method": "GET"},
        {"headers": {"CONTENT-TYPE": "application/custom+json"}},
    ],
)
def test_unsupported_route_or_content_type_keeps_identity(payload, extra):
    options = HTTPTransport()._request_kwargs(**_options(payload, **extra))
    assert "Content-Encoding" not in options["headers"]
    assert (
        b"".join(options["content"])
        == httpx2.Request("POST", _OPENAI, json=payload).content
    )


def test_credential_redirect_never_compresses_a_gateway_request(monkeypatch, payload):
    owner = _Owner(_BaseURLCredentials("https://gateway.example/v1"))
    owner.provider = "openai"
    owner.sampling_params["base_url"] = "https://api.openai.com/v1"
    transport = HTTPTransport()

    def reply(request):
        assert request.url.host == "gateway.example"
        assert "content-encoding" not in request.headers
        return httpx2.Response(200)

    with httpx2.Client(transport=httpx2.MockTransport(reply)) as client:
        monkeypatch.setattr(transport, "_get_client", lambda: client)
        transport.request(owner, "/responses", json=payload)


def test_disabled_or_missing_codec_keeps_existing_body(monkeypatch, payload):
    def missing():
        raise ImportError

    monkeypatch.setattr(compression, "zstd_module", missing)
    options = HTTPTransport()._request_kwargs(**_options(payload))
    assert "Content-Encoding" not in options["headers"]
    monkeypatch.setenv("MSGFLUX_REQUEST_COMPRESSION", "0")
    options = HTTPTransport()._request_kwargs(
        **_options(payload, "anthropic", _ANTHROPIC)
    )
    assert "Content-Encoding" not in options["headers"]


@pytest.mark.parametrize("ratio_limit", [True, False])
def test_openai_limits_use_identity_before_sending(payload, monkeypatch, ratio_limit):
    _zstd()
    if ratio_limit:
        payload = {"input": [{"content": "x" * 500_000}]}
    else:
        monkeypatch.setattr(compression, "_OPENAI_MAX_BYTES", 300_000)
    options = HTTPTransport()._request_kwargs(**_options(payload))
    assert "Content-Encoding" not in options["headers"]
    expected = httpx2.Request("POST", _OPENAI, json=payload).content
    assert options["headers"]["Content-Length"] == str(len(expected))
    assert b"".join(options["content"]) == expected


@pytest.mark.asyncio
async def test_compression_is_cancellable_during_measurement(payload):
    options = _options(payload, "anthropic", _ANTHROPIC)
    signal = AbortSignal()
    with execution_context(abort_signal=signal):
        asyncio.get_running_loop().call_soon(signal.abort)
        with pytest.raises(AbortRequestedError):
            await HTTPTransport()._arequest_kwargs(**options)
    task = asyncio.create_task(HTTPTransport()._arequest_kwargs(**options))
    await asyncio.sleep(0)
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_provider_defaults_target_the_native_compressed_endpoint(
    monkeypatch, provider, payload
):
    from msgflux.models.providers.anthropic import AnthropicChatCompletion
    from msgflux.models.providers.openai import OpenAIChatCompletion

    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "test-key")
    monkeypatch.delenv(f"{provider.upper()}_BASE_URL", raising=False)
    if provider == "openai":
        _zstd()
        model = OpenAIChatCompletion(model_id="gpt-5")
        transport = model.chat_transport.http
        url, encoding = _OPENAI, "zstd"
    else:
        model = AnthropicChatCompletion(model_id="claude-haiku-4-5")
        transport = model.http_transport
        url, encoding = _ANTHROPIC, "gzip"

    def reply(request):
        assert str(request.url) == url
        assert request.headers["content-encoding"] == encoding
        return httpx2.Response(200)

    try:
        with httpx2.Client(transport=httpx2.MockTransport(reply)) as client:
            monkeypatch.setattr(transport, "_get_client", lambda: client)
            transport.request(model, model.api_adapter.endpoint, json=payload)
    finally:
        model.close()


def test_native_framing_and_custom_clients_take_precedence(payload):
    options = _options(payload, "anthropic", _ANTHROPIC)
    custom = HTTPTransport(client=object())
    assert custom._request_kwargs(**options)["json"] is payload
    for key, value in (
        ("CONTENT-ENCODING", "identity"),
        ("Content-Length", "123"),
        ("Transfer-Encoding", "chunked"),
    ):
        headers = {key: value}
        result = HTTPTransport()._request_kwargs(**(options | {"headers": headers}))
        assert result == {"json": payload, "headers": headers}
    small = {"messages": [{"content": "short"}]}
    result = HTTPTransport()._request_kwargs(**(options | {"json": small}))
    assert result == {"json": small, "headers": {}}
