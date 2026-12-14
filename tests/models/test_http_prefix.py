"""Reuse only verified, scope-local compressed history."""

import asyncio
import zlib
from concurrent.futures import ThreadPoolExecutor

import httpx2
import pytest

from msgflux.models import _http_prefix as prefixes
from msgflux.models.http_transport import HTTPTransport
from msgflux.runtime.context import execution_context
from tests.models.test_http_compression import _ANTHROPIC, _OPENAI, _options, _zstd


@pytest.fixture
def cache(monkeypatch):
    value = prefixes.PrefixCache()
    monkeypatch.setattr(prefixes, "_cache", value)
    monkeypatch.delenv("MSGFLUX_REQUEST_PREFIX_CACHE", raising=False)
    monkeypatch.delenv("MSGFLUX_REQUEST_COMPRESSION", raising=False)
    yield value
    if value.timer:
        value.timer.cancel()


@pytest.fixture(params=["openai", "anthropic"])
def request_options(request):
    provider = request.param
    if provider == "openai":
        _zstd()
    text = " ".join(map(str, range(65000)))
    return _options(
        {"messages": [{"role": "user", "content": text}]},
        provider,
        _OPENAI if provider == "openai" else _ANTHROPIC,
    )


def check(options, headers, frame):
    if options["provider"] == "openai":
        decoder = _zstd().ZstdDecompressor()
    else:
        decoder = zlib.decompressobj(31)
    assert int(headers["Content-Length"]) == len(frame)
    expected = httpx2.Request("POST", options["url"], json=options["json"]).content
    assert decoder.decompress(frame) == expected
    assert decoder.eof and not decoder.unused_data


def send(transport, options):
    result = transport._request_kwargs(**options)
    check(options, result["headers"], b"".join(result["content"]))


def test_append_edit_and_large_tail(cache, request_options):
    transport = HTTPTransport()
    history = request_options["json"]["messages"]
    with execution_context(thread_id="a"):
        send(transport, request_options)
        (key,) = cache.entries
        prefix = cache.get(key)
        history.append({"role": "assistant", "content": "a🌍\n" * 500})
        send(transport, request_options)
        assert cache.get(key) is prefix
        history[0]["content"] = "Z" + history[0]["content"][1:]
        send(transport, request_options)
        edited = cache.get(key)
        assert edited is not prefix
        history.append({"content": "a" * 40000})
        send(transport, request_options)
        assert cache.get(key) is not edited
        history.pop()
        send(transport, request_options)
        assert cache.get(key).digest == edited.digest


def test_partition_and_disable(cache, request_options, monkeypatch):
    transport = HTTPTransport()
    send(transport, request_options)
    assert not cache.entries
    with execution_context(thread_id="one"):
        monkeypatch.setenv("MSGFLUX_REQUEST_PREFIX_CACHE", "0")
        send(transport, request_options)
        assert not cache.entries
        monkeypatch.delenv("MSGFLUX_REQUEST_PREFIX_CACHE")
        send(transport, request_options)
        send(HTTPTransport(), request_options)
    with execution_context(thread_id="two"):
        send(transport, request_options)
    with execution_context(thread_id="one", namespace="other"):
        send(transport, request_options)
    assert len(cache.entries) == 4


def test_weighted_recency_and_deadline(cache, monkeypatch):
    clock = 0
    monkeypatch.setattr(prefixes, "monotonic", lambda: clock)
    cache.budget = 100
    entry = prefixes.Prefix(b"", 0, (), None, 50)
    cache.put("a", entry)
    timer = cache.timer
    clock = 60
    cache.put("b", entry)
    clock = 240
    cache.put("a", cache.get("a"))
    cache.put("c", entry)
    assert cache.timer is timer
    assert cache.used == 100 and cache.get("b") is None
    clock = 300
    assert cache.get("a") is entry
    clock = 540
    assert cache.get("a") is None and cache.used == 0


def test_idle_sweep_without_new_request(cache):
    cache.ttl = 0.03
    cache.put("a", prefixes.Prefix(b"", 0, (), None, 50))
    timer = cache.timer
    if timer:
        timer.join(timeout=2)
    assert not cache.entries and cache.used == 0


def test_oversized_candidate_uses_normal_upload(cache, request_options, monkeypatch):
    monkeypatch.setattr(prefixes, "_MAX_PREFIX", 1024)
    with execution_context(thread_id="a"):
        send(HTTPTransport(), request_options)
    assert cache.used == 0


@pytest.mark.asyncio
async def test_async_snapshot_and_cancel(cache, request_options):
    transport = HTTPTransport()
    with execution_context(thread_id="a"):
        task = asyncio.create_task(transport._arequest_kwargs(**request_options))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not cache.entries
        send(transport, request_options)
        history = request_options["json"]["messages"]
        saved = list(history)
        asyncio.get_running_loop().call_soon(history.clear)
        result = await transport._arequest_kwargs(**request_options)
        assert not history
        history.extend(saved)
        for _ in range(2):
            frame = b"".join([part async for part in result["content"]])
            check(request_options, result["headers"], frame)


def test_concurrent_suffixes(cache, request_options):
    transport = HTTPTransport()
    with execution_context(thread_id="shared"):
        send(transport, request_options)

    def worker(i):
        history = [*request_options["json"]["messages"], {"content": str(i)}]
        with execution_context(thread_id="shared"):
            send(transport, request_options | {"json": {"messages": history}})

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(12)))
    assert len(cache.entries) == 1
