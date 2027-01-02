"""Reuse only verified, scope-local compressed history."""

import asyncio
import hashlib
import zlib
from concurrent.futures import ThreadPoolExecutor
from weakref import ref

import httpx2
import msgspec
import pytest

from msgflux._private import history_copy
from msgflux._private.history_copy import remember_history_text, request_history
from msgflux.chat_messages import ChatMessages
from msgflux.exceptions import AbortRequestedError
from msgflux.models.transport import http_json as _http_json
from msgflux.models.transport import http_prefix as prefixes
from msgflux.models.transport.http_transport import HTTPTransport
from msgflux.runtime.abort import AbortSignal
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


@pytest.mark.parametrize("request_options", ["openai"], indirect=True)
def test_zstd_prefix_flushes_each_input_block(cache, request_options):
    transport = HTTPTransport()
    with execution_context(thread_id="zstd-block"):
        send(transport, request_options)
        (key,) = cache.entries
        prefix = cache.get(key)
        decoder = _zstd().ZstdDecompressor()
        lengths = [len(decoder.decompress(block)) for block in prefix.blocks]
        assert sum(lengths) == prefix.length
        assert max(lengths) <= _http_json._BLOCK_BYTES
        assert not decoder.eof
        request_options["json"]["messages"].append(
            {"role": "assistant", "content": "tail"}
        )
        send(transport, request_options)
        assert cache.get(key) is prefix


def test_gzip_prefix_has_no_pending_block(cache, monkeypatch):
    monkeypatch.setattr(prefixes, "_gzip_accelerator", lambda: None)
    options = _options(
        {"messages": [{"role": "user", "content": "history " * 50000}]},
        "anthropic",
        _ANTHROPIC,
    )
    transport = HTTPTransport()
    with execution_context(thread_id="gzip-block"):
        send(transport, options)
        (key,) = cache.entries
        prefix = cache.get(key)
        assert prefix.state.copy().flush(zlib.Z_BLOCK) == b""
        options["json"]["messages"].append({"role": "assistant", "content": "tail"})
        send(transport, options)
        assert cache.get(key) is prefix


def test_accelerated_gzip_reuses_one_member(cache):
    pytest.importorskip("isal.isal_zlib")
    history = [{"role": "user", "content": "history 🌍 " * 50000}]
    options = _options({"messages": history}, "anthropic", _ANTHROPIC)
    transport = HTTPTransport()
    with execution_context(thread_id="accelerated"):
        send(transport, options)
        (key,) = cache.entries
        prefix = cache.get(key)
        assert isinstance(prefix.state, prefixes._GzipBoundary)
        history.append({"role": "assistant", "content": "short tail"})
        send(transport, options)
        assert cache.get(key) is prefix
        history[0]["content"] = "edited 🌍 " * 50000
        send(transport, options)
        assert cache.get(key) is not prefix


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
    entry = prefixes.Prefix(b"", 0, (), None, 50, 0)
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
    cache.put("a", prefixes.Prefix(b"", 0, (), None, 50, 0))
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


def test_hit_skips_json_escaping_for_unchanged_text(
    cache, request_options, monkeypatch
):
    transport = HTTPTransport()
    history = request_options["json"]["messages"]
    with execution_context(thread_id="skip"):
        send(transport, request_options)

        def unexpected_escape(text):
            pytest.fail("attempted to serialize the unchanged long string")

        monkeypatch.setattr(_http_json, "_quoted_parts", unexpected_escape)
        direct = _http_json._json_blocks
        if direct is not None:

            def check_replay(parts, limit):
                assert all(type(part) is bytes for part in parts)
                return direct(parts, limit)

            monkeypatch.setattr(_http_json, "_json_blocks", check_replay)
        history.append({"content": "short new message"})
        send(transport, request_options)


def test_unicode_prefix_edits_and_chunk_boundaries(cache, request_options):
    transport = HTTPTransport()
    history = request_options["json"]["messages"]
    text = "🌐" * prefixes._HASH_CHARS
    history.append({"content": text + "á\n" + text})
    with execution_context(thread_id="unicode"):
        send(transport, request_options)
        (key,) = cache.entries
        first = cache.get(key)
        history.append({"content": "a new suffix"})
        send(transport, request_options)
        assert cache.get(key) is first
        history[1]["content"] = text + "é\n" + text
        send(transport, request_options)
        assert cache.get(key) is not first


def test_fingerprint_distinguishes_boundaries_and_types():
    def digest(parts):
        iterator = prefixes._fingerprint(parts)
        with pytest.raises(StopIteration) as end:
            next(iterator)
        return end.value.value

    text = "x" * (prefixes._HASH_CHARS + 1)
    cases = [
        ("ab", "c"),
        ("a", "bc"),
        (b"ab", "c"),
        ("ab", b"c"),
        (text,),
        (text.encode(),),
        (text[:-1], "x"),
        ("á",),
        ("á".encode(),),
    ]
    assert len({digest(parts) for parts in cases}) == len(cases)


def test_oversized_append_skips_validation(cache, request_options, monkeypatch):
    transport = HTTPTransport()
    with execution_context(thread_id="large"):
        send(transport, request_options)
        (key,) = cache.entries
        request_options["json"]["messages"].append(
            {"content": "x" * (prefixes._MAX_SUFFIX + 1)}
        )
        source = _http_json.prepare_json(request_options["json"])

        def fail(parts):
            pytest.fail("oversized suffix should bypass prefix hashing")

        monkeypatch.setattr(prefixes, "_fingerprint", fail)
        assert not list(prefixes._resume(source, cache.get(key)))


@pytest.mark.asyncio
async def test_abort_during_cached_prefix_validation(cache, request_options):
    signal = AbortSignal()
    transport = HTTPTransport()
    with execution_context(thread_id="abort", abort_signal=signal):
        send(transport, request_options)
        asyncio.get_running_loop().call_soon(signal.abort)
        with pytest.raises(AbortRequestedError):
            await transport._arequest_kwargs(**request_options)


def test_owned_text_is_verified_by_identity(cache, request_options):
    transport = HTTPTransport()
    messages = ChatMessages(request_options["json"]["messages"])
    history = request_options["json"]["messages"]
    text = history[0]["content"]
    extra = "instruction" * 200
    history.insert(0, {"role": "system", "content": extra})
    with execution_context(thread_id="owned"), request_history(messages):
        send(transport, request_options)
        (key,) = cache.entries
        first = cache.get(key)
        slots = first.text.resolve()
        assert any(part is text for part in slots)
        assert all(part is not extra for part in slots)
        history.append({"role": "assistant", "content": "tail"})
        send(transport, request_options)
        assert cache.get(key) is first
        history[0]["content"] = "changed" * 200
        send(transport, request_options)
        second = cache.get(key)
        assert second is not first
        history[1]["content"] = "t" + text[1:]
        send(transport, request_options)
        assert cache.get(key) is not second


@pytest.mark.parametrize("count", [1, 63, 64])
def test_owned_text_partial_matches_and_guard_fallback(count, monkeypatch):
    texts = tuple(f"text-{i}" for i in range(count))
    external = texts[0].encode().decode()
    assert external is not texts[0]
    history = ChatMessages([{"role": "user", "content": text} for text in texts])
    parts = (*texts, texts[0], external, b"metadata")
    for guard in (history_copy._identity_mask, None, lambda *_: None):
        monkeypatch.setattr(history_copy, "_identity_mask", guard)
        with request_history(history):
            with pytest.raises(StopIteration) as done:
                next(remember_history_text(parts, inline_budget=1024))
            key = done.value.value
            assert key.inline_size is None
            slots = key.resolve()
            assert all(
                slot is part for slot, part in zip(slots[:-2], parts[:-2], strict=True)
            )
            assert slots[-2:] == (None, None)


@pytest.mark.parametrize("expose", [False, True])
def test_owned_text_scan_rechecks_owner_after_yield(expose):
    text = "nested" * 200
    items = [{"role": "user", "content": str(i)} for i in range(128)]
    items.append({"role": "user", "content": [{"type": "text", "text": text}]})
    messages = ChatMessages(items)
    with request_history(messages):
        scan = remember_history_text((text,))
        next(scan)
        if expose:
            messages[0]["content"] = "changed"
        with pytest.raises(StopIteration) as result:
            next(scan)
        key = result.value.value
        if expose:
            assert key is None
        else:
            assert key.resolve()[0] is text


def test_exposure_and_collection_release_owned_text(cache, request_options):
    transport = HTTPTransport()
    messages = ChatMessages(request_options["json"]["messages"])
    with execution_context(thread_id="owned"), request_history(messages):
        send(transport, request_options)
        (key,) = cache.entries
        prefix = cache.get(key)
        assert prefix.text.resolve() is not None
        messages[0]["content"] = "changed"
        assert prefix.text.resolve() is None
        send(transport, request_options)
        assert cache.get(key).text is None

    messages = ChatMessages(request_options["json"]["messages"])
    with execution_context(thread_id="other"), request_history(messages):
        send(transport, request_options)
        prefix = next(reversed(cache.entries.values()))[1]
        assert prefix.text.resolve() is not None
        owner = ref(messages)
        del messages
        assert owner() is None
        assert prefix.text.resolve() is None


def test_eviction_drops_slots_while_owner_lives(cache, request_options, monkeypatch):
    messages = ChatMessages(request_options["json"]["messages"])
    with execution_context(thread_id="owned"), request_history(messages):
        send(HTTPTransport(), request_options)
    assert len(messages._prefix.text) == 1
    (key,) = cache.entries
    monkeypatch.setattr(prefixes, "monotonic", lambda: float("inf"))
    assert cache.get(key) is None
    assert not messages._prefix.text


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("asynchronous", [True, False])
@pytest.mark.asyncio
async def test_provider_dispatch_keeps_owned_text(
    cache, request_options, monkeypatch, asynchronous, streaming
):
    from msgflux.models.providers.anthropic import AnthropicChatCompletion
    from msgflux.models.providers.openai import OpenAIChatCompletion

    provider = request_options["provider"]
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", "test-key")
    monkeypatch.delenv(f"{provider.upper()}_BASE_URL", raising=False)
    if provider == "openai":
        model = OpenAIChatCompletion(model_id="gpt-5")
        transport = model.chat_transport.http
    else:
        model = AnthropicChatCompletion(model_id="claude-haiku-4-5", prompt_cache=True)
        transport = model.http_transport
    history = ChatMessages(request_options["json"]["messages"])

    if provider == "anthropic":
        history.add_reasoning(
            provider="anthropic",
            provider_state={"type": "thinking", "thinking": "plan", "signature": "sig"},
        )
        history.add_assistant("answer")

    class RequestSentError(Exception):
        pass

    def reply(request):
        assert request.headers["Content-Encoding"] in ("gzip", "zstd")
        raise RequestSentError

    try:
        with (
            execution_context(thread_id="owned"),
            httpx2.Client(transport=httpx2.MockTransport(reply)) as sync,
        ):
            async with httpx2.AsyncClient(
                transport=httpx2.MockTransport(reply)
            ) as client:
                monkeypatch.setattr(transport, "_get_client", lambda: sync)
                monkeypatch.setattr(transport, "_get_async_client", lambda: client)
                for turn in range(2):
                    if streaming:
                        result = (
                            await model.acall(history, stream=True)
                            if asynchronous
                            else model(history, stream=True)
                        )
                        assert isinstance(result.error, RequestSentError)
                    elif asynchronous:
                        with pytest.raises(RequestSentError):
                            await model.acall(history)
                    else:
                        with pytest.raises(RequestSentError):
                            model(history)
                    (key,) = cache.entries
                    if not turn:
                        first = cache.get(key)
                        assert first.text.resolve() is not None
                        history.append({"role": "assistant", "content": "new"})
                    else:
                        assert cache.get(key) is first
    finally:
        model.close()
        await model.aclose()


def test_native_tool_result_reuses_prefix_and_rechecks_signature(cache):
    transport = HTTPTransport()
    thinking = {"type": "thinking", "thinking": "plan", "signature": "sig-1"}
    result = {"type": "tool_result", "tool_use_id": "a", "content": "ação🌍\n" * 50_000}
    messages = [
        {"role": "assistant", "content": [thinking]},
        {"role": "user", "content": [result]},
    ]
    options = _options(
        {"messages": messages, "cache_control": {"type": "ephemeral"}},
        "anthropic",
        _ANTHROPIC,
    )
    with execution_context(thread_id="native"):
        send(transport, options)
        (key,) = cache.entries
        first = cache.get(key)
        messages.append({"role": "assistant", "content": "next"})
        send(transport, options)
        assert cache.get(key) is first
        thinking["signature"] = "sig-2"
        send(transport, options)
        assert cache.get(key) is not first


@pytest.mark.parametrize("tail", [1, 255, 256, prefixes._HASH_CHARS])
def test_fingerprint_matches_msgpack_chunks(tail, monkeypatch):
    size = prefixes._HASH_CHARS
    text = "a" * (size + tail)
    binary = text.encode()
    parts = (text, binary, "á", "short", b"short")
    chunks = (binary[:size], binary[size:])
    values = (
        len(text),
        *chunks,
        ~len(binary),
        *chunks,
        1,
        "á".encode(),
        "short",
        b"short",
    )
    expected = hashlib.sha256(b"".join(map(msgspec.msgpack.encode, values))).digest()
    for reader in (prefixes._ascii_buffer, None):
        monkeypatch.setattr(prefixes, "_ascii_buffer", reader)
        iterator = prefixes._fingerprint(parts)
        with pytest.raises(StopIteration) as result:
            while True:
                next(iterator)
        assert result.value.value == expected


@pytest.mark.parametrize("limit", ["bytes", "parts", "cache"])
def test_exact_owned_prefix_checks_inline_edits(
    cache, request_options, monkeypatch, limit
):
    transport = HTTPTransport()
    history = request_options["json"]["messages"]
    messages = ChatMessages(history)
    with execution_context(thread_id="owned"), request_history(messages):
        send(transport, request_options)
        (key,) = cache.entries
        first = cache.get(key)
        assert first.digest is None
        assert 0 < first.text.inline_size <= prefixes._MAX_INLINE_BYTES
        history.append({"role": "assistant", "content": "tail"})
        send(transport, request_options)
        assert cache.get(key) is first
        history[0]["role"] = "tool"
        send(transport, request_options)
        edited = cache.get(key)
        assert edited is not first
        assert first.text.resolve() is None
        if limit == "cache":
            cache.budget = cache.used
        else:
            monkeypatch.setattr(prefixes, "_MAX_INLINE_" + limit.upper(), 1)
        history[0]["role"] = "user"
        send(transport, request_options)
        fallback = cache.get(key)
        assert fallback.digest is not None
        assert fallback.text.inline_size is None
        assert fallback.weight + first.text.inline_size == first.weight
