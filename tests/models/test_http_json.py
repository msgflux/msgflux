import asyncio

import httpx2
import pytest

from msgflux.exceptions import AbortRequestedError
from msgflux.models._http_json import AsyncJSONBody, prepare_json
from msgflux.models.http_transport import HTTPTransport
from msgflux.runtime.abort import AbortSignal
from msgflux.runtime.context import execution_context
from tests.models.test_http_transport import _Owner


def _payload():
    return {"messages": [{"role": "user", "content": "abc" * 100_000}]}


@pytest.mark.parametrize("field", ["input", "messages"])
def test_body_matches_httpx_and_detaches_mutable_containers(field):
    text = "".join(map(chr, range(128))) + 'João\n😄中"\\'
    part = {"type": "input_text", "text": text * 3000}
    payload = {
        field: [{"content": [part]}, {"output": text * 5}],
        "temperature": 1e-7,
        "nested": [1e20, -0.0, True, False, None, 2**100, {"á": "ç"}],
        "key" * 300: ["a" * 300] * 500,
    }
    expected = httpx2.Request("POST", "https://example.org", json=payload)
    body = prepare_json(payload)
    assert body is not None
    part["text"] = "edited"
    payload["nested"].clear()
    payload.clear()
    request = httpx2.Request(
        "POST",
        "https://example.org",
        content=body,
        headers={"Content-Type": "application/json", "Content-Length": str(body.size)},
    )
    assert request.headers == expected.headers
    assert all(0 < len(chunk) <= 65536 for chunk in request.stream)
    assert request.read() == expected.content
    assert b"".join(body) == expected.content
    assert "João" not in repr(body)


@pytest.mark.parametrize(
    "invalid", [float("nan"), float("inf"), "\ud800", object(), (1,), {1: 2}]
)
def test_non_native_or_invalid_body_stays_with_httpx(invalid):
    assert prepare_json({**_payload(), "other": invalid}) is None


def test_decline_cycles_and_short_items():
    payload = _payload()
    payload["cycle"] = payload
    assert prepare_json(payload) is None
    assert prepare_json({"input": [{"content": "x" * 80}] * 5000}) is None
    assert prepare_json({"messages": [{"content": "small"}]}) is None


@pytest.mark.asyncio
async def test_keep_custom_clients_multipart_and_explicit_framing():
    payload = _payload()
    kwargs = {"headers": {}, "json": payload, "data": None, "files": None}
    custom = HTTPTransport(client=object(), async_client=object())
    assert custom._request_kwargs(**kwargs)["json"] is payload
    assert (await custom._arequest_kwargs(**kwargs))["json"] is payload
    for extra in (
        {"files": {}},
        {"data": {}},
        {"headers": {"CONTENT-Length": "12"}},
        {"headers": {"Transfer-Encoding": "chunked"}},
        {"headers": {"content-encoding": "gzip"}},
    ):
        assert HTTPTransport()._request_kwargs(**(kwargs | extra))["json"] is payload


def test_abort_between_blocks():
    body = prepare_json(_payload())
    signal = AbortSignal()
    with execution_context(abort_signal=signal):
        blocks = iter(body)
        assert next(blocks)
        signal.abort()
        with pytest.raises(AbortRequestedError):
            next(blocks)
    assert sum(map(len, body)) == body.size


@pytest.mark.asyncio
async def test_async_upload_can_be_cancelled_and_replayed():
    body = prepare_json(_payload())
    stream = AsyncJSONBody(body)
    seen = []

    async def consume():
        async for block in stream:
            seen.append(block)
            asyncio.get_running_loop().call_soon(task.cancel)

    task = asyncio.create_task(consume())
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(seen) == 1
    assert b"".join([part async for part in stream]) == b"".join(body)


class _RetrySink(httpx2.BaseTransport, httpx2.AsyncBaseTransport):
    def __init__(self, expected):
        self.expected = expected
        self.calls = 0

    def _reply(self, request, blocks):
        self.calls += 1
        assert len(blocks) > 1
        assert b"".join(blocks) == self.expected
        assert request.headers["authorization"] == f"Bearer token-{self.calls}"
        assert request.headers["content-type"] == "application/custom+json"
        assert request.headers["content-length"] == str(len(self.expected))
        assert "transfer-encoding" not in request.headers
        if self.calls == 1:
            return httpx2.Response(503, headers={"retry-after": "0"})
        return httpx2.Response(200, content=b"data: ok\n\n")

    def handle_request(self, request):
        return self._reply(request, list(request.stream))

    async def handle_async_request(self, request):
        return self._reply(request, [chunk async for chunk in request.stream])


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.asyncio
async def test_transport_sends_complete_body_on_retry(
    monkeypatch, asynchronous, streaming
):
    payload = _payload()
    sink = _RetrySink(
        httpx2.Request("POST", "https://example.org", json=payload).content
    )
    transport = HTTPTransport(max_retries=1)
    headers = {"Content-Type": "application/custom+json"}
    args = (_Owner(), "/responses")
    kwargs = {"json": payload, "headers": headers}
    if asynchronous:
        async with httpx2.AsyncClient(transport=sink) as client:
            monkeypatch.setattr(transport, "_get_async_client", lambda: client)
            if streaming:
                events = transport.astream(
                    *args, **kwargs, iterate=lambda r: r.aiter_lines()
                )
                assert [line async for line in events] == ["data: ok", ""]
            else:
                response = await transport.arequest(*args, **kwargs)
                assert await response.request.aread() == sink.expected
    else:
        with httpx2.Client(transport=sink) as client:
            monkeypatch.setattr(transport, "_get_client", lambda: client)
            if streaming:
                events = transport.stream(
                    *args, **kwargs, iterate=lambda r: r.iter_lines()
                )
                assert list(events) == ["data: ok", ""]
            else:
                response = transport.request(*args, **kwargs)
                assert response.request.read() == sink.expected
    assert sink.calls == 2
    assert headers == {"Content-Type": "application/custom+json"}


@pytest.mark.asyncio
async def test_async_length_yields_only_after_snapshot_and_honors_abort():
    payload = {"input": [{"output": "x" * 2_000_000}]}
    body = prepare_json(payload)
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    asyncio.get_running_loop().call_soon(payload["input"].clear)
    assert await body.asize() == len(expected)
    assert not payload["input"]
    assert b"".join(body) == expected
    signal = AbortSignal()
    with execution_context(abort_signal=signal):
        asyncio.get_running_loop().call_soon(signal.abort)
        with pytest.raises(AbortRequestedError):
            await body.asize()


@pytest.mark.parametrize(
    "first",
    [
        {"type": "function_call_output", "output": "ação😄" * 60_000},
        {"role": "tool", "content": "abc" * 100_000},
        {"content": [{"type": "input_text", "text": "a" * 300_000}]},
    ],
)
def test_large_old_item_survives_many_short_followups(first):
    payload = {"input": [first] + [{"content": "ok"} for _ in range(300)]}
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    body = prepare_json(payload)
    assert body is not None
    first.clear()
    assert body.size == len(expected)
    assert b"".join(body) == expected


def test_many_small_text_parts_do_not_trigger_a_second_snapshot():
    part = {"text": "x" * 100}
    assert prepare_json({"input": [{"content": [part] * 5000}]}) is None


def test_detect_large_history_across_mixed_items_and_text_parts():
    text = "ã" * (128 * 1024)
    parts = [None, {}, {"text": 1}, {"text": text[:-1]}, {"text": "small"}]
    short = [{"content": [{"text": "ok"}]}] * 750
    items = [*short, {"content": None, "output": text}, {"content": parts}, *short]
    payload = {"input": items}
    assert prepare_json(payload) is None
    parts[3]["text"] = text
    body = prepare_json(payload)
    assert body is not None
    assert (
        b"".join(body)
        == httpx2.Request("POST", "https://example.org", json=payload).content
    )


@pytest.mark.parametrize("role", ["user", "assistant", "system", "developer", "other"])
def test_snapshot_preserves_message_order_and_nested_text(role):
    text = 'ação\n😄"\\' * 50_000
    block = {"type": "text", "text": text}
    history = [
        {"role": role, "content": [block]},
        {"type": "message", "role": role, "content": text},
        {
            "type": "message",
            "role": role,
            "content": [
                {"type": "input_text", "text": text},
                {"type": "output_text", "text": text},
            ],
        },
        {"role": role, "content": "ok"},
        {"content": "reordered", "role": role},
        {"role": role, "type": "message", "content": text},
        {"type": "custom", "role": role, "content": text},
        {"role": role, "content": text, "phase": "commentary"},
    ]
    payload = {"input": history}
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    body = prepare_json(payload)
    assert any(part is text for part in body.parts)
    block.clear()
    history.clear()
    assert b"".join(body) == expected


def test_snapshot_inline_tools_preserve_escaping_and_long_values():
    control = "".join(map(chr, range(128)))
    large = "x" * 512
    tool = {
        "type": "function_call",
        "call_id": "a",
        "name": control,
        "arguments": '{"x":"a"}',
    }
    payload = _payload()
    payload["messages"].extend(
        [
            tool,
            {"type": "function_call_output", "call_id": "a", "output": "ok"},
            {"role": "tool", "tool_call_id": "a", "content": "result"},
            {"data": "a" * 511},
            {"data": large},
            {"data": "á"},
            {large: "key"},
            {str(i): control for i in range(9)},
            {},
        ]
    )
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    body = prepare_json(payload)
    tool.clear()
    assert sum(part is large for part in body.parts) == 2
    assert b"".join(body) == expected


def test_snapshot_does_not_bypass_depth_or_native_type_checks(monkeypatch):
    from msgflux.models import _http_json

    class CustomString(str):
        pass

    for item in (
        {CustomString("role"): "user", "content": "hello"},
        {"type": "message", "role": CustomString("user"), "content": "hello"},
        {"type": "text", "text": CustomString("hello")},
        {"id": "x", "name": CustomString("lookup")},
        {"role": "user", "content": float("nan")},
    ):
        assert prepare_json({**_payload(), "other": item}) is None
    monkeypatch.setattr(_http_json, "_MAX_DEPTH", 3)
    for item in ({"role": "assistant", "content": "x"}, {"name": "lookup"}):
        assert prepare_json({**_payload(), "other": [[item]]}) is None


def test_many_inline_tool_objects_across_upload_blocks():
    payload = _payload()
    payload["messages"].extend(
        {
            "type": "function_call",
            "call_id": str(i),
            "name": "f",
            "arguments": "\0" * 511,
        }
        for i in range(100)
    )
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    body = prepare_json(payload)
    assert all(0 < len(block) <= 65536 for block in body)
    assert b"".join(body) == expected


def test_top_level_tools_fast_path_preserves_wire_bytes_and_float_spelling(
    monkeypatch,
):
    from msgflux.models import _http_json as http

    if http._native_eligible is None:
        pytest.skip("Native JSON eligibility helper unavailable")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "ação😄\n" * 40,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "minLength": 0},
                        "limit": {"type": "integer", "maximum": 10},
                        "threshold": {"type": "number", "minimum": 1e-7},
                        "scale": {"type": "number", "maximum": 1e20},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "second",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    payload = {**_payload(), "tools": tools}
    payload["messages"].extend({"role": "user", "content": "tail"} for _ in range(200))
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    calls = []
    original = http._encode_tools_list

    def record(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(http, "_encode_tools_list", record)
    body = prepare_json(payload)
    assert body is not None
    assert len(calls) == 1
    assert b"".join(body) == expected
    assert body.size == len(expected)


def test_top_level_tools_fast_path_matches_builder_fallback(monkeypatch):
    from msgflux.models import _http_json as http

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "ação😄" * 20,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "threshold": {"minimum": 1e-7},
                        "scale": {"maximum": 1e20},
                    },
                },
            },
        }
    ]
    payload = {
        **_payload(),
        "messages": [
            {"role": "user", "content": "x" * 300_000},
            *({"role": "user", "content": "tail"} for _ in range(200)),
        ],
        "tools": tools,
    }
    fast = prepare_json(payload)
    assert fast is not None
    expected = b"".join(fast)
    with monkeypatch.context() as fallback:
        fallback.setattr(http, "_native_eligible", None)
        plain = prepare_json(payload)
    assert plain is not None
    assert b"".join(plain) == expected
    assert (
        expected == httpx2.Request("POST", "https://example.org", json=payload).content
    )

    with monkeypatch.context() as declined:
        declined.setattr(http, "_encode_tools_list", lambda _value: None)
        slow = prepare_json(payload)
    assert slow is not None
    assert b"".join(slow) == expected


def test_top_level_tools_fast_path_depth_matches_general_builder(monkeypatch):
    from msgflux.models import _http_json as http

    if http._native_eligible is None:
        pytest.skip("Native JSON eligibility helper unavailable")

    def nested(depth):
        value = {"type": "object"}
        for _ in range(depth):
            value = {"x": value}
        return value

    accepted = False
    rejected = False
    for depth in range(58, 62):
        payload = {
            **_payload(),
            "messages": [{"role": "user", "content": "x" * 300_000}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "deep", "parameters": nested(depth)},
                }
            ],
        }
        fast = prepare_json(payload)
        with monkeypatch.context() as fallback:
            fallback.setattr(http, "_native_eligible", None)
            plain = prepare_json(payload)
        assert (fast is None) == (plain is None), depth
        if fast is None:
            rejected = True
        else:
            accepted = True
            assert b"".join(fast) == b"".join(plain)
            assert (
                b"".join(fast)
                == httpx2.Request("POST", "https://example.org", json=payload).content
            )
    assert accepted and rejected


def test_top_level_large_tools_fast_path_blocks_and_snapshot_detachment(monkeypatch):
    from msgflux.models import _http_json as http

    if http._native_eligible is None:
        pytest.skip("Native JSON eligibility helper unavailable")
    tools = [
        {
            "type": "function",
            "function": {
                "name": f"tool_{index}",
                "description": "d" * 200,
                "parameters": {
                    "type": "object",
                    "properties": {
                        f"field_{field}": {
                            "type": "string",
                            "description": "x" * 120,
                        }
                        for field in range(20)
                    },
                },
            },
        }
        for index in range(100)
    ]
    payload = {
        **_payload(),
        "messages": [
            {"role": "user", "content": "x" * 300_000},
            *({"role": "user", "content": "tail"} for _ in range(200)),
        ],
        "tools": tools,
    }
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    calls = []
    original = http._encode_tools_list

    def record(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(http, "_encode_tools_list", record)
    body = prepare_json(payload)
    assert body is not None and len(calls) == 1
    assert calls[0] is tools
    tools[0]["function"]["parameters"]["properties"]["field_0"]["type"] = "integer"
    payload["messages"].clear()
    assert b"".join(body) == expected
    assert body.size == len(expected)
    assert all(0 < len(block) <= http._BLOCK_BYTES for block in body)


@pytest.mark.parametrize(
    "invalid",
    [
        (1, 2),
        b"binary",
        float("nan"),
        "\ud800",
        object(),
        [
            {"type": "object", "properties": {"x": {"minimum": 1e-7}}},
            (1, 2),
        ],
    ],
)
def test_top_level_tools_fast_path_declines_non_plain_values(invalid, monkeypatch):
    from msgflux.models import _http_json as http

    if http._native_eligible is None:
        pytest.skip("Native JSON eligibility helper unavailable")
    calls = []
    original = http._encode_tools_list

    def record(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(http, "_encode_tools_list", record)
    payload = {
        **_payload(),
        "tools": [
            {
                "type": "function",
                "function": {"name": "tool", "parameters": invalid},
            }
        ],
    }
    assert prepare_json(payload) is None
    if invalid == "\ud800":
        assert len(calls) == 1
    else:
        assert calls == []


@pytest.mark.parametrize(
    ("kind", "field"),
    [
        ("tool_result", "content"),
        ("thinking", "thinking"),
        ("thinking", "signature"),
        ("redacted_thinking", "data"),
    ],
)
def test_native_block_strings_contribute_to_shared_threshold(kind, field):
    text = "á" * (128 * 1024)
    block = {"type": kind, field: text[:-1]}
    payload = {"messages": [{"content": [block]}, {"content": text}]}
    assert prepare_json(payload) is None
    block[field] = text
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    body = prepare_json(payload)
    assert body is not None
    block.clear()
    assert sum(part is text for part in body.parts) == 2
    assert b"".join(body) == expected


def test_native_block_scan_is_bounded_and_skips_unrelated_data():
    text = "x" * 300_000
    parts = [{"type": "image", "data": text}, {"type": [], "content": text}]
    tool = {"type": "tool_result", "content": parts}
    payload = {"messages": [{"content": [tool]}]}
    parts.append({"type": "tool_result", "content": text})
    assert prepare_json(payload) is None
    parts.append({"type": "text", "text": text})
    body = prepare_json(payload)
    assert body is not None
    assert (
        b"".join(body)
        == httpx2.Request("POST", "https://example.org", json=payload).content
    )


@pytest.mark.asyncio
async def test_native_body_size_matches_fallback_without_encoding(monkeypatch):
    from msgflux.models import _http_json as http

    if http._json_string_size is None:
        pytest.skip("Native JSON string sizing unavailable")
    text = ('Olá😀\n\\"\x00' * http._SLICE_CHARS) + "end"
    body = http.JSONBody((b"[", text, b",", "", b"]"))
    expected = len(b"".join(body))
    with monkeypatch.context() as fallback:
        fallback.setattr(http, "_json_string_size", None)
        assert body.size == await body.asize() == expected

    def unexpected_encoding(part):
        pytest.fail("measurement serialized a string")

    monkeypatch.setattr(http, "_quoted_parts", unexpected_encoding)
    assert body.size == await body.asize() == expected


@pytest.mark.asyncio
async def test_body_size_reports_invalid_unicode():
    from msgflux.models import _http_json as http

    body = http.JSONBody(("a" * http._SLICE_CHARS + "\ud800",))
    with pytest.raises(UnicodeEncodeError):
        _ = body.size
    with pytest.raises(UnicodeEncodeError):
        await body.asize()


def test_ascii_escape_preserves_upload_blocks_and_unicode_fallback(monkeypatch):
    from msgflux.models import _http_json as http

    if http._escape_ascii is None:
        pytest.skip("Native ASCII escaping unavailable")
    monkeypatch.setattr(http, "_json_blocks", None)
    native = http._escape_ascii
    width = http._SLICE_CHARS
    text = ("a" * (width - 1) + '\\"\x00\n') * 8
    unicode_text = "á" + text
    body = http.JSONBody((b"[", text, b",", unicode_text, b"]"))
    with monkeypatch.context() as fallback:
        fallback.setattr(http, "_escape_ascii", None)
        expected = list(body)
    ranges = []

    def observe(value, start, stop):
        assert value is text
        ranges.append((start, stop))
        return native(value, start, stop)

    monkeypatch.setattr(http, "_escape_ascii", observe)
    assert list(body) == expected
    assert ranges == [
        (start, min(start + width, len(text))) for start in range(0, len(text), width)
    ]
    assert list(body) == expected
    assert sum(map(len, expected)) == body.size


@pytest.mark.asyncio
async def test_direct_blocks_match_replayed_fallback_and_split_escapes(monkeypatch):
    from msgflux.models import _http_json as http

    if http._json_blocks is None:
        pytest.skip("Native JSON block iterator unavailable")
    width = http._BLOCK_BYTES
    text = "a" * (width - 3) + "\x00" + '\\"' * width
    body = http.JSONBody((b"[", text, b",", "á😀", b"]"))
    with monkeypatch.context() as fallback:
        fallback.setattr(http, "_json_blocks", None)
        expected = list(body)
    assert expected[0].endswith(b"\\")
    assert len(b"".join(expected)) == await body.asize()

    def unexpected_encoding(part):
        pytest.fail("direct emission should bypass the fragment encoder")

    monkeypatch.setattr(http, "_quoted_parts", unexpected_encoding)
    assert list(body) == expected
    assert [block async for block in AsyncJSONBody(body)] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [2, 5, 2048])
async def test_paged_utf8_upload_replays_exact_blocks(monkeypatch, limit):
    from msgflux.models import _http_json as http

    if not http._UTF8_BLOCKS:
        pytest.skip("Native UTF-8 blocks unavailable")
    native = http._json_blocks
    width = http._BLOCK_BYTES
    parts = (b"x" * width, b"", "🌍", b"[", "á" * 40, b"]") + (
        b",",
        '中"\\\n' * 12,
    ) * (limit + 2)
    body = http.JSONBody(parts)
    expected = list(native(parts, width))
    calls = []

    def bounded(page, block_size):
        assert len(page) <= limit
        calls.append(len(page))
        return native(page, block_size)

    monkeypatch.setattr(http, "_MAX_DIRECT_PARTS", limit)
    monkeypatch.setattr(http, "_json_blocks", bounded)
    stream = iter(body)
    assert next(stream) == expected[0]
    assert calls == [limit]
    assert list(stream) == expected[1:]
    assert len(calls) > 1
    assert await body.asize() == sum(map(len, expected))
    assert [block async for block in AsyncJSONBody(body)] == expected
    assert list(http.JSONBody((b"",) * (limit + 1))) == []
    signal = AbortSignal()
    with execution_context(abort_signal=signal):
        stream = iter(body)
        assert next(stream) == expected[0]
        signal.abort()
        with pytest.raises(AbortRequestedError):
            next(stream)


def test_legacy_blocks_decline_unbounded_preparation(monkeypatch):
    from msgflux.models import _http_json as http

    def unexpected_blocks(*args):
        pytest.fail("unbounded preparation reached native iterator")

    monkeypatch.setattr(http, "_json_blocks", unexpected_blocks)
    text = "a" * http._BLOCK_BYTES
    monkeypatch.setattr(http, "_UTF8_BLOCKS", False)
    assert http._direct_blocks((text,) + (b"b",) * http._MAX_DIRECT_PARTS) is None
    assert http._direct_blocks((text, "á" * (http._SLICE_CHARS + 1))) is None
    assert http._direct_blocks((b"header", "small")) is None


def test_replay_returns_single_immutable_fragment_without_copy(monkeypatch):
    from msgflux.models import _http_json as http

    monkeypatch.setattr(http, "_json_blocks", None)
    fragment = bytes(range(256)) * (http._BLOCK_BYTES // 256)
    assert next(iter(http.JSONBody((fragment,)))) is fragment
    assert list(http.JSONBody((b"",))) == []


@pytest.mark.asyncio
async def test_direct_binary_replay_preserves_boundaries_and_abort(monkeypatch):
    from msgflux.models import _http_json as http

    if http._json_blocks is None:
        pytest.skip("Native block replay unavailable")
    data = bytes(range(256)) * (http._BLOCK_BYTES // 128)
    body = http.JSONBody((b"", data[:31], data[31:], b"tail"))
    with monkeypatch.context() as fallback:
        fallback.setattr(http, "_json_blocks", None)
        expected = list(body)

    def unexpected_staging(self):
        pytest.fail("binary replay should bypass the staging buffer")

    monkeypatch.setattr(http.JSONBody, "_encoded", unexpected_staging)
    assert list(body) == expected
    assert [block async for block in AsyncJSONBody(body)] == expected
    signal = AbortSignal()
    with execution_context(abort_signal=signal):
        stream = iter(body)
        assert next(stream) == expected[0]
        signal.abort()
        with pytest.raises(AbortRequestedError):
            next(stream)


def test_responses_tools_preserve_wire_order_and_nested_outputs():
    text = 'ação😄"\n\\' * 45000
    call = {"type": "function_call", "call_id": 'a"', "name": "查找", "arguments": text}
    output = {
        "type": "function_call_output",
        "call_id": 'a"',
        "output": [{"type": "input_text", "text": text}],
    }
    payload = {
        "input": [
            call,
            output,
            {**output, "output": ""},
            dict(reversed(call.items())),
            {**call, "status": "completed"},
            {**output, "type": "other"},
        ]
    }
    expected = httpx2.Request("POST", "https://example.org", json=payload).content
    body = prepare_json(payload)
    assert body is not None
    call.clear()
    output["output"].clear()
    assert body.size == len(expected)
    assert all(0 < len(block) <= 65536 for block in body)
    assert b"".join(body) == expected


@pytest.mark.asyncio
async def test_unicode_blocks_replay_and_abort_without_staging(monkeypatch):
    from msgflux.models import _http_json as http

    if not http._UTF8_BLOCKS:
        pytest.skip("Native UTF-8 blocks unavailable")
    text = "a" * (http._BLOCK_BYTES - 3) + "🌍" + 'ação中"\n' * 12000
    body = http.JSONBody((b"[", text, b"]"))
    with monkeypatch.context() as fallback:
        fallback.setattr(http, "_json_blocks", None)
        expected = list(body)
    assert expected[0].endswith("🌍".encode()[:1])
    assert sum(map(len, expected)) == await body.asize()

    def unexpected_staging(self):
        pytest.fail("UTF-8 blocks should bypass the staging buffer")

    monkeypatch.setattr(http.JSONBody, "_encoded", unexpected_staging)
    assert list(body) == expected
    assert [block async for block in AsyncJSONBody(body)] == expected
    signal = AbortSignal()
    with execution_context(abort_signal=signal):
        stream = iter(body)
        assert next(stream) == expected[0]
        signal.abort()
        with pytest.raises(AbortRequestedError):
            next(stream)
    with pytest.raises(UnicodeEncodeError):
        list(http.JSONBody(("text\ud800",)))


@pytest.mark.parametrize("field", ["input", "messages"])
def test_native_text_snapshot_keeps_prefix_and_detaches_nested_data(monkeypatch, field):
    from msgflux.models import _http_json as http

    if http._json_text_parts is None:
        pytest.skip("native JSON text snapshot unavailable")
    text = '🌍"ação\n' * 50000
    history = [
        {"role": "user", "content": text},
        {"other": [None, False, True, {"text": text}]},
    ]
    data = {"model": "test", field: history, "temperature": 0.125}
    with monkeypatch.context() as fallback:
        fallback.setattr(http, "_json_text_parts", None)
        expected = prepare_json(data)
    original = http._Builder._string

    def check_string(self, value):
        assert value is not text
        original(self, value)

    monkeypatch.setattr(http._Builder, "_string", check_string)
    body = prepare_json(data)
    history[1]["other"].clear()
    history.clear()
    assert body.parts == expected.parts
    assert sum(part is text for part in body.parts) == 2
    assert list(body) == list(expected)


def test_native_text_snapshot_falls_back_for_numeric_history():
    payload = _payload()
    payload["messages"].append({"extra": [1e-7, 2**80]})
    body = prepare_json(payload)
    assert (
        b"".join(body)
        == httpx2.Request("POST", "https://example.org", json=payload).content
    )


@pytest.mark.asyncio
async def test_batched_length_resumes_and_preserves_unicode_errors(monkeypatch):
    from msgflux.models import _http_json as http

    if http._json_size_step is None:
        pytest.skip("Native batched sizing unavailable")
    text = "🌍" * 100_000
    body = http.JSONBody((b"[", text, b",", "", b"]"))
    expected = sum(map(len, body))
    assert len(list(body._sizes())) > 1
    assert body.size == await body.asize() == expected
    with pytest.raises(UnicodeEncodeError):
        await http.JSONBody((text + "\ud800",)).asize()
    monkeypatch.setattr(http, "_json_size_step", None)
    assert body.size == await body.asize() == expected


def _sized_conversation():
    from msgflux import chat_messages as chat_module
    from msgflux._private.history_copy import _json_size_cache, request_history
    from msgflux.models.reasoning import OpenAICompatibleReasoningCodec

    if _json_size_cache is None:
        pytest.skip("Native size cache unavailable")
    chat = chat_module.ChatMessages()
    chat.begin_turn()
    for _ in range(chat_module._MIN_NATIVE_CHATML_ITEMS):
        chat.add_user("question")
    chat.append(
        {"type": "function_call", "name": "lookup", "call_id": "a", "arguments": "{}"}
    )
    chat.add_tool("a", 'Olá🌍"\n' * 100_000)
    chat.add_assistant("done")
    chat.end_turn()
    options = {
        "provider": "opencode-go",
        "reasoning_codec": OpenAICompatibleReasoningCodec(),
    }
    for _ in range(2):
        body = prepare_json({"messages": chat.to_chatml(**options)})
        with request_history(chat):
            assert body.size == sum(map(len, body))
    assert chat._prefix.size_cache is not None
    return chat, body


def test_size_cache_is_private_and_not_copied_or_persisted():
    from msgflux._private.history_copy import request_history, request_size_cache
    from msgflux._private.response_metadata import attach_response_metadata

    chat, body = _sized_conversation()
    cache = chat._prefix.size_cache
    assert request_size_cache() is None
    with request_history(chat):
        assert request_size_cache() is cache
        with request_history(None):
            assert request_size_cache() is None
        assert request_size_cache() is cache
    assert chat.copy()._prefix.size_cache is None
    assert chat._copy_for_stream()._prefix.size_cache is None
    start = len(chat)
    chat.add_assistant("new")
    attach_response_metadata(chat, {"usage": {"input_tokens": 1}}, after_index=start)
    assert chat._prefix.size_cache is cache
    chat._hydrate_state(chat._to_state(), take_ownership=True)
    assert chat._prefix.size_cache is None
    assert body.size == sum(map(len, body))


def test_size_cache_drops_on_compaction():
    chat, _ = _sized_conversation()
    chat.add_compaction(
        compacted_through_item_id=chat.latest_completed_turn_boundary()["item_id"],
        views=[
            {"format": "messages", "items": [{"role": "system", "content": "summary"}]}
        ],
    )
    assert chat._prefix.size_cache is None


@pytest.mark.asyncio
async def test_cached_size_honors_abort_and_exposure_during_measurement():
    from msgflux._private.history_copy import request_history

    chat, body = _sized_conversation()
    signal = AbortSignal()
    with request_history(chat), execution_context(abort_signal=signal):
        asyncio.get_running_loop().call_soon(signal.abort)
        with pytest.raises(AbortRequestedError):
            await body.asize()
    with request_history(chat):
        asyncio.get_running_loop().call_soon(chat.__getitem__, 0)
        assert await body.asize() == sum(map(len, body))
        assert chat._prefix.size_cache is None


def test_paused_sizing_does_not_keep_owner_or_cache_alive():
    import gc
    import sys
    import weakref

    from msgflux._private.history_copy import request_history

    chat, body = _sized_conversation()
    ref = weakref.ref(chat)
    cache = chat._prefix.size_cache
    initial_refs = sys.getrefcount(cache)
    with request_history(chat):
        steps = body._sizes()
        next(steps)
        del chat
        gc.collect()
        assert ref() is None
        assert sys.getrefcount(cache) == initial_refs - 1
        assert sum(steps) > 0


@pytest.fixture
def upload_model(monkeypatch):
    from msgflux.models import Model

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "test-key")
    model = Model.chat_completion("opencode-go/deepseek-v4.1-flash")
    try:
        yield model
    finally:
        model.close()


@pytest.mark.parametrize("system", [None, "system", '🌍"\n' * 500])
@pytest.mark.asyncio
async def test_stream_upload_matches_regular_request_and_survives_retries(
    upload_model, system, monkeypatch
):
    from msgflux.models import _http_json as http

    chat, _ = _sized_conversation()
    chat.add_user("next")
    model = upload_model
    args = (chat, system, None, None)
    rows = model._build_generation_params(*args)["messages"]
    # Exercise the integration on released extension versions as well.
    if http._chatml_json_parts is None:
        import msgspec_ext.json_guard as guard

        def project(items, minimum, cache):
            return guard.json_text_parts(
                guard.project_chatml(items, cache), minimum, 63
            )

        monkeypatch.setattr(http, "_chatml_json_parts", project)
    upload = model._build_generation_params(*args, _stream=True)["messages"]
    assert type(upload) is http.ChatMLUpload
    chat[1]["content"] = "edited"
    payload = {"model": "model", "messages": upload, "tools": [{"name": "read"}]}
    regular = {**payload, "messages": rows}
    expected = httpx2.Request("POST", "https://example.org", json=regular).content
    body = prepare_json(payload)
    assert body.size == len(expected)
    assert b"".join(body) == expected
    options = await model.chat_transport.http._arequest_kwargs(
        headers={}, json=payload, data=None, files=None
    )
    assert options["headers"]["Content-Length"] == str(len(expected))
    for _ in range(2):
        assert b"".join([block async for block in options["content"]]) == expected
    for headers, extra in (
        ({"Content-Encoding": "identity"}, {}),
        ({}, {"custom": (1,)}),
    ):
        options = model.chat_transport.http._request_parts(
            owned=True,
            headers=headers,
            json={**payload, **extra},
            data=None,
            files=None,
        )
        assert options["json"] == {**regular, **extra}
    assert payload["messages"] is upload


@pytest.mark.parametrize(
    "case",
    ["extension", "client", "prefill", "exposed", "replay", "missing", "declined"],
)
def test_stream_upload_preserves_list_paths(upload_model, monkeypatch, case):
    from msgflux.models import _http_json as http
    from msgflux.models.reasoning import OllamaReasoningCodec

    chat, _ = _sized_conversation()
    model = upload_model
    if case == "extension":
        model.chat_extensions = (object(),)
    elif case == "client":
        monkeypatch.setattr(model.chat_transport.http, "_owns_async_client", False)
    elif case == "exposed":
        chat[1]
    elif case == "replay":
        model.reasoning_codec = OllamaReasoningCodec()

    def decline(*args):
        assert case == "declined"
        return None

    monkeypatch.setattr(
        http, "_chatml_json_parts", None if case == "missing" else decline
    )
    args = (chat, "system", "begin" if case == "prefill" else None, None)
    stream = model._build_generation_params(*args, _stream=True)
    assert stream["messages"] == model._build_generation_params(*args)["messages"]
