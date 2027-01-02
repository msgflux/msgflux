from __future__ import annotations

from collections.abc import Mapping

import httpx2
import msgspec
import pytest

from msgflux.exceptions import ModelProviderHTTPError
from msgflux.models.chat.api import (
    ChatAPIAdapter,
    ChatCredentialResolver,
    PreparedChatRequest,
    ResolvedChatCredentials,
)
from msgflux.models.chat.transport import HTTPChatTransport
from msgflux.models.chat.openai_compatible import (
    OpenAIChatCompletionsAPI,
    OpenAIResponsesAPI,
)


class _Adapter(ChatAPIAdapter):
    name = "test"
    endpoint = "/responses"


class _RotatingCredentials(ChatCredentialResolver):
    def __init__(self):
        self.calls = 0

    def resolve(self, owner):
        self.calls += 1
        return ResolvedChatCredentials(
            headers={"Authorization": f"Bearer token-{self.calls}"}
        )


class _EndpointCredentials(ChatCredentialResolver):
    def resolve(self, owner):
        return ResolvedChatCredentials(
            base_url="https://subscription.example.com/backend-api/codex",
            headers={"Authorization": "Bearer subscription-token"},
        )


class _AsyncCredentials(ChatCredentialResolver):
    def __init__(self):
        self.calls = 0

    def resolve(self, owner):
        raise AssertionError("async requests must use aresolve")

    async def aresolve(self, owner):
        self.calls += 1
        return ResolvedChatCredentials(
            headers={"Authorization": f"Bearer async-token-{self.calls}"}
        )


class _Owner:
    def __init__(self, credentials=None):
        self.api_adapter = _Adapter()
        self.credential_resolver = credentials or _RotatingCredentials()
        self.sampling_params = {"base_url": "https://api.example.com/v1/"}
        self.abort_checks = 0

    def _raise_if_aborted(self):
        self.abort_checks += 1


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_decode", [False, True])
async def test_async_transport_closes_http_stream_on_decode_failure_or_early_close(
    fail_decode,
):
    closed = []

    class Body(httpx2.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"value":1}\n\n'
            yield b'data: {"value":2}\n\n'

        async def aclose(self):
            closed.append(True)

    owner = _Owner()

    if fail_decode:

        def decode(_payload):
            raise ValueError("invalid provider frame")

        owner.api_adapter.decode_stream_event = decode

    client = httpx2.AsyncClient(
        transport=httpx2.MockTransport(
            lambda request: httpx2.Response(200, stream=Body()),
        )
    )
    transport = HTTPChatTransport(async_client=client, max_retries=0)
    try:
        stream = await transport.acreate(owner, _request(stream=True))
        if fail_decode:
            with pytest.raises(ValueError, match="invalid provider frame"):
                await anext(stream)
        else:
            await anext(stream)
            await stream.aclose()
        assert closed == [True]
    finally:
        await client.aclose()


def _request(*, stream=False):
    return PreparedChatRequest(
        api="responses",
        endpoint="/responses",
        params={
            "model": "test-model",
            "input": "hello",
            "stream": stream,
            "extra_body": {"custom": True},
            "extra_headers": {
                "X-Test": "request",
                "authorization": "must-be-replaced",
            },
        },
    )


def test_direct_transport_sends_expanded_json_and_request_time_credentials():
    captured = []

    def handler(request):
        captured.append(request)
        return httpx2.Response(
            200,
            json={"id": "resp_1", "output": [], "usage": None},
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    owner = _Owner()
    transport = HTTPChatTransport(client=client)

    first = transport.create(owner, _request())
    second = transport.create(owner, _request())

    assert first.id == "resp_1"
    assert second.id == "resp_1"
    assert len(captured) == 2
    assert captured[0].url == "https://api.example.com/v1/responses"
    assert captured[0].headers["authorization"] == "Bearer token-1"
    assert captured[1].headers["authorization"] == "Bearer token-2"
    assert captured[0].headers["x-test"] == "request"
    assert captured[0].read() == (
        b'{"model":"test-model","input":"hello","stream":false,"custom":true}'
    )
    transport.close(owner)
    assert client.is_closed is False
    client.close()


def test_direct_transport_retries_retryable_status_before_returning():
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx2.Response(429, headers={"Retry-After": "0"})
        return httpx2.Response(200, json={"output": []})

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPChatTransport(client=client, max_retries=1)
    credentials = _RotatingCredentials()

    response = transport.create(_Owner(credentials), _request())

    assert response.output == []
    assert calls == 2
    assert credentials.calls == 2
    client.close()


def test_direct_transport_uses_request_time_credential_endpoint():
    captured = []

    def handler(request):
        captured.append(request)
        return httpx2.Response(200, json={"output": []})

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPChatTransport(client=client)

    transport.create(_Owner(_EndpointCredentials()), _request())

    assert captured[0].url == (
        "https://subscription.example.com/backend-api/codex/responses"
    )
    assert captured[0].headers["authorization"] == "Bearer subscription-token"
    client.close()


def test_direct_transport_surfaces_structured_http_error_without_headers():
    def handler(request):
        return httpx2.Response(
            404,
            headers={"x-request-id": "req_test_123"},
            json={
                "error": {
                    "message": "No endpoints match this data policy",
                    "code": "data_policy",
                    "type": "invalid_request_error",
                    "param": "provider.zdr",
                }
            },
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPChatTransport(client=client, max_retries=0)

    with pytest.raises(ModelProviderHTTPError) as exc_info:
        transport.create(_Owner(), _request())

    error = exc_info.value
    assert error.status_code == 404
    assert error.description == "No endpoints match this data policy"
    assert error.code == "data_policy"
    assert error.error_type == "invalid_request_error"
    assert error.param == "provider.zdr"
    assert error.request_id == "req_test_123"
    assert str(error) == (
        "Model provider request failed with HTTP 404: "
        "No endpoints match this data policy "
        "(code=data_policy, type=invalid_request_error, "
        "param=provider.zdr, request_id=req_test_123)"
    )
    assert "authorization" not in str(error).lower()
    client.close()


def test_direct_transport_decodes_multiline_sse_events():
    payload = (
        b": keepalive\n"
        b"event: response.output_text.delta\n"
        b'data: {"type":"response.output_text.delta",\n'
        b'data: "delta":"hello"}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request):
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=payload,
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPChatTransport(client=client)

    events = list(transport.create(_Owner(), _request(stream=True)))

    assert len(events) == 1
    assert events[0].type == "response.output_text.delta"
    assert events[0].delta == "hello"
    client.close()


def test_direct_transport_does_not_retry_after_stream_output():
    calls = 0

    class BrokenStream(httpx2.SyncByteStream):
        def __iter__(self):
            yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
            raise httpx2.ReadError("stream failed")

    def handler(request):
        nonlocal calls
        calls += 1
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=BrokenStream(),
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPChatTransport(client=client, max_retries=2)
    iterator = transport.create(_Owner(), _request(stream=True))

    first = next(iterator)
    assert first.delta == "hello"
    with pytest.raises(httpx2.ReadError, match="stream failed"):
        next(iterator)
    assert calls == 1
    client.close()


@pytest.mark.asyncio
async def test_direct_transport_supports_async_json_and_credentials():
    captured: list[httpx2.Request] = []

    async def handler(request):
        captured.append(request)
        return httpx2.Response(200, json={"output": [], "usage": {"input_tokens": 2}})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    credentials = _AsyncCredentials()
    owner = _Owner(credentials)
    transport = HTTPChatTransport(async_client=client)

    response = await transport.acreate(owner, _request())

    assert isinstance(response, Mapping)
    assert response.usage.input_tokens == 2
    assert captured[0].headers["authorization"] == "Bearer async-token-1"
    assert credentials.calls == 1
    await transport.aclose(owner)
    assert client.is_closed is False
    await client.aclose()


@pytest.mark.asyncio
async def test_direct_transport_supports_async_sse():
    payload = (
        b'data: {"type":"response.reasoning_summary_text.delta",'
        b'"delta":"checking"}\n\n'
        b"data: [DONE]\n\n"
    )

    async def handler(request):
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=payload,
        )

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    transport = HTTPChatTransport(async_client=client)

    stream = await transport.acreate(_Owner(), _request(stream=True))
    events = [event async for event in stream]

    assert len(events) == 1
    assert events[0].delta == "checking"
    await client.aclose()


def test_chat_completions_stream_surfaces_provider_error_event():
    payload = b'data: {"error":{"message":"request rejected"}}\n\n'

    def handler(request):
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=payload,
        )

    owner = _Owner()
    owner.api_adapter = OpenAIChatCompletionsAPI()
    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    transport = HTTPChatTransport(client=client)
    stream = transport.create(owner, _request(stream=True))

    with pytest.raises(RuntimeError, match="request rejected"):
        next(stream)
    client.close()


def _text_frame(text):
    return {
        "id": "chatcmpl-1",
        "model": "gpt-4",
        "created": 42,
        "object": "chat.completion.chunk",
        "system_fingerprint": "fp_1",
        "service_tier": "default",
        "choices": [{"index": 0, "delta": {"content": text}}],
    }


def _event_response(*frames):
    return httpx2.Response(
        200,
        content=b"".join(
            b"data: " + msgspec.json.encode(frame) + b"\n\n" for frame in frames
        )
        + b"data: [DONE]\n\n",
    )


async def _read_stream_frames(owner, frames, asynchronous):
    mock = httpx2.MockTransport(lambda _: _event_response(*frames))
    request = _request(stream=True)
    if asynchronous:
        async with httpx2.AsyncClient(transport=mock) as client:
            stream = await HTTPChatTransport(async_client=client).acreate(
                owner, request
            )
            return [event async for event in stream]
    with httpx2.Client(transport=mock) as client:
        return list(HTTPChatTransport(client=client).create(owner, request))


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_chat_stream_preserves_mixed_provider_frames(asynchronous):
    owner = _Owner()
    owner.api_adapter = OpenAIChatCompletionsAPI()
    extra = _text_frame("extra")
    extra["provider"] = {"trace": 123}
    choice = _text_frame("choice")
    choice["choices"][0]["logprobs"] = {"content": [{"token": "choice"}]}
    reasoning = _text_frame("reason")
    reasoning["choices"][0]["delta"]["reasoning_content"] = "thinking"
    tool = _text_frame("tool")
    tool["choices"][0]["delta"]["tool_calls"] = [
        {
            "index": 0,
            "id": "call_0",
            "type": "function",
            "function": {"name": "find", "arguments": "{}"},
        }
    ]
    extended_tool = _text_frame(None)
    extended_tool["choices"][0]["delta"]["tool_calls"] = [
        {"index": 0, "function": {"arguments": "{}", "provider_data": {"id": 123}}}
    ]
    opaque_reasoning = _text_frame(None)
    opaque_reasoning["choices"][0]["delta"]["reasoning"] = {"signature": "opaque"}
    null_content = _text_frame(None)
    frames = [
        _text_frame("hé"),
        extra,
        choice,
        reasoning,
        tool,
        _text_frame("水"),
        null_content,
        extended_tool,
        opaque_reasoning,
        {"choices": [], "usage": {"completion_tokens": 3}},
    ]
    events = await _read_stream_frames(owner, frames, asynchronous)
    assert len(events) == len(frames)
    for i, (event, frame) in enumerate(zip(events, frames, strict=True)):
        expected = owner.api_adapter.decode_stream_event(frame).to_dict()
        if i in (0, 3, 4, 5, 6):
            assert isinstance(event, msgspec.Struct)
            assert msgspec.to_builtins(event) == expected
        else:
            assert event.to_dict() == expected


def test_chat_stream_custom_adapter_still_receives_dicts():
    class Custom(OpenAIChatCompletionsAPI):
        def decode_stream_event(self, payload):
            assert isinstance(payload, dict)
            return payload["choices"][0]["delta"]["content"]

    owner = _Owner()
    owner.api_adapter = Custom()
    with httpx2.Client(
        transport=httpx2.MockTransport(lambda _: _event_response(_text_frame("ok")))
    ) as client:
        assert list(
            HTTPChatTransport(client=client).create(owner, _request(stream=True))
        ) == ["ok"]


def test_chat_stream_error_after_typed_text():
    owner = _Owner()
    owner.api_adapter = OpenAIChatCompletionsAPI()
    error = {"error": {"message": "provider failed"}}
    with httpx2.Client(
        transport=httpx2.MockTransport(
            lambda _: _event_response(_text_frame("ok"), error)
        )
    ) as client:
        stream = HTTPChatTransport(client=client).create(owner, _request(stream=True))
        assert next(stream).choices[0].delta.content == "ok"
        with pytest.raises(RuntimeError, match="provider failed"):
            next(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_typed_chat_parallel_tool_fragments_with_reasoning(
    monkeypatch, asynchronous
):
    from msgflux.models.providers.openai import OpenAIChatCompletion
    from msgflux.models.response import ModelStreamResponse

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    model = OpenAIChatCompletion(
        model_id="gpt-4", api_mode="chat_completions", return_reasoning=True
    )
    frames = []
    for field, fragment in (
        ("reasoning_content", "a"),
        ("reasoning", "b"),
        ("thinking", "c"),
    ):
        frame = _text_frame(None)
        frame["choices"][0]["delta"] = {field: fragment}
        frames.append(frame)
    frames[-1]["choices"][0]["delta"]["tool_calls"] = [
        {
            "index": i,
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "find", "arguments": '{"key":"'},
        }
        for i in (0, 1)
    ]
    frames.append(_text_frame(None))
    frames[-1]["choices"][0]["delta"]["tool_calls"] = [
        {"index": i, "function": {"arguments": value + '"}'}}
        for i, value in [(1, "水"), (0, "é")]
    ]
    frames[-1]["choices"][0]["finish_reason"] = "tool_calls"
    mock = httpx2.MockTransport(lambda _: _event_response(*frames))
    result = ModelStreamResponse(mode="async" if asynchronous else "sync")
    kwargs = {
        "messages": [{"role": "user", "content": "find"}],
        "stream": True,
        "stream_response": result,
    }
    if asynchronous:
        async with httpx2.AsyncClient(transport=mock) as client:
            model.chat_transport = HTTPChatTransport(async_client=client)
            await model._astream_generate(**kwargs)
    else:
        with httpx2.Client(transport=mock) as client:
            model.chat_transport = HTTPChatTransport(client=client)
            model._stream_generate(**kwargs)
    assert result.error is None
    assert result.reasoning == "abc"
    assert result.data.get_calls() == [
        ("call_0", "find", {"key": "é"}),
        ("call_1", "find", {"key": "水"}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_responses_stream_preserves_extended_events(asynchronous):
    owner = _Owner()
    owner.api_adapter = OpenAIResponsesAPI()
    base = {
        "type": "response.output_text.delta",
        "delta": "Olá 水",
        "item_id": "m1",
        "output_index": 0,
        "content_index": 0,
        "sequence_number": 1,
        "logprobs": [],
        "obfuscation": "xyz",
    }
    frames = [
        base,
        {**base, "extension": {"trace": 42}},
        {**base, "logprobs": [{"token": "Olá", "logprob": -0.5}]},
        {**base, "type": "response.unknown.delta"},
        {"type": "response.completed", "response": {"status": "completed"}},
        {"type": "error", "error": {"message": "provider failed"}},
    ]
    events = await _read_stream_frames(owner, frames, asynchronous)
    assert isinstance(events[0], msgspec.Struct)
    assert events[0].delta == "Olá 水"
    assert events[0].obfuscation == "xyz"
    assert events[1].extension.trace == 42
    assert events[2].logprobs[0].token == "Olá"
    assert events[3].to_dict() == frames[3]
    assert events[4].response.status == "completed"
    assert events[5].message == "provider failed"


@pytest.mark.parametrize(
    "kind", ["reasoning_text", "reasoning_summary_text", "function_call_arguments"]
)
def test_responses_typed_delta_requires_complete_standard_shape(kind):
    adapter = OpenAIResponsesAPI()
    event = {
        "type": f"response.{kind}.delta",
        "item_id": "i1",
        "delta": "part",
        "output_index": 1,
        "sequence_number": 12,
    }
    if kind == "reasoning_summary_text":
        event["summary_index"] = 0
    decoder = adapter._sse_decoder
    typed = adapter.decode_stream_event(decoder(msgspec.json.encode(event).decode()))
    assert isinstance(typed, msgspec.Struct)
    assert (typed.type, typed.delta, typed.item_id, typed.output_index) == (
        event["type"],
        "part",
        "i1",
        1,
    )
    del event["sequence_number"]
    assert decoder(msgspec.json.encode(event).decode()) == event


def test_custom_responses_adapter_keeps_dictionary_input():
    class Custom(OpenAIResponsesAPI):
        pass

    assert Custom()._sse_decoder is None
