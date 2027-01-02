"""Provider-compatible streaming deltas need not repeat tool identity fields."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from msgflux.models.chat.openai_compatible import (
    OpenAIChatCompletionsAPI,
    OpenAICompatibleChatCompletion,
)
from msgflux.models.response import ModelStreamResponse
from msgflux.models.codecs.tool_call_agg import ToolCallAggregator


def test_sparse_tool_deltas_retain_identity_and_concatenate_arguments():
    adapter = OpenAIChatCompletionsAPI()
    response = ModelStreamResponse()
    aggregator = ToolCallAggregator()
    deltas = [
        {"index": 0, "id": "call_one"},
        {"index": 1, "id": "call_two", "function": {"name": "second"}},
        {"index": 0, "function": {"name": "first", "arguments": '{"value":'}},
        {"index": 1, "function": {"arguments": "{}"}},
        {"index": 0, "function": {"arguments": "42}"}},
        {"index": 0, "function": {"arguments": None}},
    ]
    for delta in deltas:
        chunk = adapter.decode_stream_event(
            {"choices": [{"index": 0, "delta": {"tool_calls": [delta]}}]}
        )
        OpenAICompatibleChatCompletion._process_stream_tool_calls(
            chunk.choices[0].delta, response, aggregator
        )
    assert aggregator.get_calls() == [
        ("call_one", "first", {"value": 42}),
        ("call_two", "second", {}),
    ]
    assert response.response_type == "tool_call"


@pytest.mark.asyncio
@pytest.mark.parametrize("api_mode", ["chat_completions", "responses"])
async def test_model_closes_provider_stream_before_reporting_parse_failure(
    monkeypatch, api_mode
):
    from msgflux.models.providers.openai import OpenAIChatCompletion

    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-credential")
    model = OpenAIChatCompletion("test-model", api_mode=api_mode)
    closed = []

    async def events():
        try:
            yield object()
        finally:
            await asyncio.sleep(0)
            closed.append(True)

    def fail(*_args):
        raise ValueError("decode failed")

    monkeypatch.setattr(model, "_aexecute_model", AsyncMock(return_value=events()))
    monkeypatch.setattr(model, "_merge_effective_speed_metadata", fail)
    monkeypatch.setattr(model, "_handle_responses_stream_event", fail)
    response = ModelStreamResponse()
    try:
        generate = (
            model._astream_chat_completions_generate
            if api_mode == "chat_completions"
            else model._astream_responses_generate
        )
        await generate(stream_response=response)
        assert isinstance(response.error, ValueError)
        assert str(response.error) == "decode failed"
        assert closed == [True]
    finally:
        await model.aclose()


def test_interleaved_tool_deltas_share_only_immutable_snapshot_values():
    from msgflux._private.stream_text import _DELTA_BATCH_SIZE

    response = ModelStreamResponse()
    history = response.chat_accumulator
    aggregator = ToolCallAggregator()
    parts = [f"á🌍{i}" for i in range(_DELTA_BATCH_SIZE * 2 + 1)]
    for index in (3, 1):
        aggregator._process_stream_delta(history, index, None, "lookup", '{"key":"')
    for i, part in enumerate(parts):
        for index in (3, 1):
            aggregator._process_stream_delta(history, index, str(index), None, part)
        if i == _DELTA_BATCH_SIZE:
            partial = history.snapshot()
            assert partial[0]["arguments"] == '{"key":"' + "".join(parts[: i + 1])
            assert history.snapshot()[0]["arguments"] is partial[0]["arguments"]
    for index in (3, 1):
        aggregator._process_stream_delta(history, index, None, None, '"}')
    final = history.snapshot()
    assert partial[0]["arguments"] != final[0]["arguments"]
    assert [item["call_id"] for item in final] == ["3", "1"]
    assert list(aggregator.tool_calls) == [3, 1]
    for item, call in zip(final, aggregator.tool_calls.values(), strict=True):
        assert type(call["arguments"]) is str
        assert call["arguments"] is item["arguments"]
    assert aggregator.get_calls() == [
        (str(i), "lookup", {"key": "".join(parts)}) for i in (3, 1)
    ]
    final[0]["arguments"] = "modified"
    assert history.snapshot()[0]["arguments"] != "modified"


def test_retained_tool_call_dictionary_tracks_new_deltas_without_changing_snapshots():
    history = ModelStreamResponse().chat_accumulator
    aggregator = ToolCallAggregator()
    for part in ['{"value":', "1"]:
        aggregator._process_stream_delta(history, 0, "id", "lookup", part)
    call = aggregator.tool_calls[0]
    before = history.snapshot()
    aggregator._process_stream_delta(history, 0, None, None, "2}")
    assert call["arguments"] == '{"value":12}'
    assert before[0]["arguments"] == '{"value":1'
    assert history.snapshot()[0]["arguments"] == call["arguments"]
    assert aggregator.get_calls() == [("id", "lookup", {"value": 12})]


def test_authoritative_replacement_detaches_pending_tool_arguments():
    history = ModelStreamResponse().chat_accumulator
    aggregator = ToolCallAggregator(api_mode="responses")
    for part in ['{"value":', "123"]:
        aggregator._process_stream_delta(history, 2, "id", "lookup", part)
    previous = history.snapshot()
    final = '{"value":42}'
    history.add_tool_call_delta(2, arguments=final, replace_arguments=True)
    aggregator.finalize(2, "id", "lookup", final)
    assert previous[0]["arguments"] == '{"value":123'
    assert history.snapshot()[0]["arguments"] == final
    assert aggregator.get_calls() == [("id", "lookup", {"value": 42})]


def test_snapshot_during_stream_keeps_a_coherent_prefix():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    history = ModelStreamResponse().chat_accumulator
    aggregator = ToolCallAggregator()
    barrier = Barrier(2, timeout=10)

    def append():
        for step in range(16):
            barrier.wait()
            for _ in range(257):
                aggregator._process_stream_delta(history, 0, "id", "lookup", "x")
            barrier.wait()

    with ThreadPoolExecutor(max_workers=1) as pool:
        producer = pool.submit(append)
        for step in range(16):
            barrier.wait()
            snapshot = history.snapshot()
            text = snapshot[0]["arguments"] if snapshot else ""
            assert step * 257 <= len(text) <= (step + 1) * 257
            assert text == "x" * len(text)
            barrier.wait()
        producer.result()
    assert aggregator.tool_calls[0]["arguments"] == "x" * (16 * 257)
