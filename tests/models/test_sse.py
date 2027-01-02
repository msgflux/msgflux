"""Compatibility of shared and named SSE event decoding."""

import json
import math

import pytest

from msgflux.models.providers.anthropic import AnthropicChatCompletion
from msgflux.models.transport.sse import aiter_sse_json, iter_sse_json


async def _lines(lines):
    for line in lines:
        yield line


@pytest.mark.asyncio
@pytest.mark.parametrize("native", [False, True])
async def test_sse_preserves_event_payload_and_final_unterminated_frame(native):
    lines = [
        ": ping",
        "event: delta",
        'data: {"delta": "ação 水",',
        'data: "nested": [null, true, 1.25]}',
        "",
        'data: {"delta": "end"}',
    ]
    first = {"delta": "ação 水", "nested": [None, True, 1.25]}
    last = {"delta": "end"}
    if native:
        expected = [("delta", first), (None, last)]
        sync = AnthropicChatCompletion._iter_sse_events(iter(lines))
        stream = AnthropicChatCompletion._aiter_sse_events(_lines(lines))
    else:
        expected = [first, last]
        sync = iter_sse_json(lines)
        stream = aiter_sse_json(_lines(lines))
    assert list(sync) == expected
    assert [item async for item in stream] == expected


def test_sse_preserves_stdlib_extensions_and_done():
    lines = [
        r'data: {"value":NaN,"text":"\ud800"}',
        "",
        "data: [DONE]",
        "",
        "data: bad",
    ]
    (payload,) = iter_sse_json(lines)
    assert math.isnan(payload["value"])
    assert payload["text"] == "\ud800"


def test_sse_preserves_stream_specific_errors():
    with pytest.raises(ValueError, match="Provider SSE data must be a JSON object"):
        list(iter_sse_json(["data: []"]))
    with pytest.raises(ValueError, match="Provider returned invalid SSE JSON") as error:
        list(iter_sse_json(["data: {"]))
    assert isinstance(error.value.__cause__, json.JSONDecodeError)
    with pytest.raises(json.JSONDecodeError):
        list(AnthropicChatCompletion._iter_sse_events(iter(["data: {"])))
