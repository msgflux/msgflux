"""Tests for msgflux.models.response module."""

import asyncio

import msgspec
import pytest

from msgflux.exceptions import AbortRequestedError
from msgflux.models.response import LMStreamEvent, ModelResponse, ModelStreamResponse


@pytest.mark.asyncio
async def test_async_finalizer_runs_when_producer_finishes_without_consumer():
    stream = ModelStreamResponse(mode="async")
    finished = asyncio.Event()

    async def finalize(_state):
        finished.set()

    stream.add_finalizer(finalize)
    await asyncio.to_thread(stream.finish)
    await asyncio.wait_for(finished.wait(), timeout=1)


@pytest.mark.asyncio
async def test_async_finalizer_registered_after_finish_is_scheduled():
    stream = ModelStreamResponse(mode="async")
    stream.finish()
    finished = asyncio.Event()

    async def finalize(_state):
        finished.set()

    stream.add_finalizer(finalize)
    await asyncio.wait_for(finished.wait(), timeout=1)


class TestModelResponse:
    """Test suite for ModelResponse."""

    def test_model_response_initialization(self):
        """Test ModelResponse initialization."""
        response = ModelResponse()
        assert response.data is None
        assert response.reasoning is None
        assert response.reasoning_summary is None
        assert response.has_reasoning_summary is False
        assert response.metadata is None
        assert response.response_type is None

    def test_model_response_add_data(self):
        """Test adding data to ModelResponse."""
        response = ModelResponse()
        test_data = "Test response content"
        response.add(test_data)
        assert response.data == test_data

    def test_model_response_consume(self):
        """Test consuming data from ModelResponse."""
        response = ModelResponse()
        test_data = {"result": "success", "value": 42}
        response.add(test_data)
        consumed = response.consume()
        assert consumed == test_data

    def test_model_response_set_metadata(self):
        """Test setting metadata on ModelResponse."""
        response = ModelResponse()
        metadata = {"tokens": 100, "model": "gpt-4"}
        response.set_metadata(metadata)
        assert response.metadata == metadata

    def test_model_response_with_none_data(self):
        """Test ModelResponse with None data."""
        response = ModelResponse()
        response.add(None)
        assert response.consume() is None

    def test_model_response_keeps_reasoning_summary_separate(self):
        response = ModelResponse()
        response.reasoning = "private reasoning"
        response.reasoning_summary = "safe summary"

        assert response.consume_reasoning() == "private reasoning"
        assert response.consume_reasoning_summary() == "safe summary"
        assert response.has_reasoning_summary is True


def test_lm_stream_event_is_frozen_and_round_trips_as_an_object():
    event = LMStreamEvent("output.delta", "hello")
    assert msgspec.to_builtins(event) == {"type": "output.delta", "data": "hello"}
    assert msgspec.json.decode(msgspec.json.encode(event), type=LMStreamEvent) == event
    with pytest.raises(AttributeError):
        event.data = "changed"


class TestModelStreamResponse:
    """Test suite for ModelStreamResponse."""

    def test_model_stream_response_initialization(self):
        """Test ModelStreamResponse initialization."""
        response = ModelStreamResponse()
        assert response.data is None
        assert response.metadata is None
        assert response.response_type is None

    @pytest.mark.asyncio
    async def test_model_stream_response_add_and_consume(self):
        """Test adding data and consuming from ModelStreamResponse."""
        response = ModelStreamResponse()
        chunks = ["Hello", " ", "world", "!"]

        for chunk in chunks:
            response.add(chunk)
        response.finish()

        consumed_chunks = []
        async for chunk in response.consume():
            consumed_chunks.append(chunk)

        assert consumed_chunks == chunks
        assert response.data == "Hello world!"

    @pytest.mark.asyncio
    async def test_model_stream_response_next_chunk_returns_one_chunk_at_a_time(self):
        """next_chunk should expose pull-based single-chunk consumption."""
        response = ModelStreamResponse()
        chunks = ["Hello", " ", "world", "!"]

        for chunk in chunks:
            response.add(chunk)
        response.finish()

        assert await response.next_chunk() == "Hello"
        assert await response.next_chunk() == " "
        assert await response.next_chunk() == "world"
        assert await response.next_chunk() == "!"
        assert await response.next_chunk() is None
        assert response.data == "Hello world!"

    @pytest.mark.asyncio
    async def test_model_stream_response_next_chunk_supports_bytes(self):
        """next_chunk should return one binary chunk per call."""
        response = ModelStreamResponse()
        chunks = [b"\x00\x01", b"\x02", b"\x03\x04"]

        for chunk in chunks:
            response.add(chunk)
        response.finish()

        assert await response.next_chunk() == b"\x00\x01"
        assert await response.next_chunk() == b"\x02"
        assert await response.next_chunk() == b"\x03\x04"
        assert await response.next_chunk() is None
        assert response.data == b"\x00\x01\x02\x03\x04"

    @pytest.mark.asyncio
    async def test_model_stream_response_accumulates_bytes_data(self):
        """Binary streaming should keep the full bytes payload in response.data."""
        response = ModelStreamResponse()
        chunks = [b"\x00\x01", b"\x02", b"\x03\x04"]

        for chunk in chunks:
            response.add(chunk)
        response.finish()

        consumed_chunks = []
        async for chunk in response.consume():
            consumed_chunks.append(chunk)

        assert consumed_chunks == chunks
        assert response.data == b"\x00\x01\x02\x03\x04"

    @pytest.mark.asyncio
    async def test_model_stream_response_empty_stream(self):
        """Test consuming from empty ModelStreamResponse."""
        response = ModelStreamResponse()
        response.finish()

        consumed_chunks = []
        async for chunk in response.consume():
            consumed_chunks.append(chunk)

        assert consumed_chunks == []

    @pytest.mark.asyncio
    async def test_model_stream_response_raises_stored_error_on_consume(self):
        """Stored stream errors should be raised to the consumer."""
        response = ModelStreamResponse()
        response.finish(error=RuntimeError("stream failed"))

        with pytest.raises(RuntimeError, match="stream failed"):
            async for _ in response.consume():
                pass

    @pytest.mark.asyncio
    async def test_model_stream_response_next_chunk_raises_stored_error(self):
        """next_chunk should raise stored stream errors at the sentinel."""
        response = ModelStreamResponse()
        response.finish(error=RuntimeError("stream failed"))

        with pytest.raises(RuntimeError, match="stream failed"):
            await response.next_chunk()

    def test_model_stream_response_rejects_non_text_or_bytes_chunks(self):
        """Streaming content should fail fast on unsupported chunk types."""
        response = ModelStreamResponse()

        with pytest.raises(
            TypeError,
            match="only supports `str` or `bytes` chunks",
        ):
            response.add({"bad": "chunk"})

        assert isinstance(response.error, TypeError)

    @pytest.mark.asyncio
    async def test_model_stream_response_rejects_mixed_chunk_types(self):
        """Streaming content should fail fast if chunk types change mid-stream."""
        response = ModelStreamResponse()
        response.add("hello")

        with pytest.raises(
            TypeError,
            match="received mixed chunk types",
        ):
            response.add(b" world")

        with pytest.raises(
            TypeError,
            match="received mixed chunk types",
        ):
            async for _ in response.consume():
                pass

    @pytest.mark.parametrize("parts", [("Olá", " 🌊", "!"), (b"a", b"b", b"c")])
    def test_partial_reads_and_replacement_preserve_output_type(self, parts):
        stream = ModelStreamResponse()
        first, second, last = parts
        stream.add(first)
        stream.add(second)
        partial = stream.data
        stream.add(last)
        assert partial == first + second
        assert stream.data == partial + last
        stream.data = first
        stream.add(last)
        stream.finish()
        assert stream.data == first + last

    def test_history_snapshots_materialize_independent_text_fields(self):
        stream = ModelStreamResponse()
        history = stream.chat_accumulator
        history.begin_response_message(0, provider="test", api_mode="responses")
        for part in ("a", "b"):
            history.add_response_text(0, part)
            history.add_reasoning(part, summary=part)
        stream.add("hello")
        stream.add(" world")
        before = history.snapshot()
        history.add_response_text(0, "c")
        stream.add("!")
        after = history.snapshot()
        assert before[0]["content"][0]["text"] == "ab"
        assert after[0]["content"][0]["text"] == "abc"
        assert before[1]["text"] == before[1]["summary"] == "ab"
        assert before[2]["content"] == "hello world"
        assert after[2]["content"] == "hello world!"

    def test_model_stream_response_finalizer_runs_once(self):
        stream = ModelStreamResponse(mode="sync")
        final_states = []

        stream.add_finalizer(final_states.append)
        stream.set_response_type("text_generation")
        stream.add("hello")
        stream.finish()
        stream.finish()

        assert len(final_states) == 1
        assert final_states[0].status == "completed"
        assert final_states[0].response_type == "text_generation"
        assert final_states[0].output == "hello"
        assert list(stream._pending_chunks) == ["hello", None]

    @pytest.mark.asyncio
    async def test_model_stream_response_finish_closes_without_public_add(self):
        stream = ModelStreamResponse(mode="sync")
        stream.set_response_type("text_generation")
        stream.add("hello")
        stream.add = lambda data: (_ for _ in ()).throw(AssertionError(data))

        stream.finish()

        assert stream.data == "hello"
        assert list(stream._pending_chunks) == ["hello", None]
        assert [v async for v in stream.consume_reasoning()] == []

    @pytest.mark.asyncio
    async def test_model_stream_response_can_finish_reasoning_before_content(self):
        stream = ModelStreamResponse(mode="sync")
        stream.add_reasoning("thinking")

        stream.finish_reasoning()
        stream.add("answer")
        stream.finish()

        assert stream.reasoning is None
        assert stream.data == "answer"
        assert [v async for v in stream.consume_reasoning()] == ["thinking"]
        assert list(stream._pending_chunks) == ["answer", None]

    @pytest.mark.asyncio
    async def test_model_stream_response_has_separate_reasoning_summary_channel(self):
        stream = ModelStreamResponse(mode="async")
        assert stream.reasoning_summary_event.is_set() is False
        stream.add_reasoning("private")
        stream.add_reasoning_summary("safe summary")
        await stream.reasoning_summary_event.wait()
        assert stream.reasoning_summary_event.is_set() is True
        stream.reasoning = "private"
        stream.reasoning_summary = "safe summary"
        stream.finish()

        reasoning = [chunk async for chunk in stream.consume_reasoning()]
        summary = [chunk async for chunk in stream.consume_reasoning_summary()]

        assert reasoning == ["private"]
        assert summary == ["safe summary"]
        assert stream.has_reasoning_summary is True
        assert stream.chat_accumulator.snapshot() == [
            {
                "type": "reasoning",
                "role": "assistant",
                "text": "private",
                "summary": "safe summary",
            }
        ]

    @pytest.mark.asyncio
    async def test_model_stream_response_preserves_cross_channel_event_order(self):
        stream = ModelStreamResponse(mode="async")
        stream.add_reasoning("private")
        stream.add_reasoning_summary("safe summary")
        stream.add("visible answer")
        stream.finish()

        events = [event async for event in stream.consume_events()]

        assert events == [
            LMStreamEvent(type="reasoning.delta", data="private"),
            LMStreamEvent(
                type="reasoning_summary.delta",
                data="safe summary",
            ),
            LMStreamEvent(type="output.delta", data="visible answer"),
        ]

    @pytest.mark.asyncio
    async def test_ordered_events_do_not_drain_legacy_stream_channels(self):
        stream = ModelStreamResponse(mode="async")
        stream.add_reasoning("private")
        stream.add_reasoning_summary("safe summary")
        stream.add("visible answer")
        stream.finish()

        assert [event async for event in stream.consume_events()]
        assert [chunk async for chunk in stream.consume_reasoning()] == ["private"]
        assert [chunk async for chunk in stream.consume_reasoning_summary()] == [
            "safe summary"
        ]
        assert [chunk async for chunk in stream.consume()] == ["visible answer"]

    @pytest.mark.asyncio
    async def test_ordered_events_support_independent_replay_consumers(self):
        stream = ModelStreamResponse(mode="async")
        stream.add_reasoning_summary("plan")
        stream.add("answer")
        stream.finish()

        first = [event async for event in stream.consume_events()]
        second = [event async for event in stream.consume_events()]
        assert first[0] is second[0]
        assert first[1] is second[1]

        assert (
            first
            == second
            == [
                LMStreamEvent(type="reasoning_summary.delta", data="plan"),
                LMStreamEvent(type="output.delta", data="answer"),
            ]
        )

    @pytest.mark.asyncio
    async def test_ordered_events_multicast_to_concurrent_consumers(self):
        stream = ModelStreamResponse(mode="async")

        async def collect():
            return [event async for event in stream.consume_events()]

        first = asyncio.create_task(collect())
        second = asyncio.create_task(collect())
        await asyncio.sleep(0)
        stream.add_reasoning("plan")
        stream.add("answer")
        stream.finish()

        expected = [
            LMStreamEvent(type="reasoning.delta", data="plan"),
            LMStreamEvent(type="output.delta", data="answer"),
        ]
        assert await first == expected
        assert await second == expected

    @pytest.mark.asyncio
    async def test_journal_readers_follow_threaded_bursts_at_different_offsets(self):
        stream = ModelStreamResponse(mode="async")
        stream.add("prefix")
        slow = stream.consume_events()
        assert (await anext(slow)).data == "prefix"

        async def collect(events):
            return [event.data async for event in events]

        fast = asyncio.create_task(collect(stream.consume_events()))
        await asyncio.sleep(0)
        parts = [str(i) for i in range(257)]

        def publish():
            for part in parts:
                stream.add(part)
            stream.finish()

        async with asyncio.timeout(3):
            await asyncio.to_thread(publish)
            assert await fast == ["prefix", *parts]
            assert await collect(slow) == parts
        assert not stream._event_subscribers

    def test_reasoning_summary_event_completes_when_stream_has_no_summary(self):
        stream = ModelStreamResponse(mode="sync")

        stream.finish()

        assert stream.reasoning_summary_event.is_set() is True
        assert stream.has_reasoning_summary is False

    @pytest.mark.parametrize("mode", ["sync", "async"])
    def test_model_stream_response_rejects_chunks_after_channel_close(self, mode):
        stream = ModelStreamResponse(mode=mode)
        stream.finish_reasoning()
        stream.finish_reasoning_summary()

        # A rejected late write to each closed channel must not mutate the
        # canonical snapshot or its channel flag.
        reasoning_baseline = stream.chat_accumulator.snapshot()
        assert stream.has_reasoning is False
        with pytest.raises(RuntimeError, match="closed stream"):
            stream.add_reasoning("late thinking")
        assert stream.chat_accumulator.snapshot() == reasoning_baseline
        assert stream.has_reasoning is False

        assert stream.has_reasoning_summary is False
        with pytest.raises(RuntimeError, match="closed stream"):
            stream.add_reasoning_summary("late summary")
        assert stream.chat_accumulator.snapshot() == reasoning_baseline
        assert stream.has_reasoning_summary is False

        stream.add("answer")
        stream.finish()
        settled_baseline = stream.chat_accumulator.snapshot()

        with pytest.raises(RuntimeError, match="closed stream"):
            stream.add_commentary("late commentary")
        assert stream.commentary == []
        assert stream.chat_accumulator.snapshot() == settled_baseline

        # Empty commentary stays a no-op even after finish.
        stream.add_commentary("")
        assert stream.commentary == []

        with pytest.raises(RuntimeError, match="closed stream"):
            stream.add("late answer")
        assert stream.data == "answer"
        assert stream.chat_accumulator.snapshot() == settled_baseline
        assert [
            item["content"]
            for item in stream.chat_accumulator.snapshot()
            if item.get("type") == "message"
        ] == ["answer"]

    @pytest.mark.asyncio
    async def test_final_state_is_lazy_for_late_callbacks(self, monkeypatch):
        from unittest.mock import Mock

        stream = ModelStreamResponse(mode="async")
        snapshot = Mock(wraps=stream.chat_accumulator.snapshot)
        monkeypatch.setattr(stream.chat_accumulator, "snapshot", snapshot)
        stream.add("done")
        stream.finish()
        assert [event.data async for event in stream.consume_events()] == ["done"]
        stream._run_consumer_finalizers()
        snapshot.assert_not_called()

        states = []
        stream.add_finalizer(states.append)
        stream._add_consumer_finalizer(states.append)
        assert len(states) == 2
        assert states[0] == states[1]
        assert states[0].items == [
            {"type": "message", "role": "assistant", "content": "done"}
        ]
        with pytest.raises(AttributeError):
            states[0].output = "changed"

    def test_model_stream_response_finalizer_added_after_finish_runs_once(self):
        stream = ModelStreamResponse(mode="sync")
        stream.set_response_type("text_generation")
        stream.add("done")
        stream.finish()
        final_states = []

        stream.add_finalizer(final_states.append)

        assert len(final_states) == 1
        assert final_states[0].status == "completed"
        assert final_states[0].output == "done"

    def test_model_stream_response_finish_with_abort_sets_interrupted_state(self):
        stream = ModelStreamResponse(mode="sync")
        final_states = []
        stream.add_finalizer(final_states.append)

        stream.finish(
            error=AbortRequestedError("user pressed esc"),
            status="interrupted",
        )

        assert len(final_states) == 1
        assert final_states[0].status == "interrupted"
        assert isinstance(final_states[0].error, AbortRequestedError)

    def test_model_stream_response_builds_ordered_history_items(self):
        stream = ModelStreamResponse(mode="sync")
        final_states = []
        stream.add_finalizer(final_states.append)

        stream.add_reasoning("first ")
        stream.add_reasoning("step")
        stream.finish_reasoning()
        stream.add("final ")
        stream.add("answer")
        stream.finish()

        assert final_states[0].items == [
            {
                "type": "reasoning",
                "role": "assistant",
                "text": "first step",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": "final answer",
            },
        ]

    def test_model_stream_response_preserves_opaque_reasoning_state(self):
        stream = ModelStreamResponse(mode="sync")
        final_states = []
        stream.add_finalizer(final_states.append)
        stream.chat_accumulator.add_reasoning(
            summary="Checked inventory.",
            provider="openai",
            provider_state={"type": "reasoning", "encrypted_content": "opaque"},
        )

        stream.finish()

        assert final_states[0].items[0]["summary"] == "Checked inventory."
        assert final_states[0].items[0]["provider_state"] == {
            "provider": "openai",
            "data": {"type": "reasoning", "encrypted_content": "opaque"},
        }

    def test_delayed_reasoning_state_merges_by_responses_item_id(self):
        stream = ModelStreamResponse(mode="sync")
        final_states = []
        stream.add_finalizer(final_states.append)

        stream.add_reasoning("Checked inventory.", item_id="rs_1")
        stream.add("In stock.")
        stream.chat_accumulator.add_reasoning(
            provider="groq",
            api_mode="responses",
            codec="responses_reasoning_text",
            provider_state={"type": "reasoning", "id": "rs_1"},
            item_id="rs_1",
        )
        stream.finish()

        assert final_states[0].items == [
            {
                "type": "reasoning",
                "role": "assistant",
                "text": "Checked inventory.",
                "provider_state": {
                    "provider": "groq",
                    "api_mode": "responses",
                    "codec": "responses_reasoning_text",
                    "data": {"type": "reasoning", "id": "rs_1"},
                },
            },
            {
                "type": "message",
                "role": "assistant",
                "content": "In stock.",
            },
        ]


@pytest.mark.asyncio
async def test_sync_finalizer_returning_coroutine_runs_without_consumption():
    response = ModelStreamResponse()
    completed = asyncio.Event()

    async def settle(state):
        completed.set()

    response.add_finalizer(lambda state: settle(state))  # noqa: PLW0108
    await asyncio.to_thread(response.finish)
    await asyncio.wait_for(completed.wait(), 1)
    await response._await_pending_finalizers()
    await response._await_pending_finalizers()


@pytest.mark.asyncio
async def test_failed_sync_finalizer_is_visible_to_consumer():
    response = ModelStreamResponse()

    def fail(state):
        raise RuntimeError("settlement failed")

    response.add_finalizer(fail)
    with pytest.raises(RuntimeError, match="settlement failed"):
        response.finish()
    with pytest.raises(RuntimeError, match="settlement failed"):
        async for _ in response.consume_events():
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("publish", "consume"),
    [
        ("add", "consume"),
        ("add_reasoning", "consume_reasoning"),
        ("add_reasoning_summary", "consume_reasoning_summary"),
    ],
)
async def test_channel_coalesces_worker_bursts_and_preserves_order(
    monkeypatch, publish, consume
):
    from concurrent.futures import ThreadPoolExecutor

    stream = ModelStreamResponse()
    add = getattr(stream, publish)
    add("prefix")
    source = getattr(stream, consume)()
    assert await anext(source) == "prefix"
    loop = asyncio.get_running_loop()
    original = loop.call_soon_threadsafe
    wakes = []

    def schedule(callback, *args, **kwargs):
        wakes.append(callback)
        return original(callback, *args, **kwargs)

    def burst():
        for i in range(256):
            add(str(i))

    with ThreadPoolExecutor(max_workers=1) as pool:
        for _ in range(2):
            first = asyncio.create_task(anext(source))
            await asyncio.sleep(0)
            wakes.clear()
            with monkeypatch.context() as patch:
                patch.setattr(loop, "call_soon_threadsafe", schedule)
                # Hold the loop until all worker publications have completed.
                pool.submit(burst).result(timeout=5)
            assert len(wakes) == 1
            assert await asyncio.wait_for(first, 2) == "0"
            assert [await anext(source) for _ in range(255)] == [
                str(i) for i in range(1, 256)
            ]
        last = asyncio.create_task(anext(source, None))
        await asyncio.sleep(0)
        pool.submit(stream.finish).result(timeout=5)
        assert await asyncio.wait_for(last, 2) is None


@pytest.mark.asyncio
async def test_cancelled_chunk_waiter_does_not_lose_worker_output():
    stream = ModelStreamResponse()
    waiter = asyncio.create_task(stream.next_chunk())
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await asyncio.to_thread(stream.add, "after")
    assert await asyncio.wait_for(stream.next_chunk(), 2) == "after"
    stream.finish()
    assert await stream.next_chunk() is None


@pytest.mark.asyncio
async def test_channel_rejects_another_loop_without_draining_pending_data():
    stream = ModelStreamResponse()
    stream.add("first")
    assert await stream.next_chunk() == "first"
    stream.add("second")
    stream.finish()
    with pytest.raises(RuntimeError, match="same event loop"):
        await asyncio.to_thread(asyncio.run, stream.next_chunk())
    assert await stream.next_chunk() == "second"
    assert await stream.next_chunk() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("journal", [False, True])
async def test_same_loop_publication_wakes_reader_directly(monkeypatch, journal):
    stream = ModelStreamResponse(mode="async")
    source = stream.consume_events() if journal else stream.consume()
    pending = asyncio.create_task(anext(source))
    await asyncio.sleep(0)
    loop = asyncio.get_running_loop()
    with monkeypatch.context() as patch:
        patch.setattr(
            loop,
            "call_soon_threadsafe",
            lambda *_: pytest.fail("unnecessary thread hop"),
        )
        stream.add("first")
        await asyncio.sleep(0)
        assert pending.done()
    item = await pending
    assert (item.data if journal else item) == "first"
    stream.finish()
    assert await anext(source, None) is None


@pytest.mark.asyncio
async def test_producer_on_another_loop_wakes_channel_thread_safely():
    stream = ModelStreamResponse()
    pending = asyncio.create_task(stream.next_chunk())
    await asyncio.sleep(0)

    async def publish():
        stream.add("other loop")
        stream.finish()

    await asyncio.to_thread(asyncio.run, publish())
    assert await asyncio.wait_for(pending, 2) == "other loop"
    assert await stream.next_chunk() is None


@pytest.mark.asyncio
async def test_late_reasoning_readers_resume_across_journal_batches():
    stream = ModelStreamResponse(mode="async")
    stream.add_reasoning("first")
    stream.add_reasoning(None)
    stream.add_reasoning_summary("summary")
    for _ in range(150):
        stream.add("x")
    for i in range(130):
        stream.add_reasoning(str(i))
        stream.add_reasoning_summary(str(-i))
    stream.finish()
    assert stream._reasoning_channel.reader is None
    assert stream._summary_channel.reader is None
    assert [v async for v in stream.consume_reasoning()] == ["first"]
    partial = stream.consume_reasoning()
    assert await anext(partial) == "0"
    await partial.aclose()
    assert [v async for v in stream.consume_reasoning()] == [
        str(i) for i in range(1, 130)
    ]
    assert [v async for v in stream.consume_reasoning_summary()] == [
        "summary",
        *(str(-i) for i in range(130)),
    ]


@pytest.mark.asyncio
async def test_reasoning_readers_wake_and_finish_independently_of_content():
    stream = ModelStreamResponse(mode="async")

    async def collect(source):
        return [v async for v in source]

    reasoning = asyncio.create_task(collect(stream.consume_reasoning()))
    summary = asyncio.create_task(collect(stream.consume_reasoning_summary()))
    await asyncio.sleep(0)

    def publish():
        for i in range(257):
            stream.add_reasoning(str(i))
            stream.add_reasoning_summary(str(-i))
        stream.finish_reasoning()
        stream.finish_reasoning_summary()

    async with asyncio.timeout(3):
        await asyncio.to_thread(publish)
        assert await reasoning == [str(i) for i in range(257)]
        assert await summary == [str(-i) for i in range(257)]
    stream.add("answer")
    stream.finish()
    assert [v async for v in stream.consume()] == ["answer"]


@pytest.mark.asyncio
async def test_classified_text_shares_history_string_and_preserves_chunks():
    stream = ModelStreamResponse(mode="async")
    chunks = ["olá", " ", "世界", "🍀"] * 40
    waiting = asyncio.create_task(stream.next_chunk())
    await asyncio.sleep(0)
    for chunk in chunks:
        stream._add_unclassified_text(chunk)
    assert not waiting.done()
    stream._classify_streamed_text(chunks, commentary=False)
    assert stream.data is stream.chat_accumulator.snapshot()[0]["content"]
    assert stream.data == "".join(chunks)
    assert await asyncio.wait_for(waiting, 1) == chunks[0]
    stream.finish()
    assert [v async for v in stream.consume()] == chunks[1:]
    assert [e.data async for e in stream.consume_events()] == chunks


@pytest.mark.asyncio
async def test_classified_text_keeps_prior_output_and_rejects_closed_content():
    stream = ModelStreamResponse(mode="async")
    stream.add("prefix")
    stream._classify_streamed_text(["a", "b"], commentary=False)
    stream.finish()
    assert stream.data == "prefixab"
    assert [v async for v in stream.consume()] == ["prefix", "a", "b"]
    with pytest.raises(RuntimeError, match="closed stream"):
        stream._classify_streamed_text(["late"], commentary=False)


@pytest.mark.parametrize("count", [2, 255, 256, 257, 600])
def test_final_state_reuses_matching_stream_output(count):
    stream = ModelStreamResponse()
    states = []
    stream.add_finalizer(states.append)
    for i in range(count):
        stream.add(f"é{i}水🍀")
    stream.finish()
    assert states[0].output == "".join(f"é{i}水🍀" for i in range(count))
    assert states[0].items[0]["content"] is states[0].output


def test_partial_output_sharing_preserves_snapshot_and_message_boundaries():
    stream = ModelStreamResponse()
    stream.add("a")
    stream.add("b")
    assert stream.data == "ab"
    before = stream.chat_accumulator.snapshot()
    stream.add("c")
    stream.add_reasoning("separate")
    stream.add("d")
    stream.add("e")
    assert stream.data == "abcde"
    assert before[0]["content"] == "ab"
    after = stream.chat_accumulator.snapshot()
    assert [item.get("content") for item in after] == ["abc", None, "de"]


@pytest.mark.parametrize("mismatch", [0, 256])
def test_stream_output_never_replaces_distinct_history(mismatch):
    stream = ModelStreamResponse()
    for i in range(257):
        stream.add("x", accumulate_history=False)
        stream.chat_accumulator.add_text("y" if i == mismatch else "x")
    assert stream.data == "x" * 257
    assert stream.chat_accumulator.snapshot()[0]["content"] == (
        "x" * mismatch + "y" + "x" * (256 - mismatch)
    )


def test_history_read_compacts_shared_output_before_response_read():
    stream = ModelStreamResponse()
    for i in range(600):
        stream.add(str(i))
    snapshot = stream.chat_accumulator.snapshot()
    assert snapshot[0]["content"] is stream.data
    stream.add("more")
    assert stream.data == snapshot[0]["content"] + "more"
    assert stream.chat_accumulator.snapshot()[0]["content"] is stream.data


def test_history_only_append_detaches_shared_output():
    stream = ModelStreamResponse()
    stream.add("a")
    stream.add("b")
    stream.chat_accumulator.add_text("history")
    stream.add("c")
    assert stream.data == "abc"
    assert stream.chat_accumulator.snapshot()[0]["content"] == "abhistoryc"


def test_output_only_append_and_replacement_detach_shared_history():
    stream = ModelStreamResponse()
    stream.add("a")
    stream.add("b")
    stream.add("output", accumulate_history=False)
    assert stream.data == "aboutput"
    assert stream.chat_accumulator.snapshot()[0]["content"] == "ab"
    stream = ModelStreamResponse()
    stream.add("a")
    stream.add("b")
    stream.data = "replaced"
    stream.add("c")
    assert stream.data == "replacedc"
    assert stream.chat_accumulator.snapshot()[0]["content"] == "abc"


def test_native_tool_history_releases_removed_output_message():
    stream = ModelStreamResponse()
    stream.add("part")
    history = stream.chat_accumulator
    history.add_item({"type": "function_call", "name": "lookup"})
    history.attach_native_assistant(provider="test", api_mode="chat", provider_state={})
    assert history._output_item is None
    stream.add("two")
    assert stream.data == "parttwo"
    items = history.snapshot()
    assert items[0]["type"] == "function_call"
    assert items[1]["content"] == "two"


@pytest.mark.asyncio
async def test_invalid_content_closes_both_readers_after_valid_prefix():
    stream = ModelStreamResponse()
    stream.add("prefix")
    with pytest.raises(TypeError, match="mixed chunk types"):
        stream.add(b"invalid")
    with pytest.raises(RuntimeError, match="closed stream"):
        stream.add("late")
    assert await stream.next_chunk() == "prefix"
    with pytest.raises(TypeError, match="mixed chunk types"):
        await stream.next_chunk()
    events = stream.consume_events()
    assert (await anext(events)).data == "prefix"
    with pytest.raises(TypeError, match="mixed chunk types"):
        await anext(events)
    assert stream.data == "prefix"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("publish", "consume", "key", "kind"),
    [
        ("add", "consume", "content", "output.delta"),
        ("add_reasoning", "consume_reasoning", "text", "reasoning.delta"),
        (
            "add_reasoning_summary",
            "consume_reasoning_summary",
            "summary",
            "reasoning_summary.delta",
        ),
    ],
)
async def test_parallel_writers_preserve_history_order(publish, consume, key, kind):
    from threading import Barrier

    stream = ModelStreamResponse()
    start = Barrier(2, timeout=5)

    def write(prefix):
        add = getattr(stream, publish)
        start.wait()
        for i in range(512):
            add(f"{prefix}{i} ")

    await asyncio.gather(asyncio.to_thread(write, "a"), asyncio.to_thread(write, "b"))
    stream.finish()
    direct = [chunk async for chunk in getattr(stream, consume)()]
    replay = [
        event.data async for event in stream.consume_events() if event.type == kind
    ]
    assert len(direct) == len(set(direct)) == 1024
    assert direct == replay
    assert "".join(direct) == stream.chat_accumulator.snapshot()[0][key]
    if key == "content":
        assert "".join(direct) == stream.data


def test_snapshot_detaches_tool_arguments_and_later_deltas():
    history = ModelStreamResponse().chat_accumulator
    history.add_tool_call_delta(0, call_id="call", name="lookup", arguments='{"x":')
    history.add_tool_call_delta(0, arguments="1")
    partial = history.snapshot()
    history.add_tool_call_delta(0, arguments="}")
    assert partial[0]["arguments"] == '{"x":1'
    partial[0]["name"] = "changed"
    current = history.snapshot()
    assert current[0]["name"] == "lookup"
    assert current[0]["arguments"] == '{"x":1}'


def test_snapshot_preserves_provider_aliases_cycles_and_isolation():
    history = ModelStreamResponse().chat_accumulator
    shared = []
    state = {"original": shared, "alias": shared}
    shared.append(state)
    history.add_reasoning("a", provider_state=state)
    history.add_reasoning("b")
    shared.append("caller change")
    first = history.snapshot()[0]
    assert first["text"] == "ab"
    copied = first["provider_state"]["data"]
    assert copied is not state
    assert copied["original"] is copied["alias"]
    assert copied["alias"][0] is copied
    assert len(copied["original"]) == 1
    copied["alias"].clear()
    assert len(history.snapshot()[0]["provider_state"]["data"]["original"]) == 1


def test_snapshot_preserves_custom_copy_hooks_once_per_graph():
    class Opaque:
        copies = 0

        def __deepcopy__(self, memo):
            type(self).copies += 1
            return type(self)()

    history = ModelStreamResponse().chat_accumulator
    value = Opaque()
    history.add_item({"type": "custom", "a": value, "b": value})
    assert Opaque.copies == 1
    item = history.snapshot()[0]
    assert Opaque.copies == 2
    assert item["a"] is item["b"]
    assert item["a"] is not value


def test_stream_snapshots_skip_deepcopy_for_flat_deltas_and_plain_state(monkeypatch):
    from msgflux._private import history_copy
    from msgflux._private.stream_text import StreamText

    def unexpected(*_args):
        pytest.fail("Ordinary stream snapshots should not need deepcopy")

    monkeypatch.setattr(history_copy, "deepcopy", unexpected)
    monkeypatch.setattr(StreamText, "__deepcopy__", unexpected)
    stream = ModelStreamResponse()
    for part in ("a", "b"):
        stream.add_reasoning(part)
    stream.add("answer")
    items = stream.chat_accumulator.snapshot()
    assert items[0]["text"] == "ab"
    assert items[1]["content"] is stream.data

    history = ModelStreamResponse().chat_accumulator
    payload = {"data": [{"tags": ["a"], "blob": b"raw"}]}
    history.add_item(payload)
    payload["data"][0]["tags"].append("caller")
    snapshot = history.snapshot()
    snapshot[0]["data"][0]["tags"].append("reader")
    assert history.snapshot()[0]["data"] == [{"tags": ["a"], "blob": b"raw"}]
