"""Output-limited text is continued within the same Agent run."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from msgflux.data.stores import InMemoryCheckpointStore, SQLiteCheckpointStore
from msgflux.models.response import ModelResponse, ModelStreamResponse
from msgflux.nn.modules.agent import Agent
from msgflux.runtime.context import ExecutionScope, get_execution_context
from msgflux.runtime.events import EventType
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore


def response(text, *, limited=False, mode=None):
    result = ModelStreamResponse(mode=mode) if mode else ModelResponse()
    result.set_response_type("text_generation")
    result.set_metadata({"output_limit_reached": limited})
    result.add(text)
    if mode:
        result.finish()
    return result


def make_agent(*, stream=False, retries=1, store=None):
    if store is None:
        store = InMemoryCheckpointStore()
    agent = Agent(
        name="recovery",
        model=Mock(model_type="chat_completion"),
        checkpoint_store=store,
        config={"stream": stream, "truncated_response_retries": retries},
    )
    return agent, store


def scope():
    return ExecutionScope(namespace="recovery", thread_id="thread", run_id="run")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("retries", [0, 1, 2])
@pytest.mark.asyncio
async def test_nonstream_output_limit_preserves_text_and_obeys_budget(
    asynchronous, retries
):
    agent, store = make_agent(retries=retries)
    calls = []
    replies = iter(
        [
            response("first", limited=True),
            response(" second", limited=True),
            response(" third"),
        ]
    )

    def generate(**kwargs):
        calls.append(kwargs["messages"].to_chatml())
        return next(replies)

    if asynchronous:
        agent.generator.aforward = AsyncMock(side_effect=generate)
        output = await agent.acall("Start", scope=scope())
    else:
        agent.generator.forward = Mock(side_effect=generate)
        output = agent("Start", scope=scope())

    assert output == ["first", "first second", "first second third"][retries]
    assert len(calls) == retries + 1
    if retries:
        assert {"role": "assistant", "content": "first"} in calls[1]
        assert "Continue from where it stopped" in calls[1][-1]["content"]
    state = store.load_state("recovery", "thread", "run")
    assert state["status"] == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_stream_output_limit_emits_each_delta_once_and_completes_with_full_text(
    mode,
):
    agent, _ = make_agent(stream=True, retries=2)
    replies = iter(
        [
            response("first", mode=mode, limited=True),
            response(" second", mode=mode, limited=True),
            response(" third", mode=mode),
        ]
    )
    agent.generator.forward = Mock(side_effect=lambda **_: next(replies))
    agent.generator.aforward = AsyncMock(side_effect=lambda **_: next(replies))

    if mode == "sync":
        result = agent("Start", scope=scope())
        assert [chunk async for chunk in result.consume()] == [
            "first",
            " second",
            " third",
        ]
        assert result._settled_output == "first second third"
    else:
        events = [event async for event in agent.stream_events("Start", scope=scope())]
        assert [
            event.data["delta"]
            for event in events
            if event.type == EventType.MESSAGE_DELTA
        ] == ["first", " second", " third"]
        assert [
            event.data["content"]
            for event in events
            if event.type == EventType.MESSAGE_END
        ] == ["first second third"]


@pytest.mark.parametrize("retries", [-1, True, "1"])
def test_invalid_retry_budget(retries):
    with pytest.raises(ValueError, match="truncated_response_retries"):
        make_agent(retries=retries)


def test_resume_restores_prefix_and_retry_budget():
    agent, store = make_agent()
    agent.generator.forward = Mock(
        side_effect=[
            response("first", limited=True),
            RuntimeError("provider unavailable"),
        ]
    )
    with pytest.raises(RuntimeError, match="provider unavailable"):
        agent("Start", scope=scope())

    restored, _ = make_agent(store=store)
    restored.generator.forward = Mock(return_value=response(" second", limited=True))
    assert restored(scope=scope()) == "first second"
    assert restored.generator.forward.call_count == 1


@pytest.mark.asyncio
async def test_stream_recovery_accepts_steering_on_the_continuation():
    agent, _ = make_agent(stream=True)
    requests = []

    async def generate(**kwargs):
        requests.append(kwargs["messages"].to_chatml())
        if len(requests) == 1:
            return response("first", mode="async", limited=True)
        if len(requests) == 2:
            get_execution_context()["agent_inbox"].user_message(
                "Add the new requirement"
            )
            return response(" second", mode="async")
        return response("Updated answer", mode="async")

    agent.generator.aforward = AsyncMock(side_effect=generate)
    events = [event async for event in agent.stream_events("Start", scope=scope())]
    assert len(requests) == 3
    assert "Add the new requirement" in str(requests[2])
    assert [
        event.data["content"] for event in events if event.type == EventType.MESSAGE_END
    ] == [
        "first second",
        "Updated answer",
    ]


@pytest.mark.asyncio
async def test_live_chat_completions_recovery_keeps_message_id():
    agent, _ = make_agent(stream=True)
    release = asyncio.Event()
    requests = 0
    producers = []

    async def generate(**kwargs):
        nonlocal requests
        requests += 1
        first = requests == 1
        fragment = "first" if first else " second"
        stream = ModelStreamResponse(mode="async")
        stream._streams_unclassified_text = True
        stream.set_metadata({"output_limit_reached": first})

        async def produce():
            stream._add_unclassified_text(fragment)
            if first:
                await release.wait()
            stream._classify_streamed_text([fragment], commentary=False)
            stream.finish()

        producers.append(asyncio.create_task(produce()))
        return stream

    agent.generator.aforward = AsyncMock(side_effect=generate)

    async def consume():
        events = []
        async for event in agent.stream_events("Start", scope=scope()):
            events.append(event)
            if event.type == EventType.MESSAGE_DELTA:
                release.set()
        return events

    try:
        events = await asyncio.wait_for(consume(), timeout=3)
    finally:
        release.set()
        await asyncio.gather(*producers)

    starts = [event.data for event in events if event.type == EventType.MESSAGE_START]
    assert len(starts) == 1
    message_id = starts[0]["message_id"]
    assert [
        event.data for event in events if event.type == EventType.MESSAGE_DELTA
    ] == [
        {"delta": "first", "message_id": message_id},
        {"delta": " second", "message_id": message_id},
    ]
    assert [event.data for event in events if event.type == EventType.MESSAGE_END] == [
        {"content": "first second", "message_id": message_id, "phase": "final"}
    ]


@pytest.mark.asyncio
async def test_stream_recovery_with_nonstream_terminal_does_not_repeat_prefix():
    agent, _ = make_agent(stream=True, retries=2)
    agent.generator.aforward = AsyncMock(
        side_effect=[
            response("first", mode="async", limited=True),
            response(" second", mode="async", limited=True),
            response(" third"),
        ]
    )

    events = [event async for event in agent.stream_events("Start", scope=scope())]

    assert [
        event.data["delta"] for event in events if event.type == EventType.MESSAGE_DELTA
    ] == ["first", " second", " third"]
    assert [
        event.data["content"] for event in events if event.type == EventType.MESSAGE_END
    ] == ["first second third"]


@pytest.mark.asyncio
async def test_service_reads_composed_text_from_reopened_checkpoint(tmp_path):
    path = tmp_path / "checkpoints.sqlite3"
    store = SQLiteCheckpointStore(path)
    agent, _ = make_agent(stream=True, store=store)
    agent.generator.aforward = AsyncMock(
        side_effect=[
            response("first", mode="async", limited=True),
            response(" second", mode="async"),
        ]
    )
    service_path = tmp_path / "service.sqlite3"
    service = AgentService(store=SQLiteServiceStore(service_path))
    service.register("recovery", lambda _: AgentSession(agent, checkpoint_store=store))
    try:
        thread = await service.open_thread("recovery")
        async with service.watch(thread.thread_id) as watcher:
            receipt = await service.prompt(
                thread.thread_id, "Start", request_id="request"
            )
            settled = await service.wait(thread.thread_id, receipt.request_id)
            assert settled.status == "completed"
            ends = []
            async for event in watcher:
                if event.run_id != receipt.run_id:
                    continue
                if event.type == EventType.MESSAGE_END:
                    ends.append(event.data["content"])
                if event.type == EventType.RUN_END:
                    break
        assert ends == ["first second"]
    finally:
        await service.aclose()
        store.close()

    reopened_store = SQLiteCheckpointStore(path)
    reopened = AgentService(store=SQLiteServiceStore(service_path))
    restored, _ = make_agent(stream=True, store=reopened_store)
    reopened.register("recovery", lambda _: AgentSession(restored))
    try:
        result = await reopened.run_result(thread.thread_id, receipt.run_id)
        assert result.output == ends[0]
        state = reopened_store.load_state("recovery", thread.thread_id, receipt.run_id)
        items = state["messages"]["items"]
        assert any("Continue from where it stopped" in str(item) for item in items)
        assert any(item.get("content") == "first" for item in items)
        assert any(item.get("content") == " second" for item in items)
    finally:
        await reopened.aclose()
        reopened_store.close()
