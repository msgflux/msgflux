"""Opt in with MSGFLUX_LIVE_REASONING=1 and OPENCODE_GO_API_KEY.

Each case runs a real streamed DeepSeek request through the Agent and SQLite checkpoints.
"""

import asyncio
import os

import pytest
from msgspec.structs import replace

from msgflux import Model
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores._json import fingerprint_items
from msgflux.nn import Agent
from msgflux.nn.hooks import Hook
from msgflux.runtime.context import ExecutionScope
from msgflux.runtime.events import EventType


pytestmark = pytest.mark.skipif(
    os.getenv("MSGFLUX_LIVE_REASONING") != "1" or not os.getenv("OPENCODE_GO_API_KEY"),
    reason="Requires explicit opt-in and OpenCode Go credentials",
)


@pytest.mark.asyncio
@pytest.mark.parametrize("hook_event", [None, "after_run_end", "transform_output"])
async def test_reasoning_arrives_before_classification_and_is_not_replayed(
    tmp_path, hook_event
):
    responses = []
    hooks = []
    if hook_event == "transform_output":
        hooks.append(
            Hook(event=hook_event, handler=lambda ctx: replace(ctx, output="presented"))
        )
    elif hook_event:
        hooks.append(Hook(event=hook_event, handler=lambda ctx: None))

    class ObservedAgent(Agent):
        async def _await_stream_response_type(self, model_response):
            responses.append(model_response)
            await super()._await_stream_response_type(model_response)

    model = Model.chat_completion("opencode-go/deepseek-v4.1-flash", max_tokens=4096)
    store = SQLiteCheckpointStore(str(tmp_path / "history.db"))
    try:
        agent = ObservedAgent(
            name="reasoning",
            hooks=hooks,
            model=model,
            checkpoint_store=store,
            config={"stream": True},
        )
        scope = ExecutionScope(namespace=agent.name, thread_id="live", run_id="first")
        received = []
        early = False
        presented = []
        async with asyncio.timeout(120):
            async for event in agent.stream_events(
                "Explain the difference between asyncio.shield and asyncio.wait_for. "
                "Include a short runnable Python example.",
                scope=scope,
            ):
                if event.type == EventType.MESSAGE_END:
                    presented.append(event.data["content"])
                if hook_event:
                    assert event.type != EventType.MESSAGE_DELTA
                if event.type == EventType.REASONING_DELTA:
                    early |= not responses[0]._response_type_event.is_set()
                    received.append(event.data["delta"])
        if hook_event == "transform_output":
            assert presented == ["presented"]
        assert early, "Expected reasoning before the response type was known"
        assert received == [
            entry.data
            for entry in responses[0]._events
            if entry.type == "reasoning.delta"
        ]
        state = store.load_state(agent.name, scope.thread_id, scope.run_id)
        assert state["status"] == "completed"
    finally:
        await model.aclose()
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("edit", [False, True])
async def test_stream_checkpoint_digest_survives_only_an_unchanged_copy(tmp_path, edit):
    observed = []
    live = []

    class ObservedAgent(Agent):
        async def _acheckpoint_save(self, messages, *args, **kwargs):
            if kwargs.get("status") == "streaming":
                live.append(messages)
            if kwargs.get("status") == "completed":
                saved = messages._prefix.saved
                assert saved is not None
                count, digest = saved
                assert 0 < count < len(messages)
                expected = fingerprint_items(messages._owned_items, count)[0]
                assert digest.hexdigest() == expected
                if edit:
                    user = next(item for item in messages if item.get("role") == "user")
                    user["content"] = "Updated after inference"
                    assert messages._prefix.saved is None
                observed.append(messages._to_state()["items"])
            await super()._acheckpoint_save(messages, *args, **kwargs)

    model = Model.chat_completion("opencode-go/deepseek-v4.1-flash", max_tokens=4096)
    store = SQLiteCheckpointStore(str(tmp_path / "history.db"))
    try:
        agent = ObservedAgent(
            name="hash", model=model, checkpoint_store=store, config={"stream": True}
        )
        scope = ExecutionScope(namespace=agent.name, thread_id="live", run_id="first")
        async with asyncio.timeout(120):
            async for _ in agent.stream_events(
                "Explain the purpose of SQLite WAL in one sentence.", scope=scope
            ):
                pass
        state = store.load_state(agent.name, scope.thread_id, scope.run_id)
        assert state["status"] == "completed"
        assert observed == [state["messages"]["items"]]
        assert live[0].to_items() == observed[0]
        if not edit:
            saved = live[0]._prefix.saved
            assert saved is not None and saved[0] == len(observed[0])
            assert saved[1].hexdigest() == fingerprint_items(observed[0], 0)[1]
    finally:
        await model.aclose()
        store.close()


@pytest.mark.asyncio
async def test_sqlite_tool_checkpoint_seeds_next_stream(tmp_path, monkeypatch):
    from msgflux.nn.modules.agent.conversation import _StreamSnapshot

    saved = []

    def runtime_version() -> str:
        """Return the exact Python version of this running service."""
        import platform

        return platform.python_version()

    take = _StreamSnapshot.take

    def observe(handoff, messages, digest):
        snapshot = take(handoff, messages, digest)
        assert messages._stream_baseline is snapshot
        assert snapshot["items"] is not messages._owned_items
        assert all(a is b for a, b in zip(snapshot["items"], messages._owned_items))
        saved.append((digest, messages))
        return snapshot

    monkeypatch.setattr(_StreamSnapshot, "take", observe)
    model = Model.chat_completion("opencode-go/deepseek-v4.1-flash", max_tokens=4096)
    store = SQLiteCheckpointStore(str(tmp_path / "history.db"))
    try:
        agent = Agent(
            name="runtime",
            model=model,
            tools=[runtime_version],
            checkpoint_store=store,
            config={"stream": True},
        )
        scope = ExecutionScope(namespace=agent.name, thread_id="live", run_id="tool")
        async with asyncio.timeout(120):
            async for _ in agent.stream_events(
                "Call runtime_version once to check the service. Reply with just the version.",
                scope=scope,
            ):
                pass
        state = store.load_state(agent.name, scope.thread_id, scope.run_id)
        assert state["status"] == "completed"
        items = state["messages"]["items"]
        assert saved
        (count, digest), live = saved[-1]
        assert live._stream_baseline is None
        assert live.to_items() == items
        assert any(item["type"] == "function_call_output" for item in items[:count])
        assert digest.hexdigest() == fingerprint_items(items, count)[0]
    finally:
        await model.aclose()
        store.close()
