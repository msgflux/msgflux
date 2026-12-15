"""Opt in with MSGFLUX_LIVE_REASONING=1 and OPENCODE_GO_API_KEY.

Runs a real streamed DeepSeek request through the Agent and SQLite checkpoints.
"""

import asyncio
import os

import pytest

from msgflux import Model
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime.context import ExecutionScope
from msgflux.runtime.events import EventType


@pytest.mark.skipif(
    os.getenv("MSGFLUX_LIVE_REASONING") != "1" or not os.getenv("OPENCODE_GO_API_KEY"),
    reason="Requires explicit opt-in and OpenCode Go credentials",
)
@pytest.mark.asyncio
async def test_reasoning_arrives_before_classification_and_is_not_replayed(tmp_path):
    responses = []

    class ObservedAgent(Agent):
        async def _await_stream_response_type(self, model_response):
            responses.append(model_response)
            await super()._await_stream_response_type(model_response)

    model = Model.chat_completion("opencode-go/deepseek-v4.1-flash", max_tokens=4096)
    store = SQLiteCheckpointStore(str(tmp_path / "history.db"))
    try:
        agent = ObservedAgent(
            name="reasoning",
            model=model,
            checkpoint_store=store,
            config={"stream": True},
        )
        scope = ExecutionScope(namespace=agent.name, thread_id="live", run_id="first")
        received = []
        early = False
        async with asyncio.timeout(120):
            async for event in agent.stream_events(
                "Explain the difference between asyncio.shield and asyncio.wait_for. "
                "Include a short runnable Python example.",
                scope=scope,
            ):
                if event.type == EventType.REASONING_DELTA:
                    early |= not responses[0]._response_type_event.is_set()
                    received.append(event.data["delta"])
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
