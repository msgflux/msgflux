"""Live cross-run SQLite reuse with OpenCode Go.

Set MSGFLUX_LIVE_SEGMENTED_HISTORY=1 and OPENCODE_GO_API_KEY to run.
This builds a real multi-turn history and may make dozens of billable requests.
"""

import asyncio
import inspect
import os

import pytest

from msgflux import Model
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores._json import fingerprint_items
from msgflux.data.stores._manifest import MANIFEST_PAGE_SIZE
from msgflux.data.stores.providers import sqlite
from msgflux.nn import Agent
from msgflux.nn.modules.agent.conversation import _StreamSnapshot
from msgflux.runtime.context import ExecutionScope


@pytest.mark.skipif(
    os.getenv("MSGFLUX_LIVE_SEGMENTED_HISTORY") != "1"
    or not os.getenv("OPENCODE_GO_API_KEY"),
    reason="Requires explicit opt-in and OpenCode Go credentials",
)
@pytest.mark.asyncio
async def test_stream_finalization_advances_segmented_history(tmp_path, monkeypatch):
    model = Model.chat_completion("opencode-go/deepseek-v4.1-flash", max_tokens=2048)
    store = SQLiteCheckpointStore(str(tmp_path / "history.db"))
    snapshots = []
    take = _StreamSnapshot.take

    def observe_snapshot(handoff, messages, saved):
        detached = handoff.items
        state = take(handoff, messages, saved)
        assert handoff.items is None
        assert state == messages._to_state()
        if state["items"] is detached:
            snapshots.append(len(detached))
            assert all(a is not b for a, b in zip(detached, messages._owned_items))
        return state

    monkeypatch.setattr(_StreamSnapshot, "take", observe_snapshot)
    full_hashes = []
    fingerprint = sqlite.fingerprint_state

    def observe_hash(items, count):
        full_hashes.append(len(items))
        return fingerprint(items, count)

    monkeypatch.setattr(sqlite, "fingerprint_state", observe_hash)
    starts = []
    write = store._store_message_entries

    def observe(namespace, thread, items, start, now, target):
        starts.append((start, len(items)))
        return write(namespace, thread, items, start, now, target)

    monkeypatch.setattr(store, "_store_message_entries", observe)
    try:
        agent = Agent(
            name="guide", model=model, checkpoint_store=store, config={"stream": True}
        )
        methods = inspect.getmembers(asyncio.AbstractEventLoop, inspect.isfunction)
        previous = None
        async with asyncio.timeout(900):
            for name, _ in methods:
                if name.startswith("_"):
                    continue
                scope = ExecutionScope(
                    namespace=agent.name, thread_id="asyncio", run_id=name
                )
                async for _ in agent.stream_events(
                    f"For an asyncio guide, explain loop.{name} in one short sentence.",
                    scope=scope,
                ):
                    pass
                start, size = starts[-1]
                if size <= MANIFEST_PAGE_SIZE:
                    continue
                state = store.load_state(agent.name, scope.thread_id, scope.run_id)
                assert state["status"] == "completed"
                items = state["messages"]["items"]
                history = store._last_history
                assert history.base.item_count == len(items) > size
                assert history.hash_state.hexdigest() == fingerprint_items(items, 0)[1]
                assert size in snapshots
                if previous is not None:
                    assert size not in full_hashes
                    assert start == len(previous)
                    assert items[:start] == previous
                    return
                assert size in full_hashes
                previous = items
        pytest.fail("Did not reach two consecutive segmented snapshots")
    finally:
        await model.aclose()
        store.close()
