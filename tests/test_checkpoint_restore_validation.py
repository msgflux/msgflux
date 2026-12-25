"""Malformed checkpoint timelines are rejected before Agent resume."""

from copy import deepcopy
from unittest.mock import AsyncMock, Mock

import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import InMemoryCheckpointStore, SQLiteCheckpointStore
from msgflux.exceptions import TaskPauseRequestedError
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime import ExecutionScope
from msgflux.runtime.service import (
    AgentService,
    AgentSession,
    ServiceRecoveryRequiredError,
    SQLiteServiceStore,
)


class _CountingModel:
    model_type = "chat_completion"

    def __init__(self):
        self.calls = 0

    def __call__(self, **_kwargs):
        self.calls += 1
        return _response(f"response {self.calls}")

    async def acall(self, **_kwargs):
        self.calls += 1
        return _response(f"response {self.calls}")


def _response(content):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add(content)
    response.reasoning = None
    response.metadata = {}
    return response


def _paused_history(run_id="run"):
    messages = ChatMessages(thread_id="thread", namespace="agent")
    messages.begin_turn(turn_id=run_id)
    messages.add_user("saved prompt")
    return messages


def _store_paused_checkpoint(store, *, run_id="run"):
    store.save_state(
        "agent",
        "thread",
        run_id,
        {
            "status": "paused",
            "messages": _paused_history(run_id)._to_state(),
            "runtime": {},
            "scope": {"run_id": run_id},
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "malformed_messages",
    [{"items": "corrupt"}, {"items": [None]}],
)
async def test_agent_rejects_malformed_checkpoint_before_model_call(
    asynchronous, malformed_messages
):
    store = InMemoryCheckpointStore()
    _store_paused_checkpoint(store)
    original_load = store.load_state
    model = _CountingModel()
    agent = Agent(name="agent", model=model, checkpoint_store=store)

    def corrupt_load(namespace, thread_id, run_id):
        state = original_load(namespace, thread_id, run_id)
        if state is not None and run_id == "run":
            state = deepcopy(state)
            state["messages"] = malformed_messages
        return state

    store.load_state = corrupt_load
    scope = ExecutionScope(thread_id="thread", namespace="agent", run_id="run")
    try:
        with pytest.raises(ValueError):
            if asynchronous:
                await agent.acall("ignored new input", scope=scope)
            else:
                agent("ignored new input", scope=scope)

        assert model.calls == 0
    finally:
        store.load_state = original_load
        await agent.aclose()

    saved = original_load("agent", "thread", "run")
    assert saved["status"] == "paused"
    assert any(
        item.get("content") == "saved prompt" for item in saved["messages"]["items"]
    )


def test_valid_empty_checkpoint_histories_remain_supported():
    validate = Agent._validated_checkpoint_messages

    assert validate({}) == {"items": []}
    assert validate({"messages": {}}) == {"items": []}
    assert validate({"messages": {"items": []}}) == {"items": []}
    with pytest.raises(ValueError, match="mapping"):
        validate({"messages": []})


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_agent_rejects_malformed_latest_history_before_continuing_thread(
    asynchronous,
):
    store = InMemoryCheckpointStore()
    _store_paused_checkpoint(store)
    original_latest = store.load_latest_run
    model = _CountingModel()
    agent = Agent(name="agent", model=model, checkpoint_store=store)

    def corrupt(state):
        state = deepcopy(state)
        state["messages"] = {"items": ["corrupt item"]}
        return state

    def corrupt_latest(namespace, thread_id):
        state = original_latest(namespace, thread_id)
        return corrupt(state) if state is not None else None

    store.load_latest_run = corrupt_latest
    scope = ExecutionScope(thread_id="thread", namespace="agent", run_id="new-run")
    try:
        with pytest.raises(ValueError, match="mappings"):
            if asynchronous:
                await agent.acall("new input", scope=scope)
            else:
                agent("new input", scope=scope)
        assert model.calls == 0
        assert store.load_state("agent", "thread", "new-run") is None
    finally:
        store.load_latest_run = original_latest
        await agent.aclose()


@pytest.mark.asyncio
async def test_service_refuses_malformed_checkpoint_before_resume_admission():
    checkpoints = InMemoryCheckpointStore()
    agent = Agent(name="agent", model=Mock(model_type="chat_completion"))
    agent.generator.aforward = AsyncMock(
        side_effect=[
            TaskPauseRequestedError("task", "pause before completion"),
            _response("must not execute"),
        ]
    )
    journal = SQLiteServiceStore()
    service = AgentService(store=journal)
    service.register(
        "main", lambda _thread: AgentSession(agent, checkpoint_store=checkpoints)
    )
    thread = await service.open_thread("main", thread_id="thread")
    original_load = checkpoints.load_state
    try:
        accepted = await service.prompt(
            thread.thread_id, "saved prompt", request_id="request"
        )
        paused = await service.wait(thread.thread_id, "request")
        assert paused.status == "paused"
        assert accepted.run_id == paused.run_id

        def corrupt_load(namespace, thread_id, run_id):
            state = original_load(namespace, thread_id, run_id)
            if state is not None and run_id == accepted.run_id:
                state = deepcopy(state)
                state["messages"] = {"items": "corrupt"}
            return state

        checkpoints.load_state = corrupt_load
        with pytest.raises(ServiceRecoveryRequiredError) as raised:
            await service.resume(thread.thread_id, "request")
        assert isinstance(raised.value.__cause__, ValueError)
        assert "Checkpoint messages `items` must be a list." in str(raised.value)
        assert service.receipt(thread.thread_id, "request").status == "paused"
        assert agent.generator.aforward.await_count == 1
    finally:
        checkpoints.load_state = original_load
        await service.aclose()
        journal.close()
        await agent.aclose()

    saved = original_load("agent", thread.thread_id, accepted.run_id)
    assert saved["status"] == "paused"
    assert any(
        item.get("content") == "saved prompt" for item in saved["messages"]["items"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("existing", [False, True])
async def test_continuation_checks_current_once_and_isolates_history(
    asynchronous, existing
):
    store = InMemoryCheckpointStore()
    agent = Agent(name="agent", model=_CountingModel(), checkpoint_store=store)
    history = _paused_history()._to_state()
    history["items"][0]["metadata"] = {"nested": [1]}
    latest = {"status": "completed", "messages": history}
    lookup = AsyncMock if asynchronous else Mock
    current = lookup(return_value=latest if existing else None)
    previous = lookup(return_value=latest)
    if asynchronous:
        store.aload_state, store.aload_latest_run = current, previous
        restore = agent._acontinue_thread_from_checkpoint
    else:
        store.load_state, store.load_latest_run = current, previous
        restore = agent._continue_thread_from_checkpoint

    try:
        empty = ChatMessages()
        result = restore(
            messages=empty,
            vars={},
            model_preference=None,
            thread_id="thread",
            run_id="next",
        )
        restored, _, _ = await result if asynchronous else result
        current.assert_called_once_with("agent", "thread", "next")
        if existing:
            previous.assert_not_called()
            assert restored is empty
        else:
            previous.assert_called_once_with("agent", "thread")
            restored[0]["metadata"]["nested"].append(2)
            assert history["items"][0]["metadata"] == {"nested": [1]}
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("event", ["pause", "fail", None])
async def test_resume_uses_only_indexed_last_turn(monkeypatch, asynchronous, event):
    store = InMemoryCheckpointStore()
    agent = Agent(name="agent", model=_CountingModel(), checkpoint_store=store)
    history = _paused_history("previous")
    history.end_turn()
    history.begin_turn(turn_id="run")
    if event:
        history.end_turn(event=event)
    store.save_state(
        "agent", "thread", "run", {"status": "paused", "messages": history._to_state()}
    )
    scope = ExecutionScope(thread_id="thread", namespace="agent", run_id="run")

    def reject_full_replay(_messages):
        raise AssertionError(
            "Restoring the latest turn should not replay the full history"
        )

    monkeypatch.setattr(ChatMessages, "turns", property(reject_full_replay))
    try:
        if asynchronous:
            result = await agent._atry_resume_from_checkpoint(None, scope=scope)
        else:
            result = agent._try_resume_from_checkpoint(None, scope=scope)
        restored = result["messages"]
        assert restored.get_active_turn()["turn_id"] == "run"
        assert restored[-1]["event"] == ("resume" if event else "start")
        assert len(restored) == len(history) + int(event is not None)
    finally:
        await agent.aclose()


@pytest.fixture
def sqlite_history(tmp_path):
    store = SQLiteCheckpointStore(tmp_path / "restore.db")
    messages = ChatMessages(thread_id="thread", namespace="agent")
    messages.metadata = {"tags": ["saved"]}
    messages.begin_turn(turn_id="run")
    for _ in range(2):
        messages.append(
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "text", "text": "saved"}],
                "metadata": {"nested": [1]},
            }
        )
    messages.end_turn(event="pause")
    store.save_state(
        "agent",
        "thread",
        "run",
        {
            "status": "paused",
            "messages": messages._to_state(),
            "runtime": {},
        },
    )
    try:
        yield store
    finally:
        store.close()


async def _restore_history(agent, *, resume, asynchronous):
    if resume:
        scope = ExecutionScope(thread_id="thread", namespace="agent", run_id="run")
        if asynchronous:
            result = await agent._atry_resume_from_checkpoint(None, scope=scope)
        else:
            result = agent._try_resume_from_checkpoint(None, scope=scope)
        return result["messages"]

    kwargs = {
        "messages": ChatMessages(),
        "vars": {},
        "model_preference": None,
        "thread_id": "thread",
        "run_id": "next",
    }
    if asynchronous:
        result = await agent._acontinue_thread_from_checkpoint(**kwargs)
    else:
        result = agent._continue_thread_from_checkpoint(**kwargs)
    return result[0]


def _mutate_restored_history(history):
    history[1]["content"][0]["text"] = "changed"
    history[1]["metadata"]["nested"].append(2)
    history.metadata["tags"].append("changed")


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("resume", [False, True])
async def test_sqlite_transfers_fresh_history_without_aliasing(
    sqlite_history, monkeypatch, asynchronous, resume
):
    store = sqlite_history
    agent = Agent(name="agent", model=_CountingModel(), checkpoint_store=store)
    before = store.load_state("agent", "thread", "run")
    # The two occurrences share one serialized payload but need separate values.
    assert (
        store._conn.execute("SELECT COUNT(*) FROM checkpoint_message_items").fetchone()[
            0
        ]
        == 3
    )
    hydrate = ChatMessages._hydrate_state
    transfers = []

    def check_transfer(self, state, **kwargs):
        hydrate(self, state, **kwargs)
        transfers.append(
            self._items is state["items"] and self.metadata is state["metadata"]
        )

    monkeypatch.setattr(ChatMessages, "_hydrate_state", check_transfer)
    try:
        first = await _restore_history(agent, resume=resume, asynchronous=asynchronous)
        second = await _restore_history(agent, resume=resume, asynchronous=asynchronous)
        assert transfers == [True, True]
        _mutate_restored_history(first)
        assert first[2] == before["messages"]["items"][2]
        assert second[1] == before["messages"]["items"][1]
        assert second.metadata == before["messages"]["metadata"]
        assert store.load_state("agent", "thread", "run") == before
        assert first[-1]["event"] == ("resume" if resume else "pause")
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_sqlite_stream_snapshot_shares_only_private_restored_items(
    sqlite_history,
):
    agent = Agent(name="agent", model=_CountingModel(), checkpoint_store=sqlite_history)
    try:
        messages = await _restore_history(agent, resume=False, asynchronous=True)
        count = len(messages)
        messages.add_user("next")
        snapshot = messages._share_checkpoint_items()
        assert snapshot is not None
        assert snapshot is not messages._owned_items
        assert messages._shared_count == count
        assert snapshot[1] is messages._owned_items[1]
        assert snapshot[-1] is not messages._owned_items[-1]
        expected = deepcopy(snapshot)
        suffix = messages[-1]
        suffix["content"] = "new suffix"
        _mutate_restored_history(messages)
        assert snapshot == expected
        assert messages[-1] is suffix
        assert messages._share_checkpoint_items() is None
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["instance", "class", "async", "validator"])
async def test_sqlite_borrowed_snapshot_remains_isolated(
    sqlite_history, monkeypatch, source
):
    store = sqlite_history
    agent = Agent(name="agent", model=_CountingModel(), checkpoint_store=store)
    borrowed = store.load_state("agent", "thread", "run")
    expected = deepcopy(borrowed)
    if source == "instance":
        monkeypatch.setattr(store, "load_latest_run", Mock(return_value=borrowed))
    elif source == "class":
        monkeypatch.setattr(SQLiteCheckpointStore, "load_state", lambda *_: borrowed)
    elif source == "async":
        monkeypatch.setattr(
            store, "aload_state", AsyncMock(return_value=borrowed), raising=False
        )
    else:

        def retain(state):
            nonlocal borrowed
            borrowed = state

        monkeypatch.setattr(agent, "_validate_checkpoint_command_receipts", retain)
    try:
        restored = await _restore_history(
            agent, resume=source != "instance", asynchronous=source == "async"
        )
        _mutate_restored_history(restored)
        assert borrowed == expected
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("borrowed", [False, True])
async def test_observation_only_takes_ownership_of_fresh_history(
    sqlite_history, monkeypatch, borrowed
):
    store = sqlite_history
    agent = Agent(name="agent", model=_CountingModel(), checkpoint_store=store)
    state = store.load_latest_run("agent", "thread")
    expected = deepcopy(state)
    if borrowed:
        monkeypatch.setattr(store, "load_latest_run", Mock(return_value=state))
    hydrate = ChatMessages._hydrate_state
    sources = []

    def track(self, data, **kwargs):
        sources.append(data)
        hydrate(self, data, **kwargs)

    monkeypatch.setattr(ChatMessages, "_hydrate_state", track)
    try:
        history = agent._load_observation_messages("thread", None)
        (source,) = sources
        assert (history._items is source["items"]) is not borrowed
        assert (history.metadata is source["metadata"]) is not borrowed
        _mutate_restored_history(history)
        assert state == expected
        assert store.load_latest_run("agent", "thread") == expected
    finally:
        await agent.aclose()
