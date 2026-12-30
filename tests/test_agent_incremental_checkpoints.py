"""Agent automatic incremental checkpoint writes.

These tests exercise the public Agent flow and the conversation save path with
the built-in append-capable stores. They intentionally avoid instrumenting
``commit_state`` in positive cases because that correctly disables automatic
appends; ``append_state`` instrumentation does not.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from msgspec.structs import replace

from msgflux._private.checkpoint_write import (
    commit_tracker,
    invalidate_tracker,
    plan_append,
    seed_tracker,
)
from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import (
    CheckpointConflictError,
    InMemoryCheckpointStore,
    SQLiteCheckpointStore,
)
from msgflux.models.response import ModelResponse
from msgflux.models.tool_call_agg import ToolCallAggregator
from msgflux.nn import Agent
from msgflux.runtime import (
    AgentRun,
    ExecutionScope,
    agent_run_context,
    execution_context,
)

NS, THREAD, RUN = "main", "thread", "run"


def _tool_call(call_id: str, value: int) -> ModelResponse:
    calls = ToolCallAggregator()
    calls.process(0, call_id, "echo", f'{{"value":{value}}}')
    response = ModelResponse()
    response.set_response_type("tool_call")
    response.add(calls)
    response.reasoning = None
    response.metadata = {}
    return response


def _text(value: str) -> ModelResponse:
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add(value)
    response.reasoning = None
    response.metadata = {}
    return response


def _make_agent(store, effects):
    def echo(value: int) -> str:
        """Echo one value through the tool loop."""
        effects.append(value)
        return f"echo-{value}"

    model = Mock()
    model.model_type = "chat_completion"
    return Agent(name=NS, model=model, tools=[echo], checkpoint_store=store)


def _record_appends(store):
    calls = []
    original = store.append_state

    def record(namespace, thread_id, run_id, items, **kwargs):
        calls.append(
            {
                "run_id": run_id,
                "delta": len(items),
                "count": kwargs["base"].item_count,
                "revision": kwargs["base"].revision,
            }
        )
        return original(namespace, thread_id, run_id, items, **kwargs)

    store.append_state = record
    return calls


def _scope(run_id: str = RUN) -> ExecutionScope:
    return ExecutionScope(namespace=NS, thread_id=THREAD, run_id=run_id)


def _history() -> ChatMessages:
    messages = ChatMessages(namespace=NS, thread_id=THREAD)
    messages.begin_turn(turn_id=RUN)
    messages.append({"role": "user", "content": "begin"})
    return messages


def _task_handle(run_id: str = RUN):
    return SimpleNamespace(
        task_id=run_id,
        forward_messages=lambda *_: None,
        ack_messages=lambda *_: None,
    )


class _ManualRun:
    def __init__(self, store, *, asynchronous=False, task_handle=None):
        self.store = store
        self.asynchronous = asynchronous
        self.task_handle = task_handle
        self.agent = _make_agent(store, [])
        self.messages = _history()
        self.run = AgentRun(namespace=NS, thread_id=THREAD, run_id=RUN)
        self.scope = _scope()
        self.original_append = store.append_state
        self.appends = _record_appends(store)

    def _save(self, status="running", **kwargs):
        if self.asynchronous:
            asyncio.run(
                self.agent._acheckpoint_save(self.messages, {}, status=status, **kwargs)
            )
        else:
            self.agent._checkpoint_save(self.messages, {}, status=status, **kwargs)

    def save(self, status="running", **kwargs):
        with (
            execution_context(scope=self.scope, task_handle=self.task_handle),
            agent_run_context(self.run),
        ):
            self._save(status=status, **kwargs)

    def state(self):
        return self.store.load_state(NS, THREAD, RUN)

    def revision(self):
        return self.state()["_checkpoint"]["revision"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_agent_appends_after_a_single_full_seed(checkpoint_store, asynchronous):
    rounds = 12
    effects = []
    agent = _make_agent(checkpoint_store, effects)
    appends = _record_appends(checkpoint_store)
    history = ChatMessages()
    responses = [_tool_call(f"call_{i}", i) for i in range(rounds)] + [_text("done")]
    if asynchronous:
        agent.generator.aforward = AsyncMock(side_effect=responses)
        result = asyncio.run(agent.acall("go", messages=history, scope=_scope()))
    else:
        agent.generator.forward = Mock(side_effect=responses)
        result = agent("go", messages=history, scope=_scope())

    assert result == "done"
    assert effects == list(range(rounds))
    state = checkpoint_store.load_state(NS, THREAD, RUN)
    revision = state["_checkpoint"]["revision"]
    item_count = len(state["messages"]["items"])
    assert state["messages"]["items"] == history._to_state()["items"]
    assert (
        sum(
            item.get("type") == "function_call_output"
            for item in state["messages"]["items"]
        )
        == rounds
    )

    # One full seed, then only deltas. The completed checkpoint may fall back
    # once when a terminal control key such as task_result first appears.
    assert len(appends) >= rounds
    full_commits = revision - len(appends)
    assert 1 <= full_commits <= 2
    assert appends[0]["count"] < item_count
    assert all(0 < call["delta"] < item_count for call in appends)
    assert all(call["run_id"] == RUN for call in appends)
    # Each append owns exactly the suffix after the previous committed count.
    assert all(
        previous["count"] + previous["delta"] == following["count"]
        for previous, following in pairwise(appends)
    )
    assert appends[-1]["count"] + appends[-1]["delta"] == item_count

    if isinstance(checkpoint_store, SQLiteCheckpointStore):
        with sqlite3.connect(checkpoint_store.path) as conn:
            rows = conn.execute(
                "SELECT COUNT(*) FROM checkpoint_commits "
                "WHERE namespace=? AND thread_id=? AND run_id=?",
                (NS, THREAD, RUN),
            ).fetchone()[0]
        assert rows == revision


@pytest.mark.parametrize("asynchronous", [False, True])
def test_prefix_mutation_falls_back_and_reseeds(checkpoint_store, asynchronous):
    manual = _ManualRun(checkpoint_store, asynchronous=asynchronous)
    manual.save()
    assert manual.run._checkpoint_tracker is not None
    seed_revision = manual.revision()

    manual.messages.append({"role": "assistant", "content": "first"})
    manual.save()
    assert len(manual.appends) == 1
    assert manual.revision() == seed_revision + 1

    manual.messages[1]["content"] = "mutated prefix"
    manual.messages.append({"role": "user", "content": "next"})
    mutation_revision = manual.revision()
    manual.save()
    assert len(manual.appends) == 1  # full fallback, no append
    assert manual.revision() == mutation_revision + 1
    assert manual.state()["messages"]["items"][1]["content"] == "mutated prefix"
    assert manual.run._checkpoint_tracker is not None

    manual.messages.append({"role": "assistant", "content": "after reseed"})
    manual.save()
    assert len(manual.appends) == 2
    assert manual.appends[-1]["count"] >= 3


def test_plan_rejects_scope_routing_and_revision_mismatch():
    store = InMemoryCheckpointStore()
    state = {
        "status": "running",
        "messages": {
            "items": [{"item_id": "itm_1", "role": "user", "content": "one"}],
            "metadata": {},
            "thread_id": THREAD,
            "namespace": NS,
        },
    }
    committed = store.commit_state(NS, THREAD, RUN, state, expected_revision=0)
    tracker = seed_tracker(committed.base, committed.state)
    run = AgentRun(namespace=NS, thread_id=THREAD, run_id=RUN, revision=1)

    def plan(**overrides):
        values = {"namespace": NS, "thread_id": THREAD, "run_id": RUN}
        values.update(overrides)
        return plan_append(store, run, state, tracker, **values)

    assert plan() is not None
    assert plan(namespace="other") is None
    assert plan(thread_id="other") is None
    assert plan(run_id="other") is None
    assert (
        plan_append(
            InMemoryCheckpointStore(),
            run,
            state,
            tracker,
            namespace=NS,
            thread_id=THREAD,
            run_id=RUN,
        )
        is None
    )
    run.revision = 2
    assert plan() is None


def test_removed_control_key_falls_back_to_full_commit(checkpoint_store):
    manual = _ManualRun(checkpoint_store, task_handle=_task_handle())
    manual.messages.append({"role": "assistant", "content": "work"})
    manual.save(status="completed", task_result={"ok": True})
    assert "task_result" in manual.state()
    assert manual.run._checkpoint_tracker is not None

    manual.messages.append({"role": "user", "content": "follow up"})
    before_revision = manual.revision()
    before_appends = len(manual.appends)
    manual.save(status="running")
    assert len(manual.appends) == before_appends
    assert manual.revision() == before_revision + 1
    assert "task_result" not in manual.state()
    assert manual.run._checkpoint_tracker is not None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_non_json_item_uses_full_commit_and_disables_tracking(
    checkpoint_store, asynchronous
):
    manual = _ManualRun(checkpoint_store, asynchronous=asynchronous)
    manual.save()
    manual.messages.append({"role": "assistant", "content": "plain"})
    manual.save()
    assert len(manual.appends) == 1

    manual.messages.append({"role": "user", "content": b"opaque"})
    before_revision = manual.revision()
    before_appends = len(manual.appends)
    manual.save()
    assert len(manual.appends) == before_appends
    assert manual.revision() == before_revision + 1
    assert manual.run._checkpoint_tracker is None

    # Tracking stays disabled, so the next save also keeps the full contract.
    manual.messages.append({"role": "assistant", "content": "after"})
    revision = manual.revision()
    manual.save()
    assert len(manual.appends) == before_appends
    assert manual.revision() == revision + 1


@pytest.mark.parametrize("case", ["metadata", "control", "scope", "runtime_extension"])
def test_non_json_candidate_control_or_container_uses_full_commit(
    checkpoint_store, case
):
    manual = _ManualRun(checkpoint_store)
    manual.save()
    manual.messages.append({"role": "assistant", "content": "delta"})
    if case == "metadata":
        manual.messages.metadata["opaque"] = b"legacy bytes metadata"
    elif case == "runtime_extension":
        manual.run.set_extension("opaque", b"legacy bytes extension")
    else:
        original = manual.agent._build_checkpoint_state

        def patched(*args, **kwargs):
            state = original(*args, **kwargs)
            if case == "scope":
                state["scope"]["opaque"] = b"legacy bytes scope"
            else:
                state["opaque"] = b"legacy bytes control"
            return state

        manual.agent._build_checkpoint_state = patched

    before_revision = manual.revision()
    before_appends = len(manual.appends)
    manual.save()
    assert len(manual.appends) == before_appends
    assert manual.revision() == before_revision + 1
    assert manual.run._checkpoint_tracker is None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_late_full_commit_seed_does_not_overwrite_newer_tracker(
    checkpoint_store, monkeypatch, asynchronous
):
    import msgflux.nn.modules.agent.conversation as conversation_module

    manual = _ManualRun(checkpoint_store, asynchronous=asynchronous)
    original = conversation_module.tracker_from_commit
    installed = []

    def delayed(committed, store, **kwargs):
        replacement = original(committed, store, **kwargs)
        assert replacement is not None
        newer = replace(
            replacement,
            base=replace(replacement.base, revision=replacement.base.revision + 1),
        )
        # Simulate a receipt publishing a newer tracker while the seed hashes.
        commit_tracker(manual.run, None, newer, newer.base.revision)
        installed.append(newer)
        return replacement

    monkeypatch.setattr(conversation_module, "tracker_from_commit", delayed)
    manual.save()
    assert installed
    assert manual.run._checkpoint_tracker is installed[0]
    assert manual.run.revision == installed[0].base.revision


@pytest.mark.parametrize("asynchronous", [False, True])
def test_late_append_ack_does_not_overwrite_newer_tracker(
    checkpoint_store, monkeypatch, asynchronous
):
    import msgflux.nn.modules.agent.conversation as conversation_module

    manual = _ManualRun(checkpoint_store, asynchronous=asynchronous)
    manual.save()
    seed_tracker_value = manual.run._checkpoint_tracker
    assert seed_tracker_value is not None
    manual.messages.append({"role": "assistant", "content": "delta"})
    original = conversation_module.accept_append
    installed = []

    def delayed(plan, tail):
        replacement = original(plan, tail)
        assert replacement is not None
        newer = replace(
            replacement,
            base=replace(replacement.base, revision=replacement.base.revision + 1),
        )
        # Simulate a receipt publishing a newer tracker before the ack is stored.
        commit_tracker(manual.run, seed_tracker_value, newer, newer.base.revision)
        installed.append(newer)
        return replacement

    monkeypatch.setattr(conversation_module, "accept_append", delayed)
    manual.save()
    assert installed
    assert manual.run._checkpoint_tracker is installed[0]
    assert manual.run.revision == installed[0].base.revision


@pytest.mark.parametrize("asynchronous", [False, True])
def test_append_failure_propagates_without_full_retry(checkpoint_store, asynchronous):
    manual = _ManualRun(checkpoint_store, asynchronous=asynchronous)
    manual.save()
    manual.messages.append({"role": "assistant", "content": "delta"})
    revision = manual.revision()
    failure = OSError("append rejected")
    attempts = []

    def fail(*args, **kwargs):
        attempts.append(args)
        raise failure

    checkpoint_store.append_state = fail
    with pytest.raises(OSError) as raised:
        manual.save()
    assert raised.value is failure
    assert len(attempts) == 1
    assert manual.revision() == revision
    assert manual.run._checkpoint_tracker is None

    # The existing failure path can still full-save a repair without retrying
    # the failed append in the same call.
    manual.messages.append({"role": "user", "content": "repair"})
    checkpoint_store.append_state = manual.original_append
    restored_appends = _record_appends(checkpoint_store)
    manual.save(status="failed")
    assert restored_appends == []
    assert manual.revision() == revision + 1
    assert manual.run._checkpoint_tracker is not None


def test_commit_tracker_cas_and_revision_monotonic():
    run = AgentRun(namespace=NS, thread_id=THREAD, run_id=RUN, revision=1)
    old = SimpleNamespace(base=SimpleNamespace(revision=1))
    newer = SimpleNamespace(base=SimpleNamespace(revision=2))
    late = SimpleNamespace(base=SimpleNamespace(revision=1))
    run._checkpoint_tracker = old

    assert commit_tracker(run, old, newer, 2) is True
    assert run._checkpoint_tracker is newer
    assert run.revision == 2

    # A late ack from the old tracker cannot overwrite or regress the newer one.
    assert commit_tracker(run, old, late, 1) is False
    assert run._checkpoint_tracker is newer
    assert run.revision == 2
    assert invalidate_tracker(run, old) is False
    assert run._checkpoint_tracker is newer
    assert invalidate_tracker(run, newer) is True
    assert run._checkpoint_tracker is None
    assert run.revision == 2

    # A tracker whose base disagrees with the acknowledged revision is not
    # installed, even when the identity still matches.
    fresh = AgentRun(namespace=NS, thread_id=THREAD, run_id=RUN)
    assert commit_tracker(fresh, None, old, 2) is True
    assert fresh._checkpoint_tracker is None
    assert fresh.revision == 2


def test_stale_append_base_propagates_conflict_without_full_retry(tmp_path):
    path = str(tmp_path / "append-cas.db")
    writer = SQLiteCheckpointStore(path)
    other = SQLiteCheckpointStore(path)
    try:
        manual = _ManualRun(writer)
        manual.save()
        manual.messages.append({"role": "assistant", "content": "delta"})
        before_revision = manual.revision()

        replacement = other.load_state(NS, THREAD, RUN)
        replacement["_checkpoint"]["stream_id"] = "other-stream"
        other.save_state(NS, THREAD, RUN, replacement)

        with pytest.raises(CheckpointConflictError):
            manual.save()
        state = writer.load_state(NS, THREAD, RUN)
        assert state["_checkpoint"]["revision"] == before_revision
        assert state["_checkpoint"]["stream_id"] == "other-stream"
    finally:
        writer.close()
        other.close()


def test_late_commit_wrapper_is_honored_and_can_be_removed(
    checkpoint_store, monkeypatch
):
    manual = _ManualRun(checkpoint_store)
    manual.save()
    manual.messages.append({"role": "assistant", "content": "one"})
    manual.save()
    assert len(manual.appends) == 1

    original = checkpoint_store.commit_state
    wrapped = []

    def wrapper(*args, **kwargs):
        wrapped.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(checkpoint_store, "commit_state", wrapper)
    assert checkpoint_store.supports_agent_incremental is False
    manual.messages.append({"role": "user", "content": "wrapped"})
    manual.save()
    assert len(wrapped) == 1
    assert len(manual.appends) == 1
    assert manual.run._checkpoint_tracker is None

    monkeypatch.setattr(checkpoint_store, "commit_state", original)
    assert checkpoint_store.supports_agent_incremental is True
    manual.messages.append({"role": "assistant", "content": "reseeding"})
    manual.save()  # Full commit because the custom commit cleared the tracker.
    assert len(manual.appends) == 1
    manual.messages.append({"role": "user", "content": "incremental again"})
    manual.save()
    assert len(manual.appends) == 2


def test_subclass_commit_override_never_bypasses(checkpoint_store, tmp_path):
    class CustomStore(type(checkpoint_store)):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.commits = 0

        def commit_state(self, *args, **kwargs):
            self.commits += 1
            return super().commit_state(*args, **kwargs)

    store = (
        CustomStore(str(tmp_path / "custom.db"))
        if isinstance(checkpoint_store, SQLiteCheckpointStore)
        else CustomStore()
    )
    try:
        assert store.supports_agent_incremental is False
        manual = _ManualRun(store)
        manual.save()
        manual.messages.append({"role": "assistant", "content": "one"})
        manual.save()
        manual.messages.append({"role": "user", "content": "two"})
        manual.save()
        assert manual.appends == []
        assert store.commits == 3
        assert (
            manual.state()["messages"]["items"] == manual.messages._to_state()["items"]
        )
    finally:
        if hasattr(store, "close"):
            store.close()


def test_tracker_is_ephemeral_and_run_local():
    run = AgentRun(namespace=NS, thread_id=THREAD, run_id=RUN)
    run._checkpoint_tracker = object()
    durable = run.durable_state()
    assert "_checkpoint_tracker" not in durable
    assert "_checkpoint_tracker" not in repr(run)
    assert run == AgentRun(namespace=NS, thread_id=THREAD, run_id=RUN)
    assert AgentRun.from_durable_state(durable)._checkpoint_tracker is None


def test_interleaved_runs_keep_independent_trackers(checkpoint_store):
    first = _ManualRun(checkpoint_store)
    second = AgentRun(namespace=NS, thread_id=THREAD, run_id="second")
    second_history = ChatMessages(namespace=NS, thread_id=THREAD)
    second_history.begin_turn(turn_id="second")
    second_history.append({"role": "user", "content": "second seed"})

    first.save()
    with execution_context(scope=_scope("second")), agent_run_context(second):
        first.agent._checkpoint_save(second_history, {}, status="running")
    assert first.run._checkpoint_tracker is not None
    assert second._checkpoint_tracker is not None
    assert first.run._checkpoint_tracker.base.run_id == RUN
    assert second._checkpoint_tracker.base.run_id == "second"

    first.messages.append({"role": "assistant", "content": "first delta"})
    first.save()
    with execution_context(scope=_scope("second")), agent_run_context(second):
        second_history.append({"role": "assistant", "content": "second delta"})
        first.agent._checkpoint_save(second_history, {}, status="running")

    assert [call["run_id"] for call in first.appends] == [RUN, "second"]
    assert first.state()["_checkpoint"]["revision"] == 2
    second_state = checkpoint_store.load_state(NS, THREAD, "second")
    assert second_state["_checkpoint"]["revision"] == 2
    assert second_state["messages"]["items"][-1]["content"] == "second delta"


@pytest.mark.parametrize("asynchronous", [False, True])
def test_append_detaches_history_before_dispatch(
    checkpoint_store, monkeypatch, asynchronous
):
    import msgflux.chat_messages as chat

    manual = _ManualRun(checkpoint_store, asynchronous=asynchronous)
    history = manual.messages
    history[1]["metadata"] = {"inner": ["before"]}
    history.metadata["tags"] = ["seed"]
    manual.save()
    history.add_assistant("answer")
    history[-1]["metadata"] = {"inner": ["delta"]}
    expected = history._to_state()
    copied = []
    original = chat.copy_history

    def record(value, **kwargs):
        if value is history._items:
            copied.append(value)
        return original(value, **kwargs)

    dispatch = checkpoint_store.append_state

    def edit_during_write(*args, **kwargs):
        history[1]["metadata"]["inner"].append("later")
        history[-1]["metadata"]["inner"].append("later")
        history.metadata["tags"].append("later")
        return dispatch(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(chat, "copy_history", record)
        patch.setattr(checkpoint_store, "append_state", edit_during_write)
        manual.save()
    assert bool(copied) is asynchronous
    assert manual.appends[-1]["delta"] == 1
    assert manual.state()["messages"] == expected
    # A later save detects both nested edits and performs a full replacement.
    manual.save()
    assert len(manual.appends) == 1
    assert manual.state()["messages"] == history._to_state()


def test_exposed_async_append_plan_runs_in_worker_and_detaches_fallback(
    checkpoint_store, monkeypatch
):
    from msgflux.nn.modules.agent import conversation

    manual = _ManualRun(checkpoint_store, asynchronous=True)
    history = manual.messages
    history[1]["metadata"] = {"inner": ["before"]}
    manual.save()
    history.add_assistant("answer")
    calls = []
    original = conversation.plan_append

    def record(*args, **kwargs):
        calls.append(
            (
                threading.current_thread(),
                args[2]["messages"]["items"] is history._owned_items,
                kwargs.get("owner"),
            )
        )
        return original(*args, **kwargs)

    main_thread = threading.current_thread()
    monkeypatch.setattr(conversation, "plan_append", record)
    manual.save()
    assert calls
    assert all(thread is not main_thread for thread, _, _ in calls)
    assert all(not borrowed and owner is None for _, borrowed, owner in calls)
    assert manual.appends[-1]["delta"] == 1
    assert manual.state()["messages"]["items"][-1]["content"] == "answer"

    history[1]["content"] = "edited prefix"
    history.add_user("next")
    calls.clear()
    manual.save()
    assert calls and all(thread is not main_thread for thread, _, _ in calls)
    assert len(manual.appends) == 1
    assert manual.state()["messages"]["items"][1]["content"] == "edited prefix"


@pytest.mark.parametrize("custom", ["serializer", "builder"])
def test_custom_snapshot_hooks_keep_detached_history(checkpoint_store, custom):
    manual = _ManualRun(checkpoint_store)
    manual.save()
    captured = []
    if custom == "serializer":
        serialize = manual.messages._to_state

        def capture():
            state = serialize()
            captured.append(state)
            return state

        manual.messages._to_state = capture
    else:
        build = manual.agent._build_checkpoint_state

        def capture_build(messages, *, status, task_result):
            state = build(messages, status=status, task_result=task_result)
            captured.append(state["messages"])
            return state

        manual.agent._build_checkpoint_state = capture_build

    manual.messages.add_assistant("answer")
    manual.save()
    assert len(captured) == 1
    manual.messages[1]["content"] = "edited"
    manual.messages[-1]["content"] = "edited"
    assert captured[0] == manual.state()["messages"]


def test_scope_reference_survives_incremental_append(checkpoint_store):
    from msgflux.runtime import ContextScopeController

    manual = _ManualRun(checkpoint_store)
    ctl = ContextScopeController()
    ctl.open(manual.messages, "research")
    manual.save()
    manual.messages.add_assistant("temporary work")
    manual.save()
    assert manual.appends[-1]["delta"] == 1
    restored = ChatMessages()
    restored._hydrate_state(manual.state()["messages"])
    ctl.restore(restored).close(restored, summary="result")
    assert "temporary work" not in str(restored._to_state())
    assert restored[-1]["content"] == "result"


@pytest.mark.parametrize("asynchronous", [True, False])
@pytest.mark.parametrize("restore", [True, False])
def test_owned_prefix_hashes_only_delta(
    checkpoint_store, monkeypatch, asynchronous, restore
):
    from msgflux._private.response_metadata import attach_response_metadata
    from msgflux.data.stores import _json

    manual = _ManualRun(checkpoint_store, asynchronous=asynchronous)
    history = manual.messages
    history.add_user([{"type": "text", "text": "earlier"}])
    if restore:
        history._hydrate_state(history._to_state(), take_ownership=True)
    manual.save()
    history.add_assistant("first")
    manual.save()
    seen = []
    encode = _json.encode_canonical_json

    def record(item):
        seen.append(item["item_id"])
        return encode(item)

    with monkeypatch.context() as patch:
        patch.setattr(_json, "encode_canonical_json", record)
        history.add_assistant("second")
        attach_response_metadata(
            history, {"usage": {"output_tokens": 4}}, after_index=len(history) - 1
        )
        manual.save()
        manual.save()
    items = history.to_items()
    assert seen == [items[-1]["item_id"]]
    assert manual.run._checkpoint_tracker.digest == _json.fingerprint_items(items, 0)[1]
    assert manual.state()["messages"]["items"] == items
    # Annotating an already-hashed item changes the stored prefix.
    attach_response_metadata(history, {"usage": {"output_tokens": 5}}, after_index=0)
    count = len(manual.appends)
    manual.save()
    assert len(manual.appends) == count
    assert manual.state()["messages"]["items"] == history.to_items()


@pytest.mark.parametrize("asynchronous", [True, False])
def test_utf8_hashing_follows_history_ownership(tmp_path, monkeypatch, asynchronous):
    from msgflux.data.stores import _json

    store = SQLiteCheckpointStore(tmp_path / "unicode.db")
    try:
        manual = _ManualRun(store, asynchronous=asynchronous)
        history = manual.messages
        text = "ação" * 2048
        history.add_user([{"type": "text", "text": text}])
        observed = []
        encode = _json.encode_canonical_json

        def record(item):
            if item.get("role") == "user" and isinstance(item.get("content"), list):
                observed.append(item["content"][0]["text"] is text)
            return encode(item)

        monkeypatch.setattr(_json, "encode_canonical_json", record)
        manual.save()
        assert observed == [False]
        history.add_assistant("first")
        manual.save()
        assert observed == [False]
        alias = history[2]["content"][0]
        assert alias["text"] is text
        for i in range(2):
            history.add_assistant(str(i))
            manual.save()
        assert observed == [False, True, True]
        assert len(manual.appends) == 3
        alias["text"] = "edit"
        manual.save()
        assert len(manual.appends) == 3
        assert manual.state()["messages"]["items"] == history.to_items()
    finally:
        store.close()


@pytest.mark.parametrize("access", ["index", "slice", "iterator", "raw", "opaque"])
def test_delayed_alias_edit_after_multiple_appends(checkpoint_store, access):
    manual = _ManualRun(checkpoint_store)
    history = manual.messages
    content = [{"type": "text", "text": "before"}]

    class Borrowed:
        def __deepcopy__(self, memo):
            return content

    history.append(
        {"role": "user", "content": Borrowed() if access == "opaque" else content}
    )
    manual.save()
    history.add_assistant("first")
    manual.save()
    if access == "index":
        alias = history[2]
    elif access == "slice":
        alias = history[2:3][0]
    elif access == "iterator":
        alias = list(history)[2]
    elif access == "raw":
        alias = history._items[2]
    else:
        alias = {"content": content}
    for i in range(3):
        history.add_assistant(f"delta {i}")
        manual.save()
    count = len(manual.appends)
    alias["content"][0]["text"] = "after"
    manual.save()
    assert len(manual.appends) == count
    assert manual.state()["messages"]["items"][2]["content"][0]["text"] == "after"


@pytest.mark.parametrize("operation", ["replace", "insert", "reorder", "truncate"])
def test_changed_owned_prefix_forces_snapshot(checkpoint_store, operation):
    manual = _ManualRun(checkpoint_store)
    manual.save()
    history = manual.messages
    history.add_assistant("first")
    manual.save()
    item = {"role": "user", "content": "changed"}
    if operation == "replace":
        history[1] = item
    elif operation == "insert":
        history.insert(1, item)
    elif operation == "reorder":
        history._items[1:] = reversed(history._items[1:])
    else:
        history._items.pop()
    history.add_assistant("second")
    manual.save()
    assert len(manual.appends) == 1
    assert manual.state()["messages"]["items"] == history.to_items()


def _private_stream_history(*, tool=False):
    from msgflux.data.stores._json import fingerprint_state

    messages = _history()
    messages.add_assistant("earlier")
    if tool:
        messages.add_tool("call", "result")
    items = messages._owned_items
    messages._prefix.saved = (len(items), fingerprint_state(items, 0)[1])
    snapshot = messages._to_state()
    settled = messages._copy_for_stream()
    settled._prefix.stream_count = len(items)
    return messages, settled, snapshot, settled._prefix


@pytest.mark.parametrize(
    "change", ["nested", "metadata", "append", "annotation", "replace", "thread"]
)
def test_stream_publication_preserves_concurrent_edits(change):
    from msgflux.nn.modules.agent.conversation import _publish_stream

    messages, settled, snapshot, owner = _private_stream_history()
    saved = messages._prefix.saved
    if change == "annotation":
        from msgflux._private.response_metadata import attach_response_metadata

        attach_response_metadata(
            messages, {"usage": {"output_tokens": 2}}, after_index=0
        )
    elif change == "replace":
        other = messages._copy_for_stream()
        other[1]["content"] = "replacement"
        messages._replace_from(other)
    elif change == "thread":
        messages.thread_id = "external"
    elif change == "nested":
        messages[1]["content"] = "external"
    elif change == "metadata":
        messages.metadata["receipt"] = "external"
    else:
        messages.add_user("external")
    expected = messages._to_state()
    settled.add_assistant("new answer")
    with pytest.raises(RuntimeError, match="changed while its Agent stream was active"):
        _publish_stream(messages, settled, snapshot, owner, copied_saved=saved)
    assert messages._to_state() == expected


@pytest.mark.parametrize("change", ["suffix", "hook", "annotation", "replacement"])
def test_stream_publication_detaches_hook_history(change):
    from msgflux._private.response_metadata import attach_response_metadata
    from msgflux.nn.modules.agent.conversation import _publish_stream

    messages, settled, snapshot, owner = _private_stream_history()
    previous = snapshot["items"]
    if change == "hook":
        settled[1]["content"] = "edited"
    elif change == "annotation":
        attach_response_metadata(
            settled, {"usage": {"output_tokens": 3}}, after_index=0
        )
    elif change == "replacement":
        settled = settled.copy()
        settled[1]["content"] = "replacement"
    settled.add_assistant("new answer")
    expected = settled._to_state()
    _publish_stream(messages, settled, snapshot, owner)
    assert (messages._owned_items is previous) == (change == "suffix")
    settled[1]["content"] = "later edit"
    settled[-1]["content"] = "later suffix edit"
    assert messages._to_state() == expected


@pytest.mark.parametrize("change", ["metadata", "expose", "append", "replace"])
def test_stream_snapshot_handoff_is_one_shot(change):
    from msgflux.nn.modules.agent.conversation import _StreamSnapshot

    messages, _, snapshot, _ = _private_stream_history()
    items = snapshot["items"]
    handoff = _StreamSnapshot(items=items, saved=messages._prefix.saved)
    if change == "metadata":
        messages.metadata["receipt"] = "updated"
    elif change == "expose":
        messages[1]["content"] = "late edit"
    elif change == "append":
        messages.add_user("new request")
    else:
        messages._hydrate_state(snapshot, take_ownership=False)

    state = handoff.take(messages, messages._prefix.saved)
    assert (state["items"] is items) == (change == "metadata")
    assert state == messages._to_state()
    assert handoff.items is None
    assert handoff.take(messages, messages._prefix.saved)["items"] is not items


@pytest.mark.parametrize(
    "method",
    [
        "_acheckpoint_save",
        "_acommit_checkpoint_state",
        "_prepare_checkpoint_write",
        "_aprepare_checkpoint_write",
        "_build_checkpoint_state",
        "_attach_stream_checkpoint_finalizer",
    ],
)
def test_stream_snapshot_keeps_custom_hooks_on_defensive_path(method, monkeypatch):
    from msgflux.nn.modules.agent.conversation import AgentConversationMixin

    agent = AgentConversationMixin()
    messages = _history()
    assert agent._stream_snapshot_options(messages)
    monkeypatch.setattr(agent, method, lambda: None)
    assert agent._stream_snapshot_options(messages) == {}


@pytest.mark.parametrize("access", ["index", "iterator", "raw", "annotation", "worker"])
def test_incremental_stream_snapshot_detaches_before_edits(access):
    from concurrent.futures import ThreadPoolExecutor

    from msgflux._private.response_metadata import attach_response_metadata
    from msgflux.nn.modules.agent.conversation import _publish_stream, _StreamSnapshot

    messages, settled, original, owner = _private_stream_history()
    saved = messages._prefix.saved
    handoff = _StreamSnapshot(saved=saved)
    baseline = handoff.take(messages, saved)
    assert messages._stream_baseline is baseline
    assert baseline["items"] is not messages._owned_items
    assert baseline["items"][1] is messages._owned_items[1]
    if access == "annotation":
        attach_response_metadata(
            messages, {"usage": {"output_tokens": 2}}, after_index=0
        )
    elif access == "worker":
        with ThreadPoolExecutor(max_workers=1) as pool:
            item = pool.submit(messages.__getitem__, 1).result()
        item["content"] = "worker edit"
    else:
        if access == "index":
            item = messages[1]
        elif access == "iterator":
            item = list(messages)[1]
        else:
            item = messages._items[1]
        item["content"] = "external"
    assert messages._stream_baseline is None
    assert baseline == original
    assert baseline["items"][1] is not messages._owned_items[1]
    with pytest.raises(RuntimeError, match="changed while its Agent stream was active"):
        _publish_stream(messages, settled, baseline, owner)


def test_incremental_stream_snapshot_releases_unpublished_baseline():
    from msgflux.nn.modules.agent.conversation import _StreamSnapshot

    messages, _, original, _ = _private_stream_history()
    saved = messages._prefix.saved
    handoff = _StreamSnapshot(saved=saved)
    baseline = handoff.take(messages, saved)
    messages._claim_stream(RUN)
    messages.add_user("concurrent append")
    assert baseline == original
    messages._release_stream(RUN)
    assert messages._stream_baseline is None
    assert handoff.take(messages, saved) == messages._to_state()


def _borrow_stream(messages):
    from msgflux.nn.modules.agent.conversation import _StreamSnapshot

    saved = messages._prefix.saved
    handoff = _StreamSnapshot(saved=saved)
    baseline = handoff.take(messages, saved)
    assert handoff.borrowed
    settled = messages._copy_for_stream()
    settled._prefix.stream_count = len(messages)
    return settled, baseline


@pytest.mark.parametrize("edit_source", [True, False])
@pytest.mark.parametrize("annotation", [True, False])
def test_shared_stream_detaches_before_mutable_access(edit_source, annotation):
    from concurrent.futures import ThreadPoolExecutor

    from msgflux._private.response_metadata import attach_response_metadata

    messages, _, original, _ = _private_stream_history()
    settled, baseline = _borrow_stream(messages)
    assert settled._owned_items[1] is messages._owned_items[1]
    edited, other = (messages, settled) if edit_source else (settled, messages)
    with ThreadPoolExecutor(1) as pool:
        if annotation:
            pool.submit(
                attach_response_metadata,
                edited,
                {"usage": {"output_tokens": 3}},
                after_index=0,
            ).result()
        else:
            item = pool.submit(edited.__getitem__, 1).result()
            item["content"] = "changed"
    assert edited._to_state() != original
    assert other._to_state() == baseline == original


@pytest.mark.parametrize("edit_source", [True, False])
def test_shared_stream_retained_hook_isolated_after_publication(edit_source):
    from msgflux._private.response_metadata import attach_response_metadata
    from msgflux.nn.modules.agent.conversation import _publish_stream

    messages, _, _, _ = _private_stream_history()
    settled, baseline = _borrow_stream(messages)
    start = len(settled)
    settled.add_assistant("reply")
    attach_response_metadata(
        settled, {"usage": {"output_tokens": 2}}, after_index=start
    )
    assert settled._owned_items[1] is messages._owned_items[1]
    messages._stream_baseline = None
    _publish_stream(messages, settled, baseline, settled._prefix, borrowed=True)
    assert messages._owned_items[-1] is not settled._owned_items[-1]
    edited, other = (messages, settled) if edit_source else (settled, messages)
    before = other._to_state()
    edited[1]["content"] = "changed"
    assert other._to_state() == before


def test_second_stream_detaches_entire_borrowed_baseline():
    from msgflux.data.stores._json import fingerprint_state
    from msgflux.nn.modules.agent.conversation import _publish_stream

    messages, _, _, _ = _private_stream_history()
    first, baseline = _borrow_stream(messages)
    first.add_assistant("reply")
    messages._stream_baseline = None
    _publish_stream(messages, first, baseline, first._prefix, borrowed=True)
    messages.add_user("another question")
    messages._prefix.saved = (
        len(messages),
        fingerprint_state(messages._owned_items, 0)[1],
    )
    second, baseline = _borrow_stream(messages)
    assert second._owned_items[-1] is not messages._owned_items[-1]
    messages[-1]["content"] = "edited during second stream"
    assert baseline["items"][-1]["content"] == "another question"
    with pytest.raises(RuntimeError, match="changed while"):
        _publish_stream(messages, second, baseline, second._prefix, borrowed=True)


@pytest.mark.parametrize("negative", [False, True])
def test_suffix_access_retains_reference_when_prefix_detaches(negative):
    messages, _, original, _ = _private_stream_history()
    settled, baseline = _borrow_stream(messages)
    settled.add_assistant("answer")
    suffix = settled[-1 if negative else len(messages)]
    assert settled._owned_items[1] is messages._owned_items[1]
    assert not settled._prefix.exclusive
    assert settled._prefix.saved is None
    suffix["content"] = "edited answer"
    settled[:2][1]["content"] = "edited prefix"
    assert settled[-1] is suffix
    assert settled[-1]["content"] == "edited answer"
    assert messages._to_state() == baseline == original


@pytest.mark.parametrize("batch", [list, tuple])
def test_stream_reuses_ids_for_one_batch_and_repairs_collisions(batch, monkeypatch):
    messages, _, _, _ = _private_stream_history()
    settled, _ = _borrow_stream(messages)
    assert messages._prefix.stream_ids is None
    existing = settled._owned_items[0]["item_id"]
    calls = []
    original = settled._item_id_set

    def scan():
        calls.append(len(settled))
        return original()

    monkeypatch.setattr(settled, "_item_id_set", scan)
    item = {"type": "message", "item_id": "explicit"}
    settled.extend(
        batch([{"type": "message"}, dict(item, item_id=existing), item, item])
    )
    assert not calls
    assert settled._prefix.stream_ids is None
    assert len({v["item_id"] for v in settled._owned_items}) == len(settled)
    settled.extend([item])
    assert calls == [len(settled) - 1]
    assert settled._owned_items[-1]["item_id"] != "explicit"


@pytest.mark.parametrize("case", ["edit", "iterator", "during", "empty", "invalid"])
def test_stream_discards_one_shot_ids_on_exposure_or_failed_extend(case):
    messages, _, _, _ = _private_stream_history()
    settled, _ = _borrow_stream(messages)
    assert settled._prefix.stream_ids is not None
    item = {"type": "message", "item_id": "edited"}

    def edits():
        settled[0]["item_id"] = "edited"
        yield item

    if case == "edit":
        settled[0]["item_id"] = "edited"
        assert settled._prefix.stream_ids is None
        settled.extend([item])
    elif case == "iterator":
        settled.extend(edits())
    elif case == "during":

        class Edit:
            def __deepcopy__(self, memo):
                settled[0]["item_id"] = "edited"
                return None

        settled.extend([{"type": "message"}, dict(item, metadata=Edit())])
    elif case == "empty":
        settled.extend([])
    else:
        with pytest.raises(TypeError):
            settled.extend([None])
    assert settled._prefix.stream_ids is None
    assert len({v["item_id"] for v in settled._owned_items}) == len(settled)


@pytest.mark.parametrize(
    "change", ["none", "stale", "exposed", "appended", "custom", "duplicate"]
)
def test_stream_publication_uses_only_current_sqlite_ids(tmp_path, monkeypatch, change):
    from msgflux.nn.modules.agent.conversation import _publish_stream

    store = SQLiteCheckpointStore(tmp_path / "stream.db")
    try:
        manual = _ManualRun(store, asynchronous=True)
        source = manual.messages
        for _ in range(130):
            source.add_assistant("earlier")
        manual.save("streaming")
        settled, baseline = _borrow_stream(source)
        owner = settled._prefix
        settled.add_assistant("reply")
        manual.messages = settled
        if change == "stale":
            store._last_history = None
        manual.save("completed")
        assert owner.saved is not None
        assert (owner.stream_verified is owner.saved) == (change != "stale")
        if change == "duplicate":
            settled[-1]["item_id"] = settled[1]["item_id"]
            source._stream_baseline = None
            with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
                _publish_stream(source, settled, baseline, owner, borrowed=True)
            return
        if change == "exposed":
            settled[-1]["content"] = "edited"
        elif change == "appended":
            settled.add_assistant("later")

        calls = []
        restore = ChatMessages._restore_item_ids

        def observe(self, items):
            calls.append(len(items))
            return restore(self, items)

        monkeypatch.setattr(ChatMessages, "_restore_item_ids", observe)
        if change != "custom":
            monkeypatch.setattr(ChatMessages, "_native_restore_ids", observe)
        source._stream_baseline = None
        _publish_stream(source, settled, baseline, owner, borrowed=True)
        assert calls == ([] if change == "none" else [len(settled)])
        assert source._to_state() == settled._to_state()
    finally:
        store.close()


@pytest.mark.parametrize(
    "case", ["inside", "lower", "upper", "stale", "edit", "extra", "during"]
)
def test_stream_uses_sqlite_id_window_once(tmp_path, monkeypatch, case):
    from msgflux.nn.modules.agent.conversation import _StreamSnapshot

    store = SQLiteCheckpointStore(tmp_path / "window.db")
    try:
        manual = _ManualRun(store, asynchronous=True)
        source = manual.messages
        for _ in range(130):
            source.add_assistant("earlier")
        source.append({"type": "message", "item_id": "zz"})
        manual.save()
        source.append({"type": "message", "item_id": "k"})
        source._to_state()  # Certify the newly appended record for sharing.
        snapshot = _StreamSnapshot()
        manual.save("streaming", _stream_snapshot=snapshot)
        saved = source._prefix.saved
        assert snapshot.stream_window[0] == ("k", "zz")
        snapshot.take(source, saved)
        assert snapshot.borrowed
        proof = (
            (saved[0], saved[1]) if case == "stale" else saved,
            *snapshot.stream_window,
        )
        settled = source._copy_for_stream(stream_window=proof)
        assert snapshot.stream_window[1].through == (
            0 if case == "stale" else len(source)
        )
        if case == "stale":
            assert isinstance(settled._prefix.stream_ids, set)
        else:
            assert settled._prefix.stream_ids == ("k", "zz")
        scan = Mock(wraps=settled._item_id_set)
        monkeypatch.setattr(settled, "_item_id_set", scan)
        if case == "edit":
            settled[1]["item_id"] = "m"
        elif case == "extra":
            settled.append({"type": "message", "item_id": "m"})
            scan.reset_mock()
        key = {"lower": "k", "upper": "zz"}.get(case, "m")
        item = {"type": "message", "item_id": key}
        first = item
        if case == "during":

            class Edit:
                def __deepcopy__(self, memo):
                    settled[1]["item_id"] = key
                    return None

            first = dict(item, metadata=Edit())
        settled.extend([{"type": "message"}, first, item])
        assert settled._prefix.stream_ids is None
        assert scan.call_count == int(case not in {"inside", "stale"})
        ids = [entry["item_id"] for entry in settled._owned_items]
        assert len(ids) == len(set(ids))
        assert (ids[-2] == key) == (case in {"inside", "stale"})
    finally:
        store.close()


@pytest.mark.parametrize(
    "mode", ["borrowed", "copied", "fallback", "exposed", "compacted"]
)
def test_stream_projection_cache_requires_private_unchanged_prefix(mode):
    from msgflux.nn.modules.agent.conversation import _publish_stream, _StreamSnapshot

    messages, settled, snapshot, owner = _private_stream_history(tool=True)
    source = messages._prefix
    count = len(messages)
    assert messages._simple_projection(allow_commentary=True) is not None
    source.sized_upload = True
    table = source.projection_sizes()
    upload = source.upload = object()
    handoff = _StreamSnapshot(saved=source.saved)
    if mode == "copied":
        handoff.items = snapshot["items"]
    if mode != "fallback":
        snapshot = handoff.take(messages, source.saved)
    if mode == "exposed":
        messages[1]
    settled.add_assistant("next")
    if mode == "compacted":
        settled.end_turn()
        settled.add_compaction(
            compacted_through_item_id=settled.latest_completed_turn_boundary()[
                "item_id"
            ],
            views=[
                {
                    "format": "messages",
                    "items": [{"role": "system", "content": "summary"}],
                }
            ],
        )
    messages._stream_baseline = None
    _publish_stream(
        messages,
        settled,
        snapshot,
        owner,
        borrowed=handoff.borrowed,
        copied_saved=handoff.copied_saved,
    )
    target = messages._prefix
    if mode in ("borrowed", "copied"):
        assert target.chatml_through == count
        assert target.plain_end == count - 1
        assert target.sized_upload and target.size_cache is table
        assert target.upload is upload and source.upload is None
        assert settled._prefix.upload is None
        assert source.size_cache is None and not source.sized_upload
        assert settled._prefix.size_cache is None
        assert (
            list(messages._simple_projection(allow_commentary=True))
            == settled._owned_items
        )
    else:
        assert not target.sized_upload and target.size_cache is None
        assert target.upload is None
    assert messages.to_chatml() == settled.to_chatml()


@pytest.mark.parametrize("expose", [False, True])
def test_stream_carries_only_proven_closed_tool_prefix(expose):
    from msgflux.chat_messages import _pending_tool_calls
    from msgflux.nn.modules.agent.conversation import _publish_stream

    messages, _, _, _ = _private_stream_history()
    messages._prefix.tools_closed_through = len(messages)
    settled, snapshot = _borrow_stream(messages)
    owner = settled._prefix
    assert owner.tools_closed_through == len(messages)
    settled.add_user("next")
    settled.append({"type": "function_call", "call_id": "pending"})
    owner.tools_closed_through = len(settled) - 1
    if expose:
        settled[-1]["call_id"] = "edited"
    _publish_stream(messages, settled, snapshot, owner, borrowed=True)
    assert messages._prefix.tools_closed_through == (0 if expose else len(messages) - 1)
    assert list(_pending_tool_calls(messages)) == ["edited" if expose else "pending"]


@pytest.mark.parametrize("pending", [False, True])
def test_interrupt_preserves_shared_history_without_native_calls(pending):
    messages, _, _, _ = _private_stream_history()
    settled, snapshot = _borrow_stream(messages)
    if pending:
        settled.append({"type": "function_call", "call_id": "a"})
    assert settled.close_interrupted_tool_calls() == int(pending)
    assert settled.close_interrupted_tool_calls() == 0
    assert settled._owned_items[0] is snapshot["items"][0]
    assert messages._to_state() == snapshot


@pytest.mark.parametrize("expose_suffix", [False, True])
def test_shared_detach_reuses_exact_private_tree(monkeypatch, expose_suffix):
    from msgflux._private import history_copy

    messages, _, _, _ = _private_stream_history()
    settled, baseline = _borrow_stream(messages)
    settled.add_assistant("reply")
    if expose_suffix:
        settled[-1]["content"] = "retained"

    checked = []
    original = history_copy._is_history_tree

    def record(value, seen):
        if seen is None:
            checked.append(len(value))
        return original(value, seen)

    monkeypatch.setattr(history_copy, "_is_history_tree", record)
    settled[1]["content"] = "edited"
    assert checked == ([len(messages)] if expose_suffix else [])
    assert baseline["items"][1]["content"] != "edited"


@pytest.mark.parametrize("change", ["none", "append", "edit", "replace", "writer"])
def test_sync_sqlite_stamp_requires_unchanged_private_snapshot(
    tmp_path, monkeypatch, change
):
    from msgflux._private import checkpoint_write

    store = SQLiteCheckpointStore(path=str(tmp_path / "stamp.db"))
    manual = _ManualRun(store)
    messages = manual.messages
    before = messages._to_state()
    scans = []
    compare = checkpoint_write.same_history_copy

    def observe(*args):
        scans.append(True)
        return compare(*args)

    def during_write(sql):
        if sql == "BEGIN IMMEDIATE":
            if change == "append":
                messages.add_user("late")
            elif change == "edit":
                messages[1]["content"] = "edited"
            elif change == "replace":
                replacement = messages._to_state()
                replacement["items"][1]["content"] = "replacement"
                messages._hydrate_state(replacement, take_ownership=True)
                messages._to_state()

    if change == "writer":
        writer = store._commit_snapshot

        def custom_writer(*args, **kwargs):
            assert kwargs["copy_state"] is True
            return writer(*args, **kwargs)

        monkeypatch.setattr(store, "_commit_snapshot", custom_writer)
    monkeypatch.setattr(checkpoint_write, "same_history_copy", observe)
    try:
        store._conn.set_trace_callback(during_write)
        manual.save()
        store._conn.set_trace_callback(None)
        assert manual.state()["messages"] == before
        assert bool(scans) == (change in ("append", "replace", "writer"))
        if change in ("append", "edit", "replace"):
            assert messages._to_state() != before
            assert messages._prefix.saved is None
        else:
            assert messages._prefix.saved is not None
        messages.add_assistant("reply")
        manual.save()
        assert manual.state()["messages"] == messages._to_state()
    finally:
        store.close()


@pytest.mark.parametrize(
    "mode", ["warm", "cold", "edited", "stale", "wrapped", "listing", "transaction"]
)
def test_sync_thread_restore_reuses_only_private_sqlite_history(
    tmp_path, monkeypatch, mode
):
    from msgflux.data.stores.providers import sqlite

    path = tmp_path / "restore.db"
    store = SQLiteCheckpointStore(path)
    try:
        initial = _ManualRun(store)
        for index in range(140):
            initial.messages.add_assistant(str(index))
        initial.messages.end_turn(event="complete")
        initial.save("running")
        before = initial.state()["messages"]
        if mode == "cold":
            store.close()
            store = SQLiteCheckpointStore(path)
        if mode in ("wrapped", "listing"):
            method = "list_runs" if mode == "listing" else "load_latest_run"
            reader = Mock(wraps=getattr(store, method))
            monkeypatch.setattr(store, method, reader)
        if mode == "transaction":
            store._conn.execute("BEGIN")
        agent = _make_agent(store, [])
        restored, _, _ = agent._continue_thread_from_checkpoint(
            messages=ChatMessages(),
            vars={},
            model_preference=None,
            thread_id=THREAD,
            run_id="next",
        )
        if mode in ("wrapped", "listing"):
            reader.assert_called_once()
        if mode == "transaction":
            assert store._conn.in_transaction
            store._conn.rollback()
        assert (restored._prefix.saved is not None) == (
            mode in ("warm", "edited", "stale")
        )
        assert (restored._prefix.restore_token is not None) == (mode == "cold")
        if mode == "edited":
            restored[1]["content"] = "changed"
            assert restored._prefix.saved is None
        if mode == "stale":
            with sqlite3.connect(path) as other:
                other.execute("UPDATE checkpoints SET updated_at = updated_at + 1")
        restored.begin_turn(turn_id="next")
        restored.add_user("continue")
        fingerprint = Mock(wraps=sqlite.fingerprint_state)
        monkeypatch.setattr(sqlite, "fingerprint_state", fingerprint)
        run = AgentRun(namespace=NS, thread_id=THREAD, run_id="next")
        with execution_context(scope=_scope("next")), agent_run_context(run):
            agent._checkpoint_save(restored, {})
        assert fingerprint.called == (mode not in ("warm", "cold"))
        assert store.load_state(NS, THREAD, "next")["messages"] == restored._to_state()
        assert store.load_state(NS, THREAD, RUN)["messages"] == before
    finally:
        store.close()


@pytest.mark.asyncio
async def test_exposed_plan_freezes_snapshot_while_worker_blocks(tmp_path, monkeypatch):
    from msgflux.nn.modules.agent import conversation

    store = SQLiteCheckpointStore(
        tmp_path / "blocked-plan.sqlite3", synchronous="NORMAL"
    )
    manual = _ManualRun(store, asynchronous=True)
    history = manual.messages
    history[1]["metadata"] = {"inner": ["before"]}
    try:
        with execution_context(scope=manual.scope), agent_run_context(manual.run):
            await manual.agent._acheckpoint_save(history, {}, status="running")
            history.add_assistant("answer")
            entered = threading.Event()
            release = threading.Event()
            seen = []
            original = conversation.plan_append

            def blocked(*args, **kwargs):
                seen.append(args[2]["messages"]["items"])
                entered.set()
                assert release.wait(5)
                return original(*args, **kwargs)

            monkeypatch.setattr(conversation, "plan_append", blocked)
            task = asyncio.create_task(
                manual.agent._acheckpoint_save(history, {}, status="running")
            )
            while not entered.is_set():
                await asyncio.sleep(0.001)
            history[1]["metadata"]["inner"].append("during")
            history.add_user("concurrent")
            release.set()
            await asyncio.wait_for(task, 5)
        state = manual.state()
        assert seen and seen[0] is not history._owned_items
        assert state["messages"]["items"][1]["metadata"]["inner"] == ["before"]
        assert len(state["messages"]["items"]) == 3
        assert all(
            item.get("content") != "concurrent" for item in state["messages"]["items"]
        )
        with execution_context(scope=manual.scope), agent_run_context(manual.run):
            await manual.agent._acheckpoint_save(history, {}, status="running")
        state = manual.state()
        assert state["messages"]["items"] == history._to_state()["items"]
    finally:
        store.close()
