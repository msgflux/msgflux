import asyncio
from concurrent.futures import ThreadPoolExecutor
from msgspec.structs import replace
from msgspec.structs import replace as replace_event
from threading import Barrier, Event
from unittest.mock import AsyncMock, Mock

import pytest

from msgflux.data.stores import (
    InMemoryCheckpointStore,
    SQLiteCheckpointStore,
)
from msgflux.data.stores.base import CheckpointConflictError
from msgflux.exceptions import TaskInterruptRequestedError, TaskPauseRequestedError
from msgflux.models.response import ModelResponse, ModelStreamResponse
from msgflux.models.codecs.tool_call_agg import ToolCallAggregator
from msgflux.nn import Agent
from msgflux.nn.hooks import Hook
from msgflux.runtime import (
    AgentApprovals,
    ExecutionScope,
    InMemoryApprovalStore,
    SQLiteApprovalStore,
)


def tool_response(mode="chat_completions", call_id="call_1", query="secret"):
    calls = ToolCallAggregator(api_mode=mode)
    calls.process(0, call_id, "lookup", f'{{"query":"{query}"}}')
    response = ModelResponse()
    response.set_response_type("tool_call")
    response.add(calls)
    return response


def text_response():
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add("done")
    return response


def make_agent(checkpoints, approvals, calls, *, configured=True):
    def lookup(query: str) -> str:
        """Look up one entry."""
        calls.append(query)
        return "found"

    model = Mock()
    model.model_type = "chat_completion"
    agent = Agent(
        name="reviewer",
        model=model,
        tools=[lookup],
        checkpoint_store=checkpoints,
        approvals=AgentApprovals(approvals, {"lookup": "v1"}, "p1")
        if configured
        else None,
    )
    agent.generator.forward = Mock(side_effect=[tool_response(), text_response()])
    return agent


def scope():
    return ExecutionScope(
        namespace="reviewer", thread_id="thread", run_id="run", principal="user"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_runtime_only_policy_pause_decide_watch_resume(asynchronous):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls, configured=False)
    policy = AgentApprovals(journal, {"lookup": "v1"}, "p1")
    agent.generator.aforward = AsyncMock(side_effect=[tool_response(), text_response()])

    async def invoke(**kwargs):
        if asynchronous:
            return await agent.acall("lookup", scope=scope(), **kwargs)
        return agent("lookup", scope=scope(), **kwargs)

    with pytest.raises(TaskPauseRequestedError):
        await invoke(approvals=policy)
    assert agent.approvals is None
    assert calls == []
    async with agent.watch("thread", approvals=policy) as watcher:
        record = watcher.snapshot.approvals[0]
        assert record.status == "pending"
    # Explicit None cannot release the persisted protected batch.
    with pytest.raises(TaskPauseRequestedError, match="host approval configuration"):
        await invoke(approvals=None)
    assert calls == []
    if asynchronous:
        await agent.adecide_approval(
            record.request_id, approved=True, decided_by="host", approvals=policy
        )
    else:
        agent.decide_approval(
            record.request_id, approved=True, decided_by="host", approvals=policy
        )
    assert await invoke(approvals=policy) == "done"
    assert calls == ["secret"]
    assert agent.approvals is None
    assert agent._get_effective_approvals() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_explicit_none_overrides_default_without_mutating_it(asynchronous):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    policy = agent.approvals
    agent.generator.aforward = AsyncMock(side_effect=[tool_response(), text_response()])
    if asynchronous:
        assert await agent.acall("lookup", scope=scope(), approvals=None) == "done"
    else:
        assert agent("lookup", scope=scope(), approvals=None) == "done"
    assert calls == ["secret"]
    assert agent.approvals is policy
    assert not journal.pending("reviewer", "thread", "run")
    agent.generator.forward = Mock(return_value=tool_response())
    agent.generator.aforward = AsyncMock(return_value=tool_response())
    another = replace(scope(), run_id="next")
    with pytest.raises(TaskPauseRequestedError):
        if asynchronous:
            await agent.acall("lookup", scope=another)
        else:
            agent("lookup", scope=another)
    assert calls == ["secret"]


@pytest.mark.asyncio
async def test_runtime_approval_policies_are_isolated_between_concurrent_runs():
    from msgflux.runtime.context import get_execution_scope

    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls, configured=False)
    policy = AgentApprovals(journal, {"lookup": "v1"}, "p1")
    arrived = set()
    ready = asyncio.Event()

    async def generate(**kwargs):
        run_id = get_execution_scope().run_id
        if run_id in arrived:
            return text_response()
        arrived.add(run_id)
        if len(arrived) == 2:
            ready.set()
        await asyncio.wait_for(ready.wait(), timeout=2)
        return tool_response()

    agent.generator.aforward = generate
    results = await asyncio.gather(
        agent.acall(
            "lookup",
            scope=replace(scope(), thread_id="protected", run_id="protected"),
            approvals=policy,
        ),
        agent.acall(
            "lookup",
            scope=replace(scope(), thread_id="free", run_id="free"),
            approvals=None,
        ),
        return_exceptions=True,
    )
    assert isinstance(results[0], TaskPauseRequestedError)
    assert results[1] == "done"
    assert calls == ["secret"]
    assert agent.approvals is None


@pytest.mark.asyncio
async def test_stream_events_accepts_runtime_approval_policy():
    agent = make_agent(
        InMemoryCheckpointStore(), InMemoryApprovalStore(), [], configured=False
    )
    policy = AgentApprovals(InMemoryApprovalStore(), {"lookup": "v1"}, "p1")
    agent.generator.aforward = AsyncMock(return_value=tool_response())
    with pytest.raises(TaskPauseRequestedError):
        async for _ in agent.stream_events("lookup", scope=scope(), approvals=policy):
            pass
    assert policy.store.pending("reviewer", "thread", "run")
    assert agent.approvals is None


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [False, {}, "full_access"])
async def test_invalid_runtime_approval_policy_rejected(value):
    agent = make_agent(InMemoryCheckpointStore(), InMemoryApprovalStore(), [])
    with pytest.raises(TypeError, match="approvals"):
        agent("lookup", scope=scope(), approvals=value)
    with pytest.raises(TypeError, match="approvals"):
        await agent.acall("lookup", scope=scope(), approvals=value)
    agent.generator.forward.assert_not_called()


@pytest.mark.parametrize("mode", ["chat_completions", "responses"])
def test_pause_resume_without_another_model_request_or_duplicate_calls(mode):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    agent.generator.forward = Mock(side_effect=[tool_response(mode), text_response()])
    with pytest.raises(TaskPauseRequestedError, match="waiting"):
        agent("lookup", scope=scope())
    assert calls == []
    assert agent.generator.forward.call_count == 1
    state = checkpoint.load_state("reviewer", "thread", "run")
    assert state["status"] == "paused"
    assert state["runtime"]["extensions"]["pending_approvals"]
    with pytest.raises(TaskPauseRequestedError, match="waiting"):
        agent("ignored", scope=scope())
    assert agent.generator.forward.call_count == 1
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    assert agent("ignored", scope=scope()) == "done"
    assert calls == ["secret"]
    state = checkpoint.load_state("reviewer", "thread", "run")
    assert "pending_approvals" not in state["runtime"]["extensions"]
    assert (
        sum(item.get("type") == "function_call" for item in state["messages"]["items"])
        == 1
    )
    assert journal.get("reviewer", record.request_id).status == "consumed"


@pytest.mark.asyncio
async def test_async_restart_watcher_and_denial(tmp_path):
    checkpoint_path, approval_path = str(tmp_path / "cp.db"), str(tmp_path / "ap.db")
    checkpoint, journal = (
        SQLiteCheckpointStore(checkpoint_path),
        SQLiteApprovalStore(approval_path),
    )
    calls = []
    agent = make_agent(checkpoint, journal, calls)
    agent.generator.aforward = AsyncMock(side_effect=[tool_response(), text_response()])
    with pytest.raises(TaskPauseRequestedError):
        await agent.acall("lookup", scope=scope())
    checkpoint.close()
    journal.close()
    checkpoint, journal = (
        SQLiteCheckpointStore(checkpoint_path),
        SQLiteApprovalStore(approval_path),
    )
    restored = make_agent(checkpoint, journal, calls)
    restored.generator.aforward = AsyncMock(return_value=text_response())
    async with restored.watch("thread") as watcher:
        assert len(watcher.snapshot.approvals) == 1
        record = watcher.snapshot.approvals[0]
        await restored.adecide_approval(
            record.request_id, approved=False, decided_by="human"
        )
        event = await asyncio.wait_for(watcher.__anext__(), timeout=2)
        assert event.type == "tool.approval_resolved"
    assert await restored.acall("ignored", scope=scope()) == "done"
    assert calls == []
    assert restored.generator.aforward.call_count == 1
    checkpoint.close()
    journal.close()


@pytest.mark.parametrize("change", ["remove", "version", "expired"])
def test_pending_policy_changes_and_expiry(change):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    if change == "remove":
        agent.approvals = None
    elif change == "version":
        agent.approvals = AgentApprovals(journal, {"lookup": "v2"}, "p1")
    else:
        journal._clock = lambda: record.expires_at
        assert agent("ignored", scope=scope()) == "done"
        assert journal.get("reviewer", record.request_id).status == "expired"
        assert calls == []
        return
    with pytest.raises(TaskPauseRequestedError):
        agent("ignored", scope=scope())
    assert agent.generator.forward.call_count == 1
    assert calls == []


def test_crash_after_tool_execution_never_replays_batch(monkeypatch):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    original = agent._process_tool_intents

    def crash(*args):
        original(*args)
        raise SystemExit("simulated process loss before result checkpoint")

    monkeypatch.setattr(agent, "_process_tool_intents", crash)
    with pytest.raises(SystemExit):
        agent("ignored", scope=scope())
    assert calls == ["secret"]
    restored = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError, match="reconciliation"):
        restored("ignored", scope=scope())
    restored.generator.forward.assert_not_called()
    assert calls == ["secret"]


def test_entire_batch_waits_before_unprotected_sibling():
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)

    def public() -> str:
        """Execute an unprotected sibling."""
        calls.append("public")
        return "public"

    agent.tool_library.add(public)
    response = tool_response()
    response.data.process(1, "call_2", "public", "{}")
    agent.generator.forward = Mock(side_effect=[response, text_response()])
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    assert calls == []
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    agent("ignored", scope=scope())
    assert sorted(calls) == ["public", "secret"]


def test_final_hook_arguments_cannot_reuse_approval():
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    Hook(
        event="before_tool",
        handler=lambda payload: replace_event(payload, arguments={"query": "changed"}),
    ).register(agent)
    assert agent("ignored", scope=scope()) == "done"
    assert calls == []
    assert journal.get("reviewer", record.request_id).status == "approved"


@pytest.mark.asyncio
async def test_live_approval_events_and_async_allow():
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    streamed = ModelStreamResponse(mode="async")
    streamed.set_response_type("tool_call")
    streamed.data = tool_response().data
    streamed.finish()
    agent.generator.aforward = AsyncMock(side_effect=[streamed, text_response()])
    events = []
    with pytest.raises(TaskPauseRequestedError):
        async for event in agent.stream_events("lookup", scope=scope()):
            events.append(event)
    required = [event for event in events if event.type == "tool.approval_required"]
    assert len(required) == 1
    assert sum(event.type == "run.paused" for event in events) == 1
    assert not any(event.type == "run.error" for event in events)
    assert "secret" not in repr(required[0].data)
    assert calls == []
    await agent.adecide_approval(
        required[0].data["request_id"], approved=True, decided_by="human"
    )
    assert await agent.acall("ignored", scope=scope()) == "done"
    assert calls == ["secret"]


def test_nested_call_cannot_bypass_top_level_approval():
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)

    def outer() -> str:
        """Try a protected nested invocation."""
        return agent.tool_library.run("lookup", {"query": "nested"})

    agent.tool_library.add(outer)
    response = ModelResponse()
    response.set_response_type("tool_call")
    requests = ToolCallAggregator()
    requests.process(0, "outer_1", "outer", "{}")
    response.add(requests)
    agent.generator.forward = Mock(side_effect=[response, text_response()])
    assert agent("lookup", scope=scope()) == "done"
    assert calls == []


def test_execution_checkpoint_failure_prevents_dispatch(monkeypatch):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    original = checkpoint.commit_state

    def fail_execution(*args, **kwargs):
        pending = kwargs.get("extension_state", {}).get("pending_approvals", {})
        if pending.get("phase") == "executing":
            raise OSError("checkpoint unavailable")
        return original(*args, **kwargs)

    monkeypatch.setattr(checkpoint, "commit_state", fail_execution)
    with pytest.raises(OSError):
        agent("ignored", scope=scope())
    assert calls == []
    assert journal.get("reviewer", record.request_id).status == "approved"


def test_inbox_interrupt_is_checked_before_resumed_dispatch():
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    agent._get_scoped_agent_inbox(scope()).interrupt(reason="operator cancelled")
    with pytest.raises(TaskInterruptRequestedError):
        agent("ignored", scope=scope())
    assert calls == []
    assert journal.get("reviewer", record.request_id).status == "approved"


def test_changed_live_principal_cannot_use_approval():
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    with pytest.raises(TaskPauseRequestedError, match="binding changed"):
        agent("ignored", scope=replace(scope(), principal="someone_else"))
    assert calls == []
    assert journal.get("reviewer", record.request_id).status == "approved"


def test_competing_resume_cannot_repeat_in_flight_batch():
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")
    started, release = Event(), Event()
    tool = agent.tool_library.get_tool_definition("lookup").executor
    original = tool.impl

    def blocked_worker(**kwargs):
        started.set()
        assert release.wait(timeout=5)
        return original(**kwargs)

    tool.impl = blocked_worker
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(agent, "ignored", scope=scope())
        try:
            assert started.wait(timeout=5)
            competitor = make_agent(checkpoint, journal, calls)
            with pytest.raises(TaskPauseRequestedError, match="reconciliation"):
                competitor("ignored", scope=scope())
            competitor.generator.forward.assert_not_called()
        finally:
            release.set()
        assert running.result(timeout=5) == "done"
    assert calls == ["secret"]
    assert checkpoint.load_state("reviewer", "thread", "run")["status"] == "completed"


@pytest.mark.parametrize("sqlite", [False, True])
@pytest.mark.parametrize("abandon", [False, True])
def test_host_reconciliation_is_atomic_and_idempotent(
    tmp_path, monkeypatch, sqlite, abandon
):
    checkpoint = (
        SQLiteCheckpointStore(str(tmp_path / "cp.db"))
        if sqlite
        else InMemoryCheckpointStore()
    )
    journal, calls = InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")

    def crash(*args):
        raise SystemExit("worker lost")

    monkeypatch.setattr(agent, "_process_tool_intents", crash)
    with pytest.raises(SystemExit):
        agent("", scope=scope())
    if sqlite:
        checkpoint.close()
        checkpoint = SQLiteCheckpointStore(str(tmp_path / "cp.db"))
    restored = make_agent(checkpoint, journal, calls)
    state = restored.inspect_approval_batch("thread", "run")
    decision = {
        "expected_revision": state["_checkpoint"]["revision"],
        "decision_id": "repair:1",
        "decided_by": "operator",
        "reason": "checked external system",
        "worker_stopped": True,
        "abandon": abandon,
        "results": None if abandon else {"call_1": "confirmed result"},
    }
    with pytest.raises(ValueError, match="stopped"):
        restored.reconcile_approval_batch(
            "thread", "run", **{**decision, "worker_stopped": False}
        )
    with pytest.raises(CheckpointConflictError):
        restored.reconcile_approval_batch(
            "thread", "run", **{**decision, "expected_revision": 0}
        )
    if not abandon:
        with pytest.raises(ValueError, match="entire batch"):
            restored.reconcile_approval_batch(
                "thread", "run", **{**decision, "results": {}}
            )
    receipt = restored.reconcile_approval_batch("thread", "run", **decision)
    assert restored.reconcile_approval_batch("thread", "run", **decision) == receipt
    with pytest.raises(CheckpointConflictError):
        restored.reconcile_approval_batch(
            "thread", "run", **{**decision, "reason": "changed"}
        )
    events = checkpoint.load_events("reviewer", "thread", "run")
    assert sum(e["event_type"] == "approval.reconciled" for e in events) == 1
    if abandon:
        with pytest.raises(ValueError, match="terminal"):
            restored("", scope=scope())
    else:
        restored.generator.forward = Mock(return_value=text_response())
        assert restored("", scope=scope()) == "done"
        assert restored.reconcile_approval_batch("thread", "run", **decision) == receipt
    assert calls == []
    if sqlite:
        checkpoint.close()


@pytest.mark.parametrize("checkpoint_sqlite", [False, True])
@pytest.mark.parametrize("journal_sqlite", [False, True])
@pytest.mark.parametrize("abandon", [False, True])
def test_reconciled_call_ids_cannot_be_reused(  # noqa: C901
    tmp_path, monkeypatch, checkpoint_sqlite, journal_sqlite, abandon
):
    checkpoint_path = str(tmp_path / "checkpoints.db")
    journal_path = str(tmp_path / "approvals.db")
    checkpoint = (
        SQLiteCheckpointStore(checkpoint_path)
        if checkpoint_sqlite
        else InMemoryCheckpointStore()
    )
    journal = (
        SQLiteApprovalStore(journal_path) if journal_sqlite else InMemoryApprovalStore()
    )
    calls = []
    agent = make_agent(checkpoint, journal, calls)

    def public() -> str:
        """Execute an unprotected sibling."""
        calls.append("public")
        return "public"

    agent.tool_library.add(public)
    batch = tool_response()
    batch.data.process(1, "call_2", "public", "{}")
    agent.generator.forward = Mock(return_value=batch)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")

    def crash(*_args):
        raise SystemExit("worker lost")

    monkeypatch.setattr(agent, "_process_tool_intents", crash)
    with pytest.raises(SystemExit):
        agent("ignored", scope=scope())
    if checkpoint_sqlite:
        checkpoint.close()
        checkpoint = SQLiteCheckpointStore(checkpoint_path)
    if journal_sqlite:
        journal.close()
        journal = SQLiteApprovalStore(journal_path)
    agent = make_agent(checkpoint, journal, calls)
    agent.tool_library.add(public)
    state = agent.inspect_approval_batch("thread", "run")
    decision = {
        "expected_revision": state["_checkpoint"]["revision"],
        "decision_id": "retire:1",
        "decided_by": "operator",
        "reason": "verified effects",
        "worker_stopped": True,
        "abandon": abandon,
        "results": None if abandon else {"call_1": "checked", "call_2": "checked"},
    }
    receipt = agent.reconcile_approval_batch("thread", "run", **decision)
    assert agent.reconcile_approval_batch("thread", "run", **decision) == receipt
    assert calls == []

    if checkpoint_sqlite:
        checkpoint.close()
        checkpoint = SQLiteCheckpointStore(checkpoint_path)
    if journal_sqlite:
        journal.close()
        journal = SQLiteApprovalStore(journal_path)
    agent = make_agent(checkpoint, journal, calls)
    agent.tool_library.add(public)
    state = checkpoint.load_state("reviewer", "thread", "run")
    assert state["runtime"]["extensions"]["retired_tool_call_ids"] == [
        "call_1",
        "call_2",
    ]
    assert (
        state["runtime"]["extensions"]["approval_reconciliations"]["retire:1"]
        == receipt
    )
    assert (
        sum(
            event["event_type"] == "approval.reconciled"
            for event in checkpoint.load_events("reviewer", "thread", "run")
        )
        == 1
    )
    assert journal.get("reviewer", record.request_id).status == "approved"

    if abandon:
        from msgflux.nn.modules.tool.execution import (
            DispatchRequest,
            ToolExecutionPlan,
            ToolRuntimeContext,
        )
        from msgflux.runtime.agent_run import AgentRun, agent_run_context
        from msgflux.runtime.approvals.agent import guard_approved_plan
        from msgflux.nn.modules.tool.execution_runtime import _ToolBackgroundScheduler
        from msgflux.tools.runtime import ToolIntent

        run = AgentRun.from_durable_state(state["runtime"])
        with agent_run_context(run):
            for call_id, name, arguments in (
                ("call_1", "lookup", {"query": "secret"}),
                ("call_2", "public", {}),
            ):
                plan = ToolExecutionPlan(
                    intent=ToolIntent(id=call_id, name=name, arguments=arguments),
                    definition=agent.tool_library.get_tool_definition(name),
                    visible_arguments=arguments,
                )
                assert guard_approved_plan(plan).status == "blocked"
            background_plan = ToolExecutionPlan(
                intent=ToolIntent(id="call_2", name="public", arguments={}),
                definition=agent.tool_library.get_tool_definition("public"),
                visible_arguments={},
                dispatch="background",
            )
            dispatched = _ToolBackgroundScheduler(agent.tool_library).dispatch(
                DispatchRequest(
                    plan=background_plan,
                    context=ToolRuntimeContext(),
                    execute=lambda _plan=None: None,
                )
            )
            assert dispatched.status == "blocked"
    else:
        repeated = tool_response()
        repeated.data.process(1, "call_2", "public", "{}")
        agent.generator.forward = Mock(side_effect=[repeated, text_response()])
        assert agent("ignored", scope=scope()) == "done"
        assert calls == []
        assert journal.get("reviewer", record.request_id).status == "approved"

    assert calls == []
    if checkpoint_sqlite:
        checkpoint.close()
    if journal_sqlite:
        journal.close()


@pytest.mark.parametrize("consumed_before_crash", [False, True])
def test_retired_id_is_rejected_before_approval_prepare(
    tmp_path, monkeypatch, consumed_before_crash
):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    original_record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(original_record.request_id, approved=True, decided_by="human")
    process = agent._process_tool_intents

    def crash_before_consume(*_args):
        raise SystemExit("worker lost before consume")

    def crash_after_consume(*args):
        process(*args)
        raise SystemExit("worker lost after consume")

    monkeypatch.setattr(
        agent,
        "_process_tool_intents",
        crash_after_consume if consumed_before_crash else crash_before_consume,
    )
    with pytest.raises(SystemExit):
        agent("ignored", scope=scope())
    expected_calls = ["secret"] if consumed_before_crash else []
    assert calls == expected_calls
    expected_status = "consumed" if consumed_before_crash else "approved"
    assert journal.get("reviewer", original_record.request_id).status == expected_status

    state = agent.inspect_approval_batch("thread", "run")
    agent.reconcile_approval_batch(
        "thread",
        "run",
        expected_revision=state["_checkpoint"]["revision"],
        decision_id="retire:prepare",
        decided_by="operator",
        reason="verified external state",
        worker_stopped=True,
        results={"call_1": "checked"},
    )
    monkeypatch.setattr(agent, "_process_tool_intents", process)
    replay = (
        tool_response(query="changed") if not consumed_before_crash else tool_response()
    )
    agent.generator.forward = Mock(side_effect=[replay, text_response()])
    assert agent("replay", scope=scope()) == "done"
    assert calls == expected_calls
    assert journal.get("reviewer", original_record.request_id).status == expected_status
    assert journal.pending("reviewer", "thread", "run") == []


@pytest.mark.asyncio
async def test_async_retired_id_is_rejected_before_approval_prepare(monkeypatch):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    agent.generator.aforward = AsyncMock(side_effect=[tool_response()])
    with pytest.raises(TaskPauseRequestedError):
        await agent.acall("lookup", scope=scope())
    record = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(record.request_id, approved=True, decided_by="human")

    async def crash(*_args):
        raise SystemExit("worker lost before consume")

    process = agent._aprocess_tool_intents
    monkeypatch.setattr(agent, "_aprocess_tool_intents", crash)
    with pytest.raises(SystemExit):
        await agent.acall("ignored", scope=scope())
    state = agent.inspect_approval_batch("thread", "run")
    agent.reconcile_approval_batch(
        "thread",
        "run",
        expected_revision=state["_checkpoint"]["revision"],
        decision_id="retire:async",
        decided_by="operator",
        reason="verified external state",
        worker_stopped=True,
        results={"call_1": "checked"},
    )
    monkeypatch.setattr(agent, "_aprocess_tool_intents", process)
    agent.generator.aforward = AsyncMock(
        side_effect=[tool_response(query="changed"), text_response()]
    )
    assert await agent.acall("replay", scope=scope()) == "done"
    assert calls == []
    assert journal.get("reviewer", record.request_id).status == "approved"
    assert journal.pending("reviewer", "thread", "run") == []


def test_legacy_retirement_fails_closed_and_is_run_local():
    from msgflux.nn.modules.tool.execution import ToolExecutionPlan
    from msgflux.runtime.agent_run import AgentRun, agent_run_context
    from msgflux.runtime.approvals.agent import guard_approved_plan
    from msgflux.tools.runtime import ToolIntent

    agent = make_agent(InMemoryCheckpointStore(), InMemoryApprovalStore(), [])
    definition = agent.tool_library.get_tool_definition("lookup")

    def plan(call_id):
        return ToolExecutionPlan(
            intent=ToolIntent(id=call_id, name="lookup", arguments={"query": "secret"}),
            definition=definition,
            visible_arguments={"query": "secret"},
        )

    confirmed = AgentRun(
        extension_state={
            "approval_reconciliations": {
                "legacy": {"abandon": False, "results": {"call_1": "checked"}}
            }
        }
    )
    with agent_run_context(confirmed):
        assert guard_approved_plan(plan("call_1")).status == "blocked"
        assert guard_approved_plan(plan("call_2")) is None
        with agent_run_context(AgentRun()):
            assert guard_approved_plan(plan("call_1")) is None

    for extensions in (
        {"approval_reconciliations": {"legacy": {"abandon": True, "results": None}}},
        {"retired_tool_call_ids": "not-a-list"},
    ):
        with agent_run_context(AgentRun(extension_state=extensions)):
            assert guard_approved_plan(plan("call_2")).status == "blocked"


@pytest.mark.parametrize("new_run", [False, True])
def test_retirement_does_not_block_new_call_ids_or_runs(tmp_path, new_run):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    original = journal.pending("reviewer", "thread", "run")[0]
    agent.decide_approval(original.request_id, approved=True, decided_by="human")

    original_process = agent._process_tool_intents

    def crash(*_args):
        raise SystemExit("worker lost")

    agent._process_tool_intents = crash
    with pytest.raises(SystemExit):
        agent("ignored", scope=scope())
    state = agent.inspect_approval_batch("thread", "run")
    agent.reconcile_approval_batch(
        "thread",
        "run",
        expected_revision=state["_checkpoint"]["revision"],
        decision_id="retire",
        decided_by="operator",
        reason="verified effects",
        worker_stopped=True,
        results={"call_1": "checked"},
    )
    agent._process_tool_intents = original_process

    fresh_scope = replace(scope(), run_id="next") if new_run else scope()
    fresh_call_id = "call_1" if new_run else "call_2"
    agent.generator.forward = Mock(
        side_effect=[tool_response(call_id=fresh_call_id), text_response()]
    )
    with pytest.raises(TaskPauseRequestedError, match="waiting"):
        agent("new invocation", scope=fresh_scope)
    pending = journal.pending("reviewer", "thread", fresh_scope.run_id)
    assert len(pending) == 1
    assert pending[0].request_id != original.request_id
    agent.decide_approval(pending[0].request_id, approved=True, decided_by="human")
    assert agent("ignored", scope=fresh_scope) == "done"
    assert calls == ["secret"]
    assert journal.get("reviewer", pending[0].request_id).status == "consumed"


@pytest.mark.asyncio
async def test_async_reconciliation_rollback_and_stale_writer(monkeypatch):
    checkpoint, journal, calls = InMemoryCheckpointStore(), InMemoryApprovalStore(), []
    agent = make_agent(checkpoint, journal, calls)
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    state = checkpoint.load_state("reviewer", "thread", "run")
    state["runtime"]["extensions"]["pending_approvals"]["phase"] = "executing"
    checkpoint.commit_state("reviewer", "thread", "run", state)
    state = await agent.ainspect_approval_batch("thread", "run")
    revision = state["_checkpoint"]["revision"]
    observer = agent.watch_commits("thread", "run")
    before = await observer.__anext__()
    await observer.aclose()
    decision = {
        "expected_revision": revision,
        "decision_id": "repair",
        "decided_by": "host",
        "reason": "verified",
        "worker_stopped": True,
        "results": {"call_1": "found"},
    }
    original = checkpoint.commit_state

    def fail(*args, **kwargs):
        raise OSError("storage unavailable")

    monkeypatch.setattr(checkpoint, "commit_state", fail)
    with pytest.raises(OSError):
        await agent.areconcile_approval_batch("thread", "run", **decision)
    failed = checkpoint.load_state("reviewer", "thread", "run")
    assert failed == state
    assert "retired_tool_call_ids" not in failed["runtime"]["extensions"]
    assert "approval_reconciliations" not in failed["runtime"]["extensions"]
    monkeypatch.setattr(checkpoint, "commit_state", original)
    receipt = await agent.areconcile_approval_batch("thread", "run", **decision)
    assert await agent.areconcile_approval_batch("thread", "run", **decision) == receipt
    committed = checkpoint.load_state("reviewer", "thread", "run")
    assert committed["runtime"]["extensions"]["retired_tool_call_ids"] == ["call_1"]
    assert (
        committed["runtime"]["extensions"]["approval_reconciliations"]["repair"]
        == receipt
    )
    assert "pending_approvals" not in committed["runtime"]["extensions"]
    resumed = agent.watch_commits("thread", "run", after=before.cursor)
    page = await resumed.__anext__()
    assert page.events[0].data["event_type"] == "approval.reconciled"
    await resumed.aclose()
    assert (
        sum(
            event["event_type"] == "approval.reconciled"
            for event in checkpoint.load_events("reviewer", "thread", "run")
        )
        == 1
    )
    with pytest.raises(CheckpointConflictError):
        checkpoint.commit_state(
            "reviewer", "thread", "run", state, expected_revision=revision
        )
    assert calls == []


def test_competing_reconciliations_commit_only_one_decision(monkeypatch, tmp_path):
    checkpoint = SQLiteCheckpointStore(str(tmp_path / "race.db"))
    agent = make_agent(checkpoint, InMemoryApprovalStore(), [])
    with pytest.raises(TaskPauseRequestedError):
        agent("lookup", scope=scope())
    state = checkpoint.load_state("reviewer", "thread", "run")
    state["runtime"]["extensions"]["pending_approvals"]["phase"] = "executing"
    claimed = checkpoint.commit_state("reviewer", "thread", "run", state)
    original, barrier = checkpoint.load_state, Barrier(2)

    def simultaneous_read(*args):
        value = original(*args)
        barrier.wait(timeout=5)
        return value

    def resolve(number):
        try:
            return agent.reconcile_approval_batch(
                "thread",
                "run",
                expected_revision=claimed.revision,
                decision_id=f"repair:{number}",
                decided_by="operator",
                reason="verified effects",
                worker_stopped=True,
                results={"call_1": f"confirmed:{number}"},
            )
        except CheckpointConflictError:
            return None

    try:
        with monkeypatch.context() as patch:
            patch.setattr(checkpoint, "load_state", simultaneous_read)
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(resolve, [1, 2]))
        assert sum(result is not None for result in results) == 1
        assert (
            sum(
                event["event_type"] == "approval.reconciled"
                for event in checkpoint.load_events("reviewer", "thread", "run")
            )
            == 1
        )
    finally:
        checkpoint.close()
