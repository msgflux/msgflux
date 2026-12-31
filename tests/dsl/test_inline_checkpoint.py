"""Tests for durable Inline checkpoints, replay, and time travel."""

from __future__ import annotations

import asyncio

import pytest

import msgflux as mf
from msgflux.core.update import Update
from msgflux.dsl.inline import Inline, InlineCheckpointStore


@pytest.fixture
def store(tmp_path):
    instance = InlineCheckpointStore(tmp_path / "inline.sqlite3")
    try:
        yield instance
    finally:
        instance.close()


def _arithmetic_modules(log: list[str] | None = None):
    log = log if log is not None else []

    def start(state):
        log.append("start")
        return {"a": state.get("seed", 0)}

    def bump_a(state):
        log.append("bump_a")
        return {"a": state["a"] + 1}

    def bump_b(state):
        log.append("bump_b")
        return {"b": state["a"] + 1}

    def finish(state):
        log.append("finish")
        return {"result": state["b"] * 10}

    return log, {
        "start": start,
        "bump_a": bump_a,
        "bump_b": bump_b,
        "finish": finish,
    }


def test_durable_run_stores_checkpoints_and_time_travel_state(store):
    log, modules = _arithmetic_modules()
    pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        namespace="workflows",
        session_id="session-1",
        run_id="run-1",
    )

    result = pipeline({"seed": 1})

    assert result == {"seed": 1, "a": 2, "b": 3, "result": 30}
    assert log == ["start", "bump_a", "bump_b", "finish"]
    assert pipeline.last_run_id == "run-1"

    run = store.get_run("run-1")
    assert run is not None
    assert run.status == "completed"
    assert run.namespace == "workflows"
    assert run.session_id == "session-1"
    assert store.load_result("run-1") == result

    checkpoints = store.list_checkpoints("run-1")
    assert [item.revision for item in checkpoints] == [1, 2, 3, 4]
    assert [item.modules for item in checkpoints] == [
        ("start",),
        ("bump_a",),
        ("bump_b",),
        ("finish",),
    ]
    assert store.get_checkpoint("run-1", 0) == {"seed": 1}
    assert store.get_checkpoint("run-1", 1) == {"seed": 1, "a": 1}
    assert store.get_checkpoint("run-1", 2) == {"seed": 1, "a": 2}
    assert store.get_checkpoint("run-1", 3) == {
        "seed": 1,
        "a": 2,
        "b": 3,
    }
    assert store.get_checkpoint("run-1", 4) == result


def test_completed_run_replays_without_reexecuting_modules(store):
    log, modules = _arithmetic_modules()
    pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        namespace="workflows",
        run_id="run-complete",
    )
    first = pipeline({"seed": 1})
    log.clear()

    assert pipeline() == first
    assert pipeline({"seed": 1}) == first
    assert log == []


@pytest.mark.asyncio
async def test_concurrent_calls_with_same_run_id_are_rejected(store):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = 0

    async def slow(state):
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()
        return {"calls": calls}

    pipeline = Inline(
        "slow",
        {"slow": slow},
        checkpointer=store,
        run_id="shared-run",
    )
    first = asyncio.create_task(pipeline.acall({"seed": 1}))
    await started.wait()
    try:
        with pytest.raises(mf.InlineRunBusyError):
            await pipeline.acall({"seed": 1})
    finally:
        release.set()
    result = await first

    assert calls == 1
    assert result == {"seed": 1, "calls": 1}
    assert store.get_run("shared-run").status == "completed"
    assert store.load_result("shared-run") == result


@pytest.mark.asyncio
async def test_active_async_step_renews_lease_and_blocks_second_caller(store):
    started = asyncio.Event()
    release = asyncio.Event()
    calls = []

    async def slow(state):
        calls.append(state["seed"])
        started.set()
        await release.wait()
        return {"done": True}

    pipeline = Inline(
        "slow",
        {"slow": slow},
        checkpointer=store,
        run_id="heartbeat-async",
        lease_seconds=0.2,
    )
    first = asyncio.create_task(pipeline.acall({"seed": 1}))
    await started.wait()
    try:
        await asyncio.sleep(0.3)
        with pytest.raises(mf.InlineRunBusyError):
            await Inline(
                "slow",
                {"slow": slow},
                checkpointer=store,
                run_id="heartbeat-async",
                lease_seconds=0.2,
            ).acall({"seed": 1})
        assert calls == [1]
    finally:
        release.set()
    result = await first
    assert result == {"seed": 1, "done": True}
    assert store.load_result("heartbeat-async") == result


def test_active_sync_step_renews_lease_and_blocks_second_caller(store):
    import threading
    import time

    started = threading.Event()
    release = threading.Event()
    calls = []

    def slow(state):
        calls.append(state["seed"])
        started.set()
        if not release.wait(timeout=2):
            raise RuntimeError("timed out waiting for release")
        return {"done": True}

    pipeline = Inline(
        "slow",
        {"slow": slow},
        checkpointer=store,
        run_id="heartbeat-sync",
        lease_seconds=0.2,
    )
    outcome = {}

    def run_first():
        try:
            outcome["value"] = pipeline({"seed": 1})
        except BaseException as error:  # pragma: no cover - asserted below
            outcome["error"] = error

    thread = threading.Thread(target=run_first)
    thread.start()
    assert started.wait(timeout=2)
    try:
        time.sleep(0.3)
        with pytest.raises(mf.InlineRunBusyError):
            Inline(
                "slow",
                {"slow": slow},
                checkpointer=store,
                run_id="heartbeat-sync",
                lease_seconds=0.2,
            )({"seed": 1})
        assert calls == [1]
    finally:
        release.set()
        thread.join(timeout=3)
    assert not thread.is_alive()
    assert "error" not in outcome
    assert outcome["value"] == {"seed": 1, "done": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("should_fail", [False, True])
async def test_async_heartbeat_stop_does_not_block_event_loop(
    store, monkeypatch, should_fail
):
    import threading
    import time

    entered = threading.Event()
    release = threading.Event()
    original_renew = store.renew_run_lease

    def blocking_renew(run_id, *, owner, lease_seconds):
        entered.set()
        release.wait(timeout=2)
        return original_renew(run_id, owner=owner, lease_seconds=lease_seconds)

    monkeypatch.setattr(store, "renew_run_lease", blocking_renew)

    started = asyncio.Event()
    finish = asyncio.Event()

    async def step(state):
        started.set()
        await finish.wait()
        if should_fail:
            raise ValueError("boom")
        return {"done": True}

    pipeline = Inline(
        "step",
        {"step": step},
        checkpointer=store,
        run_id=f"nonblocking-{should_fail}",
        lease_seconds=0.05,
    )
    task = asyncio.create_task(pipeline.acall({"seed": 1}))
    await started.wait()
    assert await asyncio.to_thread(entered.wait, 1.0)

    probe_ran = asyncio.Event()

    async def probe():
        await asyncio.sleep(0.01)
        probe_ran.set()

    timer = threading.Timer(0.3, release.set)
    timer.start()
    try:
        asyncio.create_task(probe())
        started_at = time.monotonic()
        finish.set()
        await probe_ran.wait()
        assert time.monotonic() - started_at < 0.15
        if should_fail:
            with pytest.raises(RuntimeError, match="boom"):
                await task
        else:
            assert await task == {"seed": 1, "done": True}
    finally:
        release.set()
        timer.cancel()
        if not task.done():
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_concurrent_call_does_not_execute_module_or_fail_active_run(store):
    entered = asyncio.Event()
    release = asyncio.Event()
    executed = []

    async def step(state):
        executed.append(state["seed"])
        entered.set()
        await release.wait()
        return {"value": 41}

    pipeline = Inline(
        "step",
        {"step": step},
        checkpointer=store,
        run_id="busy-run",
    )
    active = asyncio.create_task(pipeline.acall({"seed": 7}))
    await entered.wait()
    with pytest.raises(mf.InlineRunBusyError):
        await Inline(
            "step",
            {"step": step},
            checkpointer=store,
            run_id="busy-run",
        ).acall({"seed": 7})
    assert executed == [7]
    assert store.get_run("busy-run").status == "running"
    release.set()
    assert await active == {"seed": 7, "value": 41}
    assert executed == [7]


def test_resume_rejects_different_initial_state_or_definition(store):
    _, modules = _arithmetic_modules()
    pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        run_id="run-check",
    )
    pipeline({"seed": 1})

    with pytest.raises(ValueError, match="different initial state"):
        pipeline({"seed": 2})

    other = Inline(
        "start -> bump_a -> bump_b",
        modules,
        checkpointer=store,
        run_id="run-check",
    )
    with pytest.raises(ValueError, match="different Inline definition"):
        other()


def test_resume_rejects_type_different_initial_state_without_schema(store):
    pipeline = Inline(
        "noop",
        {"noop": lambda state: {"done": True}},
        checkpointer=store,
        run_id="typed-initial",
    )
    assert pipeline({"flag": True}) == {"flag": True, "done": True}
    with pytest.raises(ValueError, match="different initial state"):
        pipeline({"flag": 1})

    nested = Inline(
        "noop",
        {"noop": lambda state: {"done": True}},
        checkpointer=store,
        run_id="typed-nested-initial",
    )
    assert nested({"inner": {"flag": True}}) == {
        "inner": {"flag": True},
        "done": True,
    }
    with pytest.raises(ValueError, match="different initial state"):
        nested({"inner": {"flag": 1}})


def test_state_schema_validates_received_initial_state_on_replay(store):
    import msgspec

    pipeline = Inline(
        "noop",
        {"noop": lambda state: {"approved": True}},
        checkpointer=store,
        run_id="schema-replay",
        state_schema=dict[str, bool],
    )
    first = pipeline({"approved": True})
    assert first == {"approved": True}

    with pytest.raises(msgspec.ValidationError, match="Expected `bool`"):
        pipeline({"approved": 1})
    with pytest.raises(ValueError, match="different initial state"):
        pipeline({"approved": False})


def test_resume_rejects_namespace_and_session_mismatch(store):
    _, modules = _arithmetic_modules()
    pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        namespace="ns-a",
        session_id="session-a",
        run_id="run-meta",
    )
    pipeline({"seed": 0})

    with pytest.raises(ValueError, match="belongs to namespace"):
        Inline(
            "start -> bump_a -> bump_b -> finish",
            modules,
            checkpointer=store,
            namespace="ns-b",
            session_id="session-a",
            run_id="run-meta",
        )()
    with pytest.raises(ValueError, match="belongs to namespace"):
        Inline(
            "start -> bump_a -> bump_b -> finish",
            modules,
            checkpointer=store,
            namespace="ns-a",
            session_id="session-b",
            run_id="run-meta",
        )()


def test_run_id_is_generated_when_checkpointer_is_used(store):
    _, modules = _arithmetic_modules()
    pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
    )
    result = pipeline({"seed": 0})
    assert result["result"] == 20
    assert pipeline.last_run_id is not None
    run = store.get_run(pipeline.last_run_id)
    assert run is not None and run.status == "completed"


def test_crash_after_checkpoint_resumes_from_last_completed_step(store):
    calls = []
    fail = {"b": True}

    def a(state):
        calls.append("a")
        return {"a": 1}

    def b(state):
        calls.append("b")
        if fail["b"]:
            raise ValueError("boom")
        return {"b": state["a"] + 1}

    def c(state):
        calls.append("c")
        return {"c": state["b"] + 1}

    modules = {"a": a, "b": b, "c": c}
    pipeline = Inline(
        "a -> b -> c",
        modules,
        checkpointer=store,
        run_id="run-crash",
    )

    with pytest.raises(RuntimeError, match="boom"):
        pipeline({"seed": 0})

    assert calls == ["a", "b"]
    failed = store.get_run("run-crash")
    assert failed is not None
    assert failed.status == "failed"
    assert failed.error is not None and "boom" in failed.error
    assert [item.revision for item in store.list_checkpoints("run-crash")] == [1]
    assert store.get_checkpoint("run-crash", 1) == {"seed": 0, "a": 1}

    fail["b"] = False
    calls.clear()
    result = pipeline({"seed": 0})

    assert calls == ["b", "c"]
    assert result == {"seed": 0, "a": 1, "b": 2, "c": 3}
    assert store.get_run("run-crash").status == "completed"
    assert [item.revision for item in store.list_checkpoints("run-crash")] == [1, 2, 3]


@pytest.mark.asyncio
async def test_async_crash_resume_and_time_travel(store):
    calls = []
    fail = {"b": True}

    async def a(state):
        calls.append("a")
        return Update().set("a", 1)

    async def b(state):
        calls.append("b")
        if fail["b"]:
            raise ValueError("async-boom")
        return {"b": state["a"] + 1}

    async def c(state):
        calls.append("c")
        return {"c": state["b"] * 10}

    modules = {"a": a, "b": b, "c": c}
    pipeline = Inline(
        "a -> b -> c",
        modules,
        checkpointer=store,
        run_id="async-run",
    )
    with pytest.raises(RuntimeError, match="async-boom"):
        await pipeline.acall({"seed": 0})
    assert calls == ["a", "b"]
    assert [item.revision for item in store.list_checkpoints("async-run")] == [1]

    fail["b"] = False
    calls.clear()
    result = await pipeline.acall({"seed": 0})
    assert calls == ["b", "c"]
    assert result == {"seed": 0, "a": 1, "b": 2, "c": 20}

    store.fork_run("async-run", 2, "async-fork", state={"a": 10, "b": 11})
    calls.clear()
    fork_pipeline = Inline(
        "a -> b -> c",
        modules,
        checkpointer=store,
        run_id="async-fork",
    )
    fork_result = await fork_pipeline.acall()
    assert calls == ["c"]
    assert fork_result == {"a": 10, "b": 11, "c": 110}


def test_fork_from_historical_checkpoint_continues_without_prefix(store):
    log, modules = _arithmetic_modules()
    pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        run_id="run-history",
    )
    original = pipeline({"seed": 1})

    fork = store.fork_run("run-history", 2, "run-branch")
    assert fork.parent_run_id == "run-history"
    assert fork.fork_revision == 2
    assert store.get_checkpoint("run-branch", 2) == store.get_checkpoint(
        "run-history", 2
    )
    assert [item.revision for item in store.list_checkpoints("run-branch")] == [
        1,
        2,
    ]

    log.clear()
    branch_pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        run_id="run-branch",
    )
    branch_result = branch_pipeline()
    assert branch_result == original
    assert log == ["bump_b", "finish"]
    assert [item.revision for item in store.list_checkpoints("run-branch")] == [
        1,
        2,
        3,
        4,
    ]


def test_fork_with_state_override_skips_fork_revision_and_continues(store):
    log, modules = _arithmetic_modules()
    pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        run_id="run-original",
    )
    pipeline({"seed": 1})

    override = {"seed": 1, "a": 10, "note": "time-travel"}
    store.fork_run("run-original", 2, "run-override", state=override)
    assert store.get_checkpoint("run-override", 2) == override
    assert store.get_checkpoint("run-override", 0) == {"seed": 1}

    log.clear()
    branch_pipeline = Inline(
        "start -> bump_a -> bump_b -> finish",
        modules,
        checkpointer=store,
        run_id="run-override",
    )
    result = branch_pipeline()
    assert log == ["bump_b", "finish"]
    assert result == {
        "seed": 1,
        "a": 10,
        "note": "time-travel",
        "b": 11,
        "result": 110,
    }


def test_fork_at_revision_zero_can_replace_initial_state(store):
    def increment(state):
        return {"n": state["n"] + 1}

    pipeline = Inline(
        "inc -> inc -> inc",
        {"inc": increment},
        checkpointer=store,
        run_id="run-zero",
    )
    assert pipeline({"n": 0}) == {"n": 3}

    store.fork_run("run-zero", 0, "run-zero-override", state={"n": 10})
    assert store.get_checkpoint("run-zero-override", 0) == {"n": 10}
    branch = Inline(
        "inc -> inc -> inc",
        {"inc": increment},
        checkpointer=store,
        run_id="run-zero-override",
    )
    assert branch() == {"n": 13}


def test_fork_mid_loop_with_override_changes_control_flow(store):
    calls = []

    def increment(state):
        calls.append(state["counter"])
        return {"counter": state["counter"] + 1}

    modules = {"increment": increment}
    pipeline = Inline(
        "@{counter < 4}: increment;",
        modules,
        checkpointer=store,
        run_id="loop-run",
    )
    assert pipeline({"counter": 0}) == {"counter": 4}
    assert calls == [0, 1, 2, 3]

    store.fork_run("loop-run", 2, "loop-fork", state={"counter": 10})
    calls.clear()
    fork_pipeline = Inline(
        "@{counter < 4}: increment;",
        modules,
        checkpointer=store,
        run_id="loop-fork",
    )
    assert fork_pipeline() == {"counter": 10}
    assert calls == []
    assert store.get_checkpoint("loop-fork", 2) == {"counter": 10}
    assert [item.revision for item in store.list_checkpoints("loop-fork")] == [1, 2]


def test_validator_failure_is_not_checkpointed_and_can_resume(store):
    calls = []
    allow_bad = {"value": False}

    def validator(state):
        if state.get("bad") and not allow_bad["value"]:
            raise ValueError("invalid workflow state")

    def step1(state):
        calls.append("step1")
        return {"a": 1}

    def step2(state):
        calls.append("step2")
        return {"bad": True}

    pipeline = Inline(
        "step1 -> step2",
        {"step1": step1, "step2": step2},
        checkpointer=store,
        run_id="validated-run",
        state_validator=validator,
    )
    with pytest.raises(ValueError, match="invalid workflow state"):
        pipeline({"seed": 0})
    assert calls == ["step1", "step2"]
    failed = store.get_run("validated-run")
    assert failed is not None and failed.status == "failed"
    assert [item.revision for item in store.list_checkpoints("validated-run")] == [1]
    assert store.get_checkpoint("validated-run", 1) == {"seed": 0, "a": 1}

    allow_bad["value"] = True
    calls.clear()
    assert pipeline() == {"seed": 0, "a": 1, "bad": True}
    assert calls == ["step2"]
    assert store.get_run("validated-run").status == "completed"
    assert [item.revision for item in store.list_checkpoints("validated-run")] == [
        1,
        2,
    ]


def test_state_schema_failure_is_not_checkpointed(store):
    import msgspec

    class WorkflowState(msgspec.Struct):
        value: int

    def step(state):
        return {"value": True}

    pipeline = Inline(
        "step",
        {"step": step},
        checkpointer=store,
        run_id="schema-failure",
        state_schema=WorkflowState,
    )
    with pytest.raises(msgspec.ValidationError, match="Expected `int`"):
        pipeline({"value": 0})
    failed = store.get_run("schema-failure")
    assert failed is not None and failed.status == "failed"
    assert store.list_checkpoints("schema-failure") == []


def test_validator_rejects_invalid_initial_state_before_creating_run(store):
    def validator(state):
        if type(state.get("flag")) is not bool:
            raise TypeError("`flag` must be a bool")

    pipeline = Inline(
        "noop",
        {"noop": lambda state: {"ok": True}},
        checkpointer=store,
        run_id="invalid-initial",
        state_validator=validator,
    )
    with pytest.raises(TypeError, match="bool"):
        pipeline({"flag": 1})
    assert store.get_run("invalid-initial") is None


def test_fork_validation_errors(store):
    _, modules = _arithmetic_modules()
    pipeline = Inline(
        "start",
        modules,
        checkpointer=store,
        run_id="source",
    )
    pipeline({"seed": 0})

    with pytest.raises(ValueError, match="Source run"):
        store.fork_run("missing", 1, "new")
    with pytest.raises(ValueError, match="Checkpoint revision 9 not found"):
        store.fork_run("source", 9, "new")
    with pytest.raises(ValueError, match="already exists"):
        store.fork_run("source", 1, "source")
    with pytest.raises(ValueError, match="non-negative"):
        store.fork_run("source", -1, "new")
    with pytest.raises(TypeError, match="revision"):
        store.fork_run("source", True, "new")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not found"):
        store.get_checkpoint("missing", 0)

    class BadValue:
        pass

    with pytest.raises(ValueError, match="not msgpack-serializable"):
        store.fork_run("source", 1, "new-bad", state={"bad": BadValue()})


def test_checkpoint_store_reopens_and_keeps_history(tmp_path):
    path = tmp_path / "nested" / "inline.sqlite3"
    log, modules = _arithmetic_modules()
    first_store = InlineCheckpointStore(path)
    try:
        pipeline = Inline(
            "start -> bump_a -> bump_b -> finish",
            modules,
            checkpointer=first_store,
            run_id="persisted",
        )
        first = pipeline({"seed": 2})
        assert first["result"] == 40
    finally:
        first_store.close()

    second_store = InlineCheckpointStore(path)
    try:
        assert second_store.get_checkpoint("persisted", 2) == {
            "seed": 2,
            "a": 3,
        }
        second_store.fork_run("persisted", 2, "persisted-fork")
        log.clear()
        branch = Inline(
            "start -> bump_a -> bump_b -> finish",
            modules,
            checkpointer=second_store,
            run_id="persisted-fork",
        )
        assert branch()["result"] == 40
        assert log == ["bump_b", "finish"]
    finally:
        second_store.close()


def test_store_list_runs_and_delete(store):
    _, modules = _arithmetic_modules()
    Inline(
        "start",
        modules,
        checkpointer=store,
        namespace="ns",
        session_id="s",
        run_id="r1",
    )({"seed": 0})
    Inline(
        "start",
        modules,
        checkpointer=store,
        namespace="ns",
        session_id="other",
        run_id="r2",
    )({"seed": 0})

    assert [run.run_id for run in store.list_runs(namespace="ns")] == ["r2", "r1"]
    assert [run.run_id for run in store.list_runs(session_id="s")] == ["r1"]
    assert store.list_runs(status="failed") == []
    assert store.delete_run("r1") is True
    assert store.delete_run("r1") is False
    assert store.get_run("r1") is None
    assert store.list_checkpoints("r1") == []


def test_invalid_state_and_delta_serialization_marks_failure(store):
    class NotSerializable:
        pass

    pipeline = Inline(
        "a",
        {"a": lambda state: {"ok": True}},
        checkpointer=store,
        run_id="bad-state",
    )
    with pytest.raises(ValueError, match="not msgpack-serializable"):
        pipeline({"obj": NotSerializable()})
    assert store.get_run("bad-state") is None

    def bad_delta(state):
        return {"obj": NotSerializable()}

    bad_pipeline = Inline(
        "bad",
        {"bad": bad_delta},
        checkpointer=store,
        run_id="bad-delta",
    )
    with pytest.raises(RuntimeError, match="Invalid delta returned by module"):
        bad_pipeline({"x": 1})
    run = store.get_run("bad-delta")
    assert run is not None
    assert run.status == "failed"
    assert "not msgpack-serializable" in (run.error or "")


def test_invalid_checkpoint_store_configuration(tmp_path):
    with pytest.raises(ValueError, match="synchronous"):
        InlineCheckpointStore(tmp_path / "x.db", synchronous="invalid")
    store = InlineCheckpointStore(tmp_path / "y.db")
    try:
        with pytest.raises(ValueError, match="not found"):
            store.get_checkpoint("missing", 0)
        with pytest.raises(ValueError, match="not found"):
            store.load_initial_state("missing")
        with pytest.raises(ValueError, match="Checkpoint revision"):
            store.get_checkpoint("r", 1)
    finally:
        store.close()


def test_public_exports():
    assert mf.InlineCheckpointStore is InlineCheckpointStore
    assert mf.CheckpointInfo is not None
    assert mf.RunInfo is not None


def _fork_modules():
    def first(state):
        return {"a": 1}

    def second(state):
        return {"b": state["a"] + 1}

    return {"first": first, "second": second}


def test_multigeneration_forks_preserve_state_overrides(store):
    modules = _fork_modules()
    original = Inline(
        "first -> second",
        modules,
        checkpointer=store,
        run_id="orig",
    )
    assert original({"seed": 0}) == {"seed": 0, "a": 1, "b": 2}

    store.fork_run("orig", 1, "f1", state={"seed": 0, "a": 10})
    f1 = Inline("first -> second", modules, checkpointer=store, run_id="f1")
    assert f1() == {"seed": 0, "a": 10, "b": 11}

    # Fork from the overridden run at the override revision.
    store.fork_run("f1", 1, "f2")
    f2 = Inline("first -> second", modules, checkpointer=store, run_id="f2")
    assert f2() == {"seed": 0, "a": 10, "b": 11}
    assert store.get_checkpoint("f2", 1) == {"seed": 0, "a": 10}

    # Fork from the overridden run after the override revision.
    store.fork_run("f1", 2, "f3")
    f3 = Inline("first -> second", modules, checkpointer=store, run_id="f3")
    assert f3() == {"seed": 0, "a": 10, "b": 11}

    # Override again on a grandchild fork at the same revision.
    store.fork_run("f1", 1, "f4", state={"seed": 0, "a": 20})
    f4 = Inline("first -> second", modules, checkpointer=store, run_id="f4")
    assert f4() == {"seed": 0, "a": 20, "b": 21}
    assert store.get_checkpoint("f4", 1) == {"seed": 0, "a": 20}


def test_fork_override_survives_loop_replay(store):
    calls = []

    def increment(state):
        calls.append(state["counter"])
        return {"counter": state["counter"] + 1}

    modules = {"increment": increment}
    expression = "@{counter < 4}: increment;"
    original = Inline(
        expression,
        modules,
        checkpointer=store,
        run_id="loop-orig",
    )
    assert original({"counter": 0}) == {"counter": 4}

    store.fork_run("loop-orig", 2, "loop-override", state={"counter": 10})
    override = Inline(
        expression,
        modules,
        checkpointer=store,
        run_id="loop-override",
    )
    assert override() == {"counter": 10}

    store.fork_run("loop-override", 2, "loop-grandchild")
    calls.clear()
    grandchild = Inline(
        expression,
        modules,
        checkpointer=store,
        run_id="loop-grandchild",
    )
    assert grandchild() == {"counter": 10}
    assert calls == []


def test_call_level_checkpointer_disable_and_fresh_run_id(store):
    _, modules = _arithmetic_modules()
    pipeline = Inline(
        "start",
        modules,
        checkpointer=store,
        run_id="fixed-run",
    )
    assert pipeline({"seed": 0}, checkpointer=None) == {"seed": 0, "a": 0}
    assert store.get_run("fixed-run") is None

    assert pipeline({"seed": 0}) == {"seed": 0, "a": 0}
    assert store.get_run("fixed-run").status == "completed"

    fresh = pipeline({"seed": 0}, run_id=None)
    assert fresh == {"seed": 0, "a": 0}
    assert pipeline.last_run_id not in (None, "fixed-run")
    assert store.get_run(pipeline.last_run_id).status == "completed"


def test_fork_override_changes_goto_branch(store):
    modules = {
        "prep": lambda state: {"score": state.get("input_score", 0)},
        "approve": lambda state: {"decision": "approved"},
        "reject": lambda state: {"decision": "rejected"},
    }
    expression = (
        "@entry: prep -> {score > 0.5 ? @goto(accept_node), @goto(reject_node)}\n"
        "@accept_node: approve\n"
        "@reject_node: reject"
    )
    original = Inline(
        expression,
        modules,
        checkpointer=store,
        run_id="graph-orig",
    )
    assert original({"input_score": 0.9}) == {
        "input_score": 0.9,
        "score": 0.9,
        "decision": "approved",
    }

    store.fork_run(
        "graph-orig",
        1,
        "graph-rejected",
        state={"input_score": 0.9, "score": 0.1},
    )
    branch = Inline(
        expression,
        modules,
        checkpointer=store,
        run_id="graph-rejected",
    )
    assert branch() == {
        "input_score": 0.9,
        "score": 0.1,
        "decision": "rejected",
    }
