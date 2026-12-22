"""The CodingSession and HTTP session facades share the same async contract."""

import asyncio
import socket
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")
uvicorn = pytest.importorskip("uvicorn")
pytest.importorskip("grpc")

from msgflux.coding import CodingSession
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.exceptions import TaskPauseRequestedError
from msgflux.models.response import ModelResponse
from msgflux.models.tool_call_agg import ToolCallAggregator
from msgflux.nn import Agent
from msgflux.runtime import (
    AgentApprovals,
    AgentWorkspace,
    ExecutionScope,
    InMemoryApprovalStore,
)
from msgflux.runtime.service import (
    AgentService,
    AgentSession,
    RunInspection,
    RunResult,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
    SQLiteServiceStore,
)
from msgflux.runtime.service.records import EventRecord, SnapshotRecord
from msgflux.runtime.service.grpc import (
    AgentServiceGrpcClient,
    create_service_server,
)
from msgflux.runtime.service.http import (
    AgentServiceClient,
    AgentServiceHTTPError,
    AgentSessionClient,
)
from msgflux.runtime.service.remote import AgentServiceRemoteError
from msgflux.runtime.service.http import create_service_app
from msgflux.runtime.events import _hub_event_sink
from msgflux.runtime.workspace.receipts import new_command_receipt
from msgflux.tools.builtin import AgentTool, WriteTool
from msgflux.tools.config import tool_config
from msgflux.utils.msgspec import msgspec_dumps

TOKEN = "coding-session-parity-token"


def _text(content):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add(content)
    return response


def _tool(name, arguments):
    calls = ToolCallAggregator()
    calls.process(0, "call-1", name, msgspec_dumps(arguments))
    response = ModelResponse()
    response.set_response_type("tool_call")
    response.add(calls)
    return response


def _agent(*, answer, tools=None, approvals=None, agent_dir=None, workspace=None):
    model = Mock()
    model.model_type = "chat_completion"
    agent = Agent(
        name="main",
        model=model,
        tools=tools,
        approvals=approvals,
        agent_dir=agent_dir,
        workspace=workspace,
        checkpoint_store=None if agent_dir else InMemoryCheckpointStore(),
    )
    agent.generator.aforward = AsyncMock(side_effect=answer)
    return agent


@asynccontextmanager
def _mark_foreign_attempt(service, thread_id, request_id):
    record = service.store.admit(thread_id, request_id, "in flight", "parity-test")
    assert service.store.claim(record, "previous-owner")


@asynccontextmanager
async def _session(kind, agent, thread_id, *, foreign_request=None):
    store = SQLiteServiceStore()
    service = AgentService(store=store)
    service.register(
        "main",
        lambda _thread: AgentSession(
            agent,
            approval_reviewer="human",
            scope_factory=lambda scope: scope.with_overrides(principal="executor"),
        ),
    )
    if kind == "local":
        try:
            thread = await service.open_thread("main", thread_id=thread_id)
            if foreign_request is not None:
                _mark_foreign_attempt(service, thread.thread_id, foreign_request)
            yield await CodingSession.from_service(service, thread.thread_id)
        finally:
            await service.aclose()
            store.close()
        return

    if kind == "grpc":
        server = create_service_server(service, token=TOKEN)
        await server.start()
        client = AgentServiceGrpcClient(server.address, token=TOKEN)
        try:
            session = await AgentSessionClient.open(
                client, thread_id=thread_id, agent_id="main"
            )
            if foreign_request is not None:
                _mark_foreign_attempt(service, session.thread_id, foreign_request)
            yield session
        finally:
            await client.aclose()
            await server.stop(0.2)
            await service.aclose()
            store.close()
        return

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    listener.setblocking(False)
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            create_service_app(service, token=TOKEN),
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
            ws="none",
            lifespan="on",
            timeout_graceful_shutdown=2,
        )
    )
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("HTTP server exited before startup")
            await asyncio.sleep(0.01)
        async with httpx2.AsyncClient() as http:
            client = AgentServiceClient(
                f"http://127.0.0.1:{port}", token=TOKEN, client=http
            )
            session = await AgentSessionClient.open(
                client, thread_id=thread_id, agent_id="main"
            )
            if foreign_request is not None:
                _mark_foreign_attempt(service, session.thread_id, foreign_request)
            yield session
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, timeout=5)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            listener.close()
            await service.aclose()
            store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_empty_history_is_typed_and_does_not_create_managed_thread_dirs(
    tmp_path, kind
):
    agent_dir = tmp_path / kind / "agent"
    agent_dir.mkdir(parents=True)
    agent = _agent(answer=lambda **_kwargs: _text("unused"), agent_dir=agent_dir)
    async with _session(kind, agent, "lazy-thread") as session:
        assert await session.runs() == ()
        assert await session.latest_run() is None
        with pytest.raises((KeyError, AgentServiceRemoteError)):
            await session.result()
        assert not (agent_dir / "threads").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_result_facades_select_latest_or_explicit_historical_run(kind):
    answers = iter(("first answer", "second answer"))
    agent = _agent(answer=lambda **_kwargs: _text(next(answers)))
    async with _session(kind, agent, "result-thread") as session:
        first = await session.prompt("first", request_id="first")
        assert (await session.wait("first")).status == "completed"
        second = await session.prompt("second", request_id="second")
        assert (await session.wait("second")).status == "completed"
        assert await session.result() == RunResult(
            session.thread_id, second.run_id, "completed", "second answer"
        )
        assert await session.result(first.run_id) == RunResult(
            session.thread_id, first.run_id, "completed", "first answer"
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_prompt_wait_receipt_and_run_summaries_share_types(kind):
    agent = _agent(answer=lambda **_kwargs: _text("finished"))
    async with _session(kind, agent, "typed-thread") as session:
        admitted = await session.prompt("hello", request_id="typed-request")
        settled = await asyncio.wait_for(session.wait("typed-request"), timeout=5)
        receipt = await session.receipt("typed-request")
        runs = await session.runs()
        latest = await session.latest_run()
        snapshot = await session.snapshot()

        assert type(admitted) is type(settled) is type(receipt)
        assert admitted.run_id == settled.run_id == receipt.run_id
        assert settled.status == receipt.status == "completed"
        assert runs and type(runs[0]) is type(latest)
        assert runs[0].run_id == latest.run_id == admitted.run_id
        assert isinstance(snapshot, SnapshotRecord)
        assert snapshot.thread_id == session.thread_id
        assert isinstance(snapshot.messages, tuple)
        assert all(isinstance(message, dict) for message in snapshot.messages)
        assert isinstance(snapshot.active_runs, tuple)
        assert all(isinstance(run, dict) for run in snapshot.active_runs)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_prompt_forwards_explicit_run_id_and_conflicts_on_reuse(kind):
    agent = _agent(answer=lambda **_kwargs: _text("explicit answer"))
    async with _session(kind, agent, f"explicit-run-{kind}") as session:
        admitted = await session.prompt(
            "hello",
            request_id="explicit-run-request",
            run_id="caller-run-1",
        )
        assert admitted.run_id == "caller-run-1"
        settled = await asyncio.wait_for(
            session.wait("explicit-run-request"), timeout=5
        )
        assert settled.run_id == "caller-run-1"
        assert (await session.receipt("explicit-run-request")).run_id == (
            "caller-run-1"
        )
        result = await session.result("caller-run-1")
        assert result.run_id == "caller-run-1"
        assert result.status == "completed"
        with pytest.raises(ServiceConflictError):
            await session.prompt(
                "hello",
                request_id="explicit-run-request",
                run_id="caller-run-2",
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
@pytest.mark.parametrize("approved", [False, True])
async def test_approval_resume_returns_receipt_for_same_run_and_is_observed_by_watch(
    kind,
    approved,
):
    calls = []

    def lookup(value):
        calls.append(value)
        return "found"

    agent = _agent(
        answer=None,
        tools=[lookup],
        approvals=AgentApprovals(
            InMemoryApprovalStore(), {"lookup": "v1"}, "policy-v1"
        ),
    )
    agent.generator.aforward = AsyncMock(
        side_effect=[_tool("lookup", {"value": "key"}), _text("done")]
    )
    async with _session(kind, agent, "approval-thread") as session:
        admitted = await session.prompt("look it up", request_id="approval-request")
        paused = await asyncio.wait_for(session.wait("approval-request"), timeout=5)
        assert paused.status == "paused"
        (review,) = await session.approval_reviews(admitted.run_id)
        await session.decide_approval(
            admitted.run_id,
            review.request_id,
            approved=approved,
            expected_revision=review.revision,
            feedback="Summarize the observed outcome.",
        )

        async with session.watch() as watcher:
            resume_receipt = await session.resume(admitted.run_id)
            assert resume_receipt.run_id == admitted.run_id
            events = []
            while True:
                event = await asyncio.wait_for(anext(watcher), timeout=5)
                events.append(event)
                if event.run_id == admitted.run_id and event.type == "run.end":
                    break

        settled = await asyncio.wait_for(session.wait("approval-request"), timeout=5)
        assert settled.status == "completed"
        assert calls == (["key"] if approved else [])
        items = agent.generator.aforward.call_args.kwargs["messages"]._to_state()[
            "items"
        ]
        (comment,) = [
            item for item in items if "approval_feedback" in item.get("metadata", {})
        ]
        (decision,) = comment["metadata"]["approval_feedback"]["reviews"]
        assert decision["approved"] is approved
        assert decision["feedback"] == "Summarize the observed outcome."
        assert all(isinstance(event, EventRecord) for event in events)
        assert all(isinstance(event.data, dict) for event in events)
        assert events[-1].run_id == admitted.run_id
        assert events[-1].type == "run.end"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_closing_watch_observer_leaves_service_producer_running(kind):
    entered, release = asyncio.Event(), asyncio.Event()

    async def answer(**_kwargs):
        entered.set()
        await release.wait()
        return _text("survived observer")

    agent = _agent(answer=answer)
    async with _session(kind, agent, "observer-thread") as session:
        async with session.watch() as watcher:
            admitted = await session.prompt("wait", request_id="observer-request")
            await asyncio.wait_for(entered.wait(), timeout=5)
        assert (await session.receipt("observer-request")).status == "running"
        release.set()
        settled = await asyncio.wait_for(session.wait("observer-request"), timeout=5)
        assert settled.status == "completed"
        assert admitted.run_id == settled.run_id


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_reconnect_snapshot_and_events_cover_run_after_observer_closes(kind):
    entered, release = asyncio.Event(), asyncio.Event()

    async def answer(**_kwargs):
        entered.set()
        await release.wait()
        return _text("completed after reconnect")

    agent = _agent(answer=answer)
    async with _session(kind, agent, "reconnect-thread") as session:
        first_context = session.watch()
        first = await first_context.__aenter__()
        try:
            admitted = await session.prompt("continue", request_id="reconnect-request")
            first_event = await asyncio.wait_for(anext(first), timeout=5)
            assert first_event.run_id == admitted.run_id
            await asyncio.wait_for(entered.wait(), timeout=5)
        finally:
            await first_context.__aexit__(None, None, None)

        second_context = session.watch()
        second = await second_context.__aenter__()
        try:
            snapshot = second.snapshot
            assert isinstance(snapshot, SnapshotRecord)
            assert snapshot.thread_id == session.thread_id
            assert any(
                isinstance(run, dict) and run.get("run_id") == admitted.run_id
                for run in snapshot.active_runs
            )
            release.set()
            events = []
            while True:
                event = await asyncio.wait_for(anext(second), timeout=5)
                events.append(event)
                if event.run_id == admitted.run_id and event.type == "run.end":
                    break
        finally:
            await second_context.__aexit__(None, None, None)

        assert events
        assert all(isinstance(event, EventRecord) for event in events)
        assert all(event.run_id == admitted.run_id for event in events)
        assert events[-1].type == "run.end"
        assert (await session.wait("reconnect-request")).status == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_read_only_workspace_errors_are_delivered_and_do_not_write(
    tmp_path, kind
):
    root = tmp_path / kind / "workspace"
    root.mkdir(parents=True)
    workspace = AgentWorkspace.local(root, read_only=True)
    requests = 0
    model_feedback = []

    async def answer(**kwargs):
        nonlocal requests
        requests += 1
        if requests == 1:
            return _tool("write", {"path": "blocked.txt", "content": "no"})
        model_feedback.extend(kwargs["messages"].to_chatml())
        return _text("write was blocked")

    agent = _agent(answer=answer, tools=[WriteTool()], workspace=workspace)
    try:
        async with _session(kind, agent, "readonly-thread") as session:
            watch_context = session.watch()
            watcher = await watch_context.__aenter__()
            try:
                admitted = await session.prompt("write a file", request_id="readonly")
                events = []
                while True:
                    event = await asyncio.wait_for(anext(watcher), timeout=5)
                    events.append(event)
                    if event.run_id == admitted.run_id and event.type == "run.end":
                        break
            finally:
                await watch_context.__aexit__(None, None, None)
            settled = await asyncio.wait_for(session.wait("readonly"), timeout=5)
            assert settled.status == "completed"
            assert admitted.run_id == settled.run_id
            assert not (root / "blocked.txt").exists()
            assert agent.generator.aforward.await_count == 2
            assert "workspace is read-only" in str(model_feedback).lower()
            tool_end = next(event for event in events if event.type == "tool.end")
            assert all(isinstance(event, EventRecord) for event in events)
            assert "workspace is read-only" in tool_end.data["error"].lower()
    finally:
        await workspace.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_resuming_terminal_run_returns_its_receipt_without_a_new_execution(kind):
    agent = _agent(answer=lambda **_kwargs: _text("finished"))
    async with _session(kind, agent, "terminal-resume-thread") as session:
        admitted = await session.prompt("finish", request_id="terminal-request")
        settled = await asyncio.wait_for(session.wait("terminal-request"), timeout=5)
        resumed = await session.resume(admitted.run_id)

        assert settled.status == resumed.status == "completed"
        assert resumed.run_id == settled.run_id == admitted.run_id
        assert await session.receipt("terminal-request") == resumed
        assert agent.generator.aforward.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_invalid_run_and_unknown_request_fail_without_creating_managed_state(
    tmp_path, kind
):
    agent_dir = tmp_path / kind / "managed-agent"
    agent_dir.mkdir(parents=True)
    agent = _agent(answer=lambda **_kwargs: _text("unused"), agent_dir=agent_dir)
    async with _session(kind, agent, "invalid-id-thread") as session:
        if kind == "local":
            with pytest.raises(ValueError):
                await session.resume(" ")
        else:
            with pytest.raises(AgentServiceRemoteError) as invalid_run_error:
                await session.resume(" ")
            assert invalid_run_error.value.code == "invalid_request"
            if kind == "http":
                assert invalid_run_error.value.status_code == 422
        with pytest.raises(ServiceRecoveryRequiredError):
            await session.resume("unknown-run")

        if kind == "local":
            with pytest.raises(KeyError):
                await session.receipt("unknown-request")
            with pytest.raises(KeyError):
                await session.wait("unknown-request")
        else:
            with pytest.raises(AgentServiceRemoteError) as receipt_error:
                await session.receipt("unknown-request")
            assert receipt_error.value.code == "not_found"
            if kind == "http":
                assert receipt_error.value.status_code == 404
            with pytest.raises(AgentServiceRemoteError) as wait_error:
                await session.wait("unknown-request", poll_interval=0.01)
            assert wait_error.value.code == "not_found"
            if kind == "http":
                assert wait_error.value.status_code == 404

        assert not (agent_dir / "threads").exists()
        assert not (agent_dir / "runtime").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_unresolved_command_receipt_reason_survives_prompt_and_resume(kind):
    async def pause_once(**_kwargs):
        raise TaskPauseRequestedError(message="seed paused admission")

    agent = _agent(answer=pause_once)
    async with _session(kind, agent, f"command-recovery-{kind}") as session:
        admitted = await session.prompt("seed prior run", request_id="seed-request")
        paused = await asyncio.wait_for(session.wait("seed-request"), timeout=5)
        assert paused.status == "paused"
        model_calls = agent.generator.aforward.await_count

        receipt = new_command_receipt(
            workspace_reference=None,
            backend="local",
            run_id=admitted.run_id,
            tool_call_id="uncertain-command",
            message_offset=1,
        )
        agent.checkpoint_store.save_state(
            agent.get_module_name(),
            session.thread_id,
            admitted.run_id,
            {
                "schema_version": 1,
                "status": "interrupted",
                "scope": {
                    "namespace": agent.get_module_name(),
                    "thread_id": session.thread_id,
                    "run_id": admitted.run_id,
                },
                "messages": {
                    "items": [],
                    "metadata": {},
                    "thread_id": session.thread_id,
                },
                "runtime": {
                    "schema_version": 1,
                    "extensions": {"command_receipts": [receipt.to_dict()]},
                },
            },
        )
        runs_before = await session.runs()

        with pytest.raises(ServiceRecoveryRequiredError, match="host reconciliation"):
            await session.resume(admitted.run_id)
        with pytest.raises(ServiceRecoveryRequiredError, match="host reconciliation"):
            await session.prompt(
                "do not admit while command is uncertain",
                request_id="blocked-request",
            )

        assert (await session.receipt("seed-request")).status == "paused"
        assert (await session.runs()) == runs_before
        assert agent.generator.aforward.await_count == model_calls
        if kind == "local":
            with pytest.raises(KeyError):
                await session.receipt("blocked-request")
        else:
            with pytest.raises(AgentServiceRemoteError) as missing:
                await session.receipt("blocked-request")
            assert missing.value.code == "not_found"
            if kind == "http":
                assert missing.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_cancelling_waiter_does_not_cancel_service_owned_execution(kind):
    entered, release = asyncio.Event(), asyncio.Event()

    async def answer(**_kwargs):
        entered.set()
        await release.wait()
        return _text("producer completed")

    agent = _agent(answer=answer)
    async with _session(kind, agent, "wait-cancel-thread") as session:
        admitted = await session.prompt("keep working", request_id="wait-cancel")
        await asyncio.wait_for(entered.wait(), timeout=5)
        waiter = asyncio.create_task(session.wait("wait-cancel"))
        await asyncio.sleep(0)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter

        assert (await session.receipt("wait-cancel")).status == "running"
        release.set()
        settled = await asyncio.wait_for(session.wait("wait-cancel"), timeout=5)
        assert settled.status == "completed"
        assert settled.run_id == admitted.run_id
        assert agent.generator.aforward.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_foreign_owned_wait_has_bounded_known_recovery_behavior(kind):
    agent = _agent(answer=lambda **_kwargs: _text("unused"))
    async with _session(
        kind,
        agent,
        "foreign-wait-thread",
        foreign_request="foreign-request",
    ) as session:
        with pytest.raises(ServiceRecoveryRequiredError):
            if kind == "local":
                await session.wait("foreign-request")
            else:
                # Keep the public 50 ms poll interval; the owner check is
                # returned immediately by the receipt endpoint's wait mode.
                await session.wait("foreign-request")
        assert (await session.receipt("foreign-request")).status == "running"
        assert agent.generator.aforward.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_unknown_id_is_not_lazy_or_mutating(tmp_path, kind):
    agent_dir = tmp_path / kind / "managed-agent"
    agent_dir.mkdir(parents=True)
    agent = _agent(answer=lambda **_kwargs: _text("unused"), agent_dir=agent_dir)
    async with _session(kind, agent, "inspect-unknown-thread") as session:
        if kind == "local":
            with pytest.raises(KeyError):
                await session.inspect_run("missing-run")
        else:
            with pytest.raises(AgentServiceRemoteError) as missing:
                await session.inspect_run("missing-run")
            assert missing.value.code == "not_found"
            if kind == "http":
                assert missing.value.status_code == 404

        assert not (agent_dir / "threads").exists()
        assert not (agent_dir / "runtime").exists()
        assert agent.generator.aforward.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_active_reports_local_worker_without_mutating(kind):
    entered, release = asyncio.Event(), asyncio.Event()

    async def answer(**_kwargs):
        entered.set()
        await release.wait()
        return _text("finished")

    agent = _agent(answer=answer)
    async with _session(kind, agent, "inspect-active-thread") as session:
        admitted = await session.prompt("hold open", request_id="inspect-active")
        await asyncio.wait_for(entered.wait(), timeout=5)
        receipt_before = await session.receipt("inspect-active")
        inspection = await session.inspect_run(admitted.run_id)

        assert inspection.run_id == admitted.run_id
        assert inspection.receipt == receipt_before
        assert inspection.receipt.status == "running"
        assert inspection.local_worker is True
        assert inspection.requires_quiescence is False
        assert agent.generator.aforward.await_count == 1
        release.set()
        settled = await asyncio.wait_for(session.wait("inspect-active"), timeout=5)
        assert settled.status == "completed"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_failed_provider_preserves_receipt_error_in_reasons(kind):
    async def fail(**_kwargs):
        raise RuntimeError("provider unavailable for inspection")

    agent = _agent(answer=fail)
    async with _session(kind, agent, "inspect-failed-thread") as session:
        admitted = await session.prompt("fail", request_id="inspect-failed")
        receipt = await asyncio.wait_for(session.wait("inspect-failed"), timeout=5)
        inspection = await session.inspect_run(admitted.run_id)

        assert receipt.status == "failed"
        assert receipt.error
        assert inspection.receipt == receipt
        assert any(receipt.error in reason for reason in inspection.reasons)
        assert inspection.local_worker is False
        assert inspection.requires_quiescence is False
        assert agent.generator.aforward.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_preserves_terminal_receipt_and_paused_checkpoint_disagreement(
    kind,
):
    agent = _agent(answer=lambda **_kwargs: _text("completed"))
    async with _session(kind, agent, "inspect-status-disagreement-thread") as session:
        admitted = await session.prompt("complete", request_id="inspect-disagreement")
        receipt = await asyncio.wait_for(
            session.wait("inspect-disagreement"), timeout=5
        )
        assert receipt.status == "completed"
        model_calls = agent.generator.aforward.await_count

        checkpoint = dict(
            agent.checkpoint_store.load_state(
                agent.get_module_name(), session.thread_id, admitted.run_id
            )
        )
        checkpoint["status"] = "paused"
        agent.checkpoint_store.save_state(
            agent.get_module_name(), session.thread_id, admitted.run_id, checkpoint
        )
        saved_checkpoint = agent.checkpoint_store.load_state(
            agent.get_module_name(), session.thread_id, admitted.run_id
        )
        saved_revision = saved_checkpoint.get("_checkpoint", {}).get("revision")

        inspection = await session.inspect_run(admitted.run_id)

        assert inspection.receipt == receipt
        assert inspection.receipt.status == "completed"
        assert inspection.checkpoint_status == "paused"
        assert any(
            "Admission and checkpoint statuses differ" in reason
            for reason in inspection.reasons
        )
        assert inspection.requires_quiescence is False
        if type(saved_revision) is int:
            assert inspection.checkpoint_revision == saved_revision

        # A terminal service receipt remains authoritative for resume; the
        # conflicting checkpoint is diagnostic evidence, not a new execution.
        resumed = await session.resume(admitted.run_id)
        assert resumed == receipt
        assert agent.generator.aforward.await_count == model_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_paused_approval_reports_phase_without_mutation(kind):
    def lookup(value):
        return value

    agent = _agent(
        answer=None,
        tools=[lookup],
        approvals=AgentApprovals(
            InMemoryApprovalStore(), {"lookup": "v1"}, "policy-v1"
        ),
    )
    agent.generator.aforward = AsyncMock(
        side_effect=[_tool("lookup", {"value": "key"})]
    )
    async with _session(kind, agent, "inspect-paused-thread") as session:
        admitted = await session.prompt(
            "pause for approval", request_id="inspect-paused"
        )
        receipt = await asyncio.wait_for(session.wait("inspect-paused"), timeout=5)
        model_calls = agent.generator.aforward.await_count
        checkpoint_before = agent.checkpoint_store.load_state(
            agent.get_module_name(), session.thread_id, admitted.run_id
        )
        inspection = await session.inspect_run(admitted.run_id)

        assert receipt.status == "paused"
        assert inspection.receipt == receipt
        assert inspection.approval_phase
        assert inspection.approval_request_count == 1
        assert inspection.local_worker is False
        assert inspection.requires_quiescence is False
        assert await session.receipt("inspect-paused") == receipt
        assert agent.generator.aforward.await_count == model_calls
        assert (
            agent.checkpoint_store.load_state(
                agent.get_module_name(), session.thread_id, admitted.run_id
            )
            == checkpoint_before
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_uncertain_command_reports_reason_without_new_admission(kind):
    async def pause_once(**_kwargs):
        raise TaskPauseRequestedError(message="seed paused admission")

    agent = _agent(answer=pause_once)
    async with _session(kind, agent, f"inspect-command-{kind}") as session:
        admitted = await session.prompt("seed run", request_id="inspect-command-seed")
        paused = await asyncio.wait_for(session.wait("inspect-command-seed"), timeout=5)
        receipt_before = await session.receipt("inspect-command-seed")
        model_calls = agent.generator.aforward.await_count
        command = new_command_receipt(
            workspace_reference=None,
            backend="local",
            run_id=admitted.run_id,
            tool_call_id="inspect-uncertain-command",
            message_offset=1,
        )
        agent.checkpoint_store.save_state(
            agent.get_module_name(),
            session.thread_id,
            admitted.run_id,
            {
                "schema_version": 1,
                "status": "interrupted",
                "scope": {
                    "namespace": agent.get_module_name(),
                    "thread_id": session.thread_id,
                    "run_id": admitted.run_id,
                },
                "messages": {
                    "items": [],
                    "metadata": {},
                    "thread_id": session.thread_id,
                },
                "runtime": {
                    "schema_version": 1,
                    "extensions": {"command_receipts": [command.to_dict()]},
                },
            },
        )

        inspection = await session.inspect_run(admitted.run_id)

        assert paused.status == "paused"
        assert inspection.receipt == receipt_before
        assert inspection.checkpoint_status == "interrupted"
        assert any("command" in reason.lower() for reason in inspection.reasons)
        assert await session.receipt("inspect-command-seed") == receipt_before
        assert agent.generator.aforward.await_count == model_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_foreign_owner_requires_quiescence_without_model_call(kind):
    agent = _agent(answer=lambda **_kwargs: _text("must not run"))
    async with _session(
        kind,
        agent,
        "inspect-foreign-thread",
        foreign_request="inspect-foreign-request",
    ) as session:
        record = await session.receipt("inspect-foreign-request")
        # The admission belongs to another namespace. A checkpoint with the
        # same identity in the current namespace must not be associated with it.
        agent.checkpoint_store.save_state(
            agent.get_module_name(),
            session.thread_id,
            record.run_id,
            {"status": "completed"},
        )
        inspection = await session.inspect_run(record.run_id)

        assert inspection.receipt == record
        assert inspection.receipt.status == "running"
        assert inspection.local_worker is False
        assert inspection.requires_quiescence is True
        assert inspection.checkpoint_status is None
        assert any("namespace" in reason for reason in inspection.reasons)
        assert agent.generator.aforward.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_checkpoint_without_admission_requires_quiescence(kind):
    agent = _agent(answer=lambda **_kwargs: _text("must not run"))
    async with _session(kind, agent, "inspect-checkpoint-only-thread") as session:
        run_id = "checkpoint-only-run"
        agent.checkpoint_store.save_state(
            agent.get_module_name(),
            session.thread_id,
            run_id,
            {"status": "interrupted", "private": "must not be projected"},
        )

        inspection = await session.inspect_run(run_id)

        assert isinstance(inspection, RunInspection)
        assert inspection.run_id == run_id
        assert inspection.receipt is None
        assert inspection.checkpoint_status == "interrupted"
        assert inspection.local_worker is False
        assert inspection.requires_quiescence is True
        assert "must not be projected" not in msgspec_dumps(inspection)
        assert agent.generator.aforward.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_retains_only_background_tasks_for_matching_root_after_reopen(
    tmp_path, kind
):
    agent_dir = tmp_path / kind / "background-agent"
    thread_id = "background-inspection-thread"
    private_arguments = ["private-child-argument-one", "private-child-argument-two"]
    private_results = ["private-child-result-one", "private-child-result-two"]
    scripted_responses = iter(
        [
            response
            for argument in private_arguments
            for response in (
                _tool(
                    "agent",
                    {
                        "name": "worker",
                        "message": argument,
                        "run_in_background": True,
                    },
                ),
                _text("root run completed"),
            )
        ]
    )

    async def root_answer(**_kwargs):
        return next(scripted_responses)

    def child_model():
        model = Mock()
        model.model_type = "chat_completion"
        return model

    worker = Agent(name="worker", model=child_model())
    child_responses = [_text(result) for result in private_results]
    worker.generator.forward = Mock(side_effect=child_responses)
    worker.generator.aforward = AsyncMock(side_effect=child_responses)
    root = _agent(answer=root_answer, agent_dir=agent_dir)
    root.tool_library.add(tool_config(allow_background=True)(AgentTool()))
    root.tool_library.add(worker)

    run_ids = []
    task_ids_by_run = {}
    async with _session(kind, root, thread_id) as session:
        for index in range(2):
            request_id = f"background-inspection-{index}"
            admitted = await session.prompt(
                "delegate background work", request_id=request_id
            )
            run_ids.append(admitted.run_id)
            settled = await asyncio.wait_for(session.wait(request_id), timeout=5)
            assert settled.status == "completed"

            resources = root._owned_threads[thread_id].resources
            task_store = resources.task_store
            deadline = asyncio.get_running_loop().time() + 3
            while True:
                tasks = task_store.list()
                associated = [
                    task
                    for task in tasks
                    if task.metadata.get("root_run_id") == admitted.run_id
                    and task.metadata.get("thread_id") == thread_id
                ]
                if len(associated) == 1 and associated[0].status == "completed":
                    break
                if asyncio.get_running_loop().time() >= deadline:
                    raise AssertionError(
                        f"Background task did not complete for run {admitted.run_id}: "
                        f"{[task.to_dict() for task in associated]}"
                    )
                await asyncio.sleep(0.01)

            (task,) = associated
            task_ids_by_run[admitted.run_id] = task.task_id
            assert task.metadata["parent_run_id"] == admitted.run_id
            assert task.metadata["checkpoint_thread_id"] == thread_id
            assert task.metadata["checkpoint_run_id"] == task.task_id
            assert private_arguments[index] in str(task.metadata["initial_call_params"])
            assert private_results[index] in str(task.result)

    # Closing the first service closes its managed stores after both children
    # have finished. A new local or HTTP service then reads their durable rows.
    reopened_root = _agent(
        answer=lambda **_kwargs: _text("inspection must not execute the model"),
        agent_dir=agent_dir,
    )
    async with _session(kind, reopened_root, thread_id) as reopened:
        for index, run_id in enumerate(run_ids):
            inspection = await reopened.inspect_run(run_id)
            summaries = inspection.background_tasks

            assert len(summaries) == 1
            (summary,) = summaries
            assert summary.task_id == task_ids_by_run[run_id]
            assert summary.status == "completed"
            assert not any(
                summary.task_id == task_ids_by_run[other_run]
                for other_run in run_ids
                if other_run != run_id
            )
            serialized = msgspec_dumps(inspection)
            assert private_arguments[index] not in serialized
            assert private_results[index] not in serialized
            assert "initial_call_params" not in serialized
            assert "task_resume_params" not in serialized
            assert "metadata" not in serialized
            assert '"result"' not in serialized
            assert reopened_root.generator.aforward.await_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["local", "http", "grpc"])
async def test_inspect_run_malformed_checkpoint_status_is_diagnostic(kind):
    agent = _agent(answer=lambda **_kwargs: _text("must not run"))
    async with _session(kind, agent, "inspect-malformed-thread") as session:
        agent.checkpoint_store.save_state(
            agent.get_module_name(),
            session.thread_id,
            "malformed-run",
            {"status": ["private-invalid-status"]},
        )
        inspection = await session.inspect_run("malformed-run")
        assert inspection.checkpoint_status is None
        assert any("status is malformed" in reason for reason in inspection.reasons)
        assert "private-invalid-status" not in msgspec_dumps(inspection)
        assert agent.generator.aforward.await_count == 0


@pytest.mark.asyncio
async def test_local_watcher_conversion_failure_closes_observer_not_producer():
    entered, release = asyncio.Event(), asyncio.Event()

    async def answer(**_kwargs):
        entered.set()
        await release.wait()
        return _text("producer survived conversion error")

    agent = _agent(answer=answer)
    async with _session("local", agent, "conversion-failure-thread") as session:
        watch_context = session.watch()
        watcher = await watch_context.__aenter__()
        try:
            admitted = await session.prompt(
                "stay alive", request_id="conversion-failure"
            )
            await asyncio.wait_for(entered.wait(), timeout=5)
            _hub_event_sink().emit(
                "test.unsupported_payload",
                {"payload": object()},
                scope=ExecutionScope(
                    thread_id=session.thread_id,
                    namespace=session.namespace,
                    run_id=admitted.run_id,
                ),
            )

            with pytest.raises(TypeError):
                while True:
                    await asyncio.wait_for(anext(watcher), timeout=5)

            # Conversion failure closes the wrapped observer, and repeated
            # closes (including the context manager exit) remain harmless.
            await watcher.aclose()
            await watcher.aclose()
            with pytest.raises(StopAsyncIteration):
                await anext(watcher)
            assert (await session.receipt("conversion-failure")).status == "running"

            release.set()
            settled = await asyncio.wait_for(
                session.wait("conversion-failure"), timeout=5
            )
            assert settled.status == "completed"
            assert settled.run_id == admitted.run_id
            assert agent.generator.aforward.await_count == 1
        finally:
            release.set()
            await watch_context.__aexit__(None, None, None)
