"""AgentService gRPC server authentication, errors, streaming and lifecycle."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest

grpc = pytest.importorskip("grpc")
import grpc.aio
import msgspec

from msgflux.exceptions import EventBufferOverflowError
from msgflux.runtime.approvals import ApprovalConflictError
from msgflux.runtime.event_hub import ThreadSnapshot, get_event_hub
from msgflux.runtime.events import ExecutionEvent
from msgflux.runtime.service import (
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
    ServiceThread,
)
from msgflux.runtime.service.grpc import ServiceGrpcConfig, create_service_server
from msgflux.runtime.service.grpc.protocol import (
    Methods,
    deserialize_raw,
    method_path,
    serialize_raw,
)
from msgflux.runtime.service.grpc.records import (
    AccountModelCatalogCall,
    ApprovalDecisionCall,
    CompactCall,
    EmptyRequest,
    InspectAgentCall,
    PromptCall,
    ReceiptCall,
    RunCall,
    RunToolCallsCall,
    ServiceGrpcInspection,
    SnapshotCall,
    SteerCall,
    SteerThreadCall,
    ThreadCall,
    ThreadReasoningEffortCall,
    WatchCall,
    WorkspacePolicyCall,
)
from msgflux.runtime.service.contracts import (
    ApprovalDecisionRequest,
    HealthRecord,
    CompactRequest,
    OpenThreadRequest,
    PromptRequest,
    ShutdownRequest,
    ShutdownResponse,
    SteerRequest,
    ThreadReasoningEffortRequest,
    WorkspacePolicyRequest,
)
from msgflux.runtime.service.records import EventRecord, SnapshotRecord
from msgflux.runtime.service.serialization import encode_json
from msgflux.runtime.workspace.errors import WorkspaceIdentityError

TOKEN = "grpc-test-token"
AUTH = (("authorization", f"Bearer {TOKEN}"),)


async def _unary(channel, method, payload=b"{}", *, metadata=AUTH, timeout=3):
    call = channel.unary_unary(
        method_path(method),
        request_serializer=serialize_raw,
        response_deserializer=deserialize_raw,
    )
    return await call(payload, metadata=metadata, timeout=timeout)


async def _rpc_error(coro):
    with pytest.raises(grpc.aio.AioRpcError) as raised:
        await coro
    error = raised.value
    metadata = dict(error.trailing_metadata() or ())
    return error, metadata


def _encoded(value):
    return encode_json(value)


@pytest.mark.asyncio
async def test_health_inspect_and_validation_boundaries():
    service = Mock()
    service.default_agent = "main"
    config = ServiceGrpcConfig(max_message_bytes=1024 * 1024)
    server = create_service_server(
        service, token=TOKEN, config=config, instance_id="instance-1"
    )
    await server.start()
    try:
        async with grpc.aio.insecure_channel(server.address) as channel:
            health = await _unary(channel, Methods.HEALTH)
            assert msgspec.json.decode(health, type=HealthRecord) == HealthRecord(
                "instance-1", default_agent="main"
            )
            inspection = await _unary(channel, Methods.INSPECT_SERVICE)
            assert msgspec.json.decode(
                inspection, type=ServiceGrpcInspection
            ) == ServiceGrpcInspection("instance-1", config)

            for metadata in ((), (("authorization", "Bearer wrong"),)):
                error, trailers = await _rpc_error(
                    _unary(channel, Methods.HEALTH, metadata=metadata)
                )
                assert error.code() is grpc.StatusCode.UNAUTHENTICATED
                assert trailers["msgflux-error-code"] == "unauthorized"
            error, trailers = await _rpc_error(
                _unary(
                    channel,
                    Methods.HEALTH,
                    b"{broken",
                    metadata=(),
                )
            )
            assert error.code() is grpc.StatusCode.UNAUTHENTICATED
            error, trailers = await _rpc_error(
                _unary(channel, Methods.OPEN_THREAD, b'{"unexpected":true}')
            )
            assert error.code() is grpc.StatusCode.INVALID_ARGUMENT
            assert trailers["msgflux-error-code"] == "invalid_request"
    finally:
        await server.stop(0.2)


def test_server_factory_validates_configuration():
    service = Mock()
    with pytest.raises(ValueError, match="token"):
        create_service_server(service, token="")
    with pytest.raises(ValueError, match="address"):
        create_service_server(service, token=TOKEN, address=" ")
    with pytest.raises(TypeError, match="ServiceGrpcConfig"):
        create_service_server(service, token=TOKEN, config=object())
    with pytest.raises(ValueError, match="instance_id"):
        create_service_server(service, token=TOKEN, instance_id=" ")
    for address in (
        "0.0.0.0:0",
        "[::]:0",
        "192.168.1.10:0",
        "example.com:0",
        "grpc://127.0.0.1:0",
    ):
        with pytest.raises(ValueError, match="loopback"):
            create_service_server(service, token=TOKEN, address=address)
    with pytest.raises(ValueError, match="max_message_bytes"):
        ServiceGrpcConfig(max_message_bytes=0)
    with pytest.raises(ValueError, match="max_message_bytes"):
        ServiceGrpcConfig(max_message_bytes=True)


@pytest.mark.asyncio
async def test_grpc_close_service_stops_owned_service():
    service = Mock()
    service.default_agent = None
    service.aclose = AsyncMock()
    server = create_service_server(service, token=TOKEN, close_service=True)
    await server.start()
    await server.stop(0.2)
    service.aclose.assert_awaited_once()
    await server.stop(0.2)
    service.aclose.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raised", "status", "code", "message"),
    [
        (
            ApprovalConflictError("approval stale"),
            grpc.StatusCode.ABORTED,
            "approval_conflict",
            "approval stale",
        ),
        (
            WorkspaceIdentityError("directory_replaced"),
            grpc.StatusCode.FAILED_PRECONDITION,
            "recovery_required",
            "Workspace directory was replaced",
        ),
        (
            PermissionError("private-detail"),
            grpc.StatusCode.PERMISSION_DENIED,
            "forbidden",
            "The operation is not authorized",
        ),
        (
            ServiceBusyError("busy"),
            grpc.StatusCode.FAILED_PRECONDITION,
            "service_busy",
            "busy",
        ),
        (
            ServiceConflictError("conflict"),
            grpc.StatusCode.ABORTED,
            "service_conflict",
            "conflict",
        ),
        (
            ServiceRecoveryRequiredError("recover"),
            grpc.StatusCode.FAILED_PRECONDITION,
            "recovery_required",
            "recover",
        ),
        (
            KeyError("private"),
            grpc.StatusCode.NOT_FOUND,
            "not_found",
            "The requested resource was not found",
        ),
        (
            ValueError("invalid input"),
            grpc.StatusCode.INVALID_ARGUMENT,
            "invalid_request",
            "invalid input",
        ),
    ],
)
async def test_grpc_errors_map_to_status_and_public_code(raised, status, code, message):
    service = Mock()
    service.default_agent = None
    service.agents = Mock(side_effect=raised)
    server = create_service_server(service, token=TOKEN)
    await server.start()
    try:
        async with grpc.aio.insecure_channel(server.address) as channel:
            error, trailers = await _rpc_error(_unary(channel, Methods.LIST_AGENTS))
            assert error.code() is status
            assert error.details() == message
            assert trailers["msgflux-error-code"] == code
    finally:
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_grpc_internal_error_is_redacted_and_logged(caplog):
    service = Mock()
    service.default_agent = None
    service.agents = Mock(side_effect=RuntimeError("private-token"))
    server = create_service_server(service, token=TOKEN)
    await server.start()
    try:
        async with grpc.aio.insecure_channel(server.address) as channel:
            with caplog.at_level("ERROR"):
                error, trailers = await _rpc_error(_unary(channel, Methods.LIST_AGENTS))
            assert error.code() is grpc.StatusCode.INTERNAL
            assert error.details() == "The service could not complete the request"
            assert "private-token" not in error.details()
            assert trailers["msgflux-error-code"] == "internal_error"
            assert "AgentService gRPC request failed" in caplog.text
    finally:
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_grpc_unary_routes_forward_requests():
    service = Mock()
    service.default_agent = "main"
    service.agents = Mock(return_value=("main",))
    service.inspect_agent = Mock(return_value={"agent_id": "main"})
    service.threads = Mock(return_value=(ServiceThread("t", "main"),))
    service.active_runs = AsyncMock(return_value=())
    service.model_accounts = AsyncMock(
        return_value={"default": "default", "accounts": ()}
    )
    service.account_model_catalog = AsyncMock(return_value={"account_name": "work"})
    service.open_thread = AsyncMock(return_value=ServiceThread("t", "main"))
    service.delete_thread = AsyncMock()
    service.compact = AsyncMock(return_value={"thread_id": "t"})
    service.thread_status = AsyncMock(return_value={"thread_id": "t"})
    service.thread_reasoning_effort = AsyncMock(return_value={"current": None})
    service.set_thread_reasoning_effort = AsyncMock(return_value={"current": "high"})
    service.workspace_policy = AsyncMock(return_value={"revision": 1})
    service.update_workspace_policy = AsyncMock(return_value={"revision": 2})
    service.snapshot = AsyncMock(return_value=ThreadSnapshot("t"))
    service.runs = AsyncMock(return_value=())
    service.thread_result = AsyncMock(return_value={"thread_id": "t"})
    service.run_result = AsyncMock(return_value={"thread_id": "t"})
    service.run_activity = AsyncMock(return_value={"thread_id": "t"})
    service.run_tool_calls = AsyncMock(return_value={"thread_id": "t"})
    service.inspect_run = AsyncMock(return_value={"run_id": "r"})
    service.prompt = AsyncMock(return_value={"request_id": "request-1"})
    service._aread_receipt = AsyncMock(return_value={"request_id": "request-1"})
    service.interrupt = AsyncMock(return_value=True)
    service.steer_thread = AsyncMock(return_value={"status": "started"})
    service.steer = AsyncMock(return_value={"notification_id": "n"})
    service.resume_checkpoint = AsyncMock(return_value={"request_id": "request-1"})
    service.approval_reviews = AsyncMock(return_value=())
    service.decide_approval = AsyncMock(return_value={"request_id": "request-1"})
    service.watch = Mock()
    server = create_service_server(service, token=TOKEN)
    await server.start()
    try:
        async with grpc.aio.insecure_channel(server.address) as channel:
            assert await _unary(channel, Methods.LIST_AGENTS) == b'{"agents":["main"]}'
            await _unary(channel, Methods.LIST_THREADS)
            await _unary(channel, Methods.ACTIVE_RUNS)
            await _unary(channel, Methods.LIST_MODEL_ACCOUNTS)
            await _unary(
                channel,
                Methods.ACCOUNT_MODEL_CATALOG,
                _encoded(AccountModelCatalogCall("work")),
            )
            service.account_model_catalog.assert_awaited_once_with("work")
            await _unary(
                channel,
                Methods.INSPECT_AGENT,
                _encoded(InspectAgentCall("main")),
            )
            await _unary(
                channel,
                Methods.OPEN_THREAD,
                _encoded(OpenThreadRequest(agent_id="main", cwd="/project")),
            )
            service.open_thread.assert_awaited_once_with(
                "main",
                thread_id=None,
                cwd="/project",
                interactive=None,
                model=None,
                account_name=None,
                require_configured_model=False,
            )
            await _unary(channel, Methods.DELETE_THREAD, _encoded(ThreadCall("t")))
            service.delete_thread.assert_awaited_once_with("t")
            await _unary(
                channel,
                Methods.COMPACT,
                _encoded(CompactCall("t", CompactRequest(run_id="r"))),
            )
            service.compact.assert_awaited_once_with("t", run_id="r")
            await _unary(channel, Methods.THREAD_STATUS, _encoded(ThreadCall("t")))
            await _unary(
                channel, Methods.GET_THREAD_REASONING_EFFORT, _encoded(ThreadCall("t"))
            )
            await _unary(
                channel,
                Methods.SET_THREAD_REASONING_EFFORT,
                _encoded(
                    ThreadReasoningEffortCall("t", ThreadReasoningEffortRequest("high"))
                ),
            )
            service.set_thread_reasoning_effort.assert_awaited_once_with("t", "high")
            await _unary(
                channel, Methods.GET_WORKSPACE_POLICY, _encoded(ThreadCall("t"))
            )
            await _unary(
                channel,
                Methods.UPDATE_WORKSPACE_POLICY,
                _encoded(
                    WorkspacePolicyCall(
                        "t", WorkspacePolicyRequest(approval_policy="never")
                    )
                ),
            )
            service.update_workspace_policy.assert_awaited_once()
            snapshot = await _unary(
                channel, Methods.SNAPSHOT, _encoded(SnapshotCall("t", limit=2))
            )
            assert msgspec.json.decode(snapshot, type=SnapshotRecord).thread_id == "t"
            service.snapshot.assert_awaited_once_with("t", limit=2, at_item_id=None)
            await _unary(channel, Methods.LIST_RUNS, _encoded(ThreadCall("t")))
            await _unary(channel, Methods.THREAD_RESULT, _encoded(ThreadCall("t")))
            await _unary(channel, Methods.RUN_RESULT, _encoded(RunCall("t", "r")))
            await _unary(channel, Methods.RUN_ACTIVITY, _encoded(RunCall("t", "r")))
            await _unary(
                channel,
                Methods.RUN_TOOL_CALLS,
                _encoded(RunToolCallsCall("t", "r", limit=5)),
            )
            assert service.run_tool_calls.await_args.kwargs == {"limit": 5}
            await _unary(channel, Methods.INSPECT_RUN, _encoded(RunCall("t", "r")))
            await _unary(
                channel,
                Methods.PROMPT,
                _encoded(
                    PromptCall(
                        "t",
                        PromptRequest("hello", "request-1", run_id="run-1"),
                    )
                ),
            )
            service.prompt.assert_awaited_once_with(
                "t",
                "hello",
                request_id="request-1",
                run_id="run-1",
                account_name=None,
            )
            await _unary(
                channel,
                Methods.GET_RECEIPT,
                _encoded(ReceiptCall("t", "request-1", require_waitable=True)),
            )
            service._aread_receipt.assert_awaited_once_with(
                "t", "request-1", require_waitable=True
            )
            await _unary(channel, Methods.INTERRUPT, _encoded(RunCall("t", "r")))
            service.interrupt.assert_awaited_once_with("t", "r")
            await _unary(
                channel,
                Methods.STEER_THREAD,
                _encoded(SteerThreadCall("t", SteerRequest("focus"))),
            )
            service.steer_thread.assert_awaited_once_with("t", "focus")
            await _unary(
                channel,
                Methods.STEER,
                _encoded(SteerCall("t", "r", SteerRequest("focus"))),
            )
            service.steer.assert_awaited_once_with("t", "r", "focus")
            await _unary(channel, Methods.RESUME, _encoded(RunCall("t", "r")))
            service.resume_checkpoint.assert_awaited_once_with(
                "t", "r", worker_stopped=False
            )
            await _unary(channel, Methods.APPROVAL_REVIEWS, _encoded(RunCall("t", "r")))
            await _unary(
                channel,
                Methods.DECIDE_APPROVAL,
                _encoded(
                    ApprovalDecisionCall(
                        "t",
                        "r",
                        "request-1",
                        ApprovalDecisionRequest(approved=True, expected_revision=1),
                    )
                ),
            )
            service.decide_approval.assert_awaited_once_with(
                "t",
                "r",
                "request-1",
                approved=True,
                expected_revision=1,
                feedback=None,
            )
    finally:
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_unknown_agent_uses_agent_not_found_code():
    service = Mock()
    service.default_agent = None
    service.inspect_agent = Mock(side_effect=KeyError("missing"))
    server = create_service_server(service, token=TOKEN)
    await server.start()
    try:
        async with grpc.aio.insecure_channel(server.address) as channel:
            error, trailers = await _rpc_error(
                _unary(
                    channel,
                    Methods.INSPECT_AGENT,
                    _encoded(InspectAgentCall("missing")),
                )
            )
            assert error.code() is grpc.StatusCode.NOT_FOUND
            assert "missing" in error.details()
            assert trailers["msgflux-error-code"] == "agent_not_found"
    finally:
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_watch_streams_snapshot_then_events_and_detaches():
    from msgflux.data.stores import InMemoryCheckpointStore
    from msgflux.nn import Agent
    from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
    from msgflux.models.response import ModelResponse

    model = Mock()
    model.model_type = "chat_completion"
    agent = Agent(
        name="main",
        model=model,
        checkpoint_store=InMemoryCheckpointStore(),
    )

    async def answer(*_args, **_kwargs):
        response = ModelResponse()
        response.set_response_type("text_generation")
        response.add("unused")
        return response

    agent.generator.aforward = AsyncMock(side_effect=answer)
    store = SQLiteServiceStore()
    service = AgentService(store=store)
    service.register("main", lambda _thread: AgentSession(agent))
    thread = await service.open_thread("main")
    server = create_service_server(service, token=TOKEN, instance_id="one")
    await server.start()
    try:
        async with grpc.aio.insecure_channel(server.address) as channel:
            watch = channel.unary_stream(
                method_path(Methods.WATCH),
                request_serializer=serialize_raw,
                response_deserializer=deserialize_raw,
            )
            call = watch(
                _encoded(WatchCall(thread.thread_id, limit=1)),
                metadata=AUTH,
                timeout=None,
            )
            first = await call.read()
            snapshot = msgspec.json.decode(first, type=SnapshotRecord)
            assert snapshot.thread_id == thread.thread_id
            while not get_event_hub()._watchers.get(thread.thread_id):
                await asyncio.sleep(0.01)
            get_event_hub().publish(
                thread.thread_id,
                ExecutionEvent(
                    "message.delta", "2026-01-01T00:00:00Z", {"delta": "hi"}
                ),
            )
            raw_event = await asyncio.wait_for(call.read(), timeout=2)
            event = msgspec.json.decode(raw_event, type=EventRecord)
            assert event.type == "message.delta"
            assert event.data == {"delta": "hi"}

            call.cancel()
            deadline = asyncio.get_running_loop().time() + 2
            while get_event_hub()._watchers.get(thread.thread_id):
                if asyncio.get_running_loop().time() >= deadline:
                    raise AssertionError("watcher was not detached after cancel")
                await asyncio.sleep(0.01)
    finally:
        await server.stop(0.2)
        await service.aclose()
        store.close()


@pytest.mark.asyncio
async def test_watch_overflow_ends_stream_with_public_code():
    class _Lease:
        async def aclose(self):
            pass

    class _OverflowWatcher:
        snapshot = ThreadSnapshot("thread")

        def release_snapshot(self):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise EventBufferOverflowError("full")

        async def aclose(self):
            pass

    class _Service:
        async def acquire_session(self, thread_id):
            return _Lease()

        @asynccontextmanager
        async def watch(self, *_args, **_kwargs):
            yield _OverflowWatcher()

    server = create_service_server(_Service(), token=TOKEN)
    await server.start()
    try:
        async with grpc.aio.insecure_channel(server.address) as channel:
            watch = channel.unary_stream(
                method_path(Methods.WATCH),
                request_serializer=serialize_raw,
                response_deserializer=deserialize_raw,
            )
            call = watch(_encoded(WatchCall("thread")), metadata=AUTH, timeout=None)
            assert msgspec.json.decode(
                await call.read(), type=SnapshotRecord
            ) == SnapshotRecord(thread_id="thread")
            with pytest.raises(grpc.aio.AioRpcError) as raised:
                await call.read()
            error = raised.value
            assert error.code() is grpc.StatusCode.RESOURCE_EXHAUSTED
            assert (
                dict(error.trailing_metadata() or ())["msgflux-error-code"]
                == "observer_overflow"
            )
            assert "reconnect" in error.details()
    finally:
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_shutdown_is_optional_instance_bound_and_runs_callback():
    service = Mock()
    service.default_agent = None
    disabled = create_service_server(service, token=TOKEN, instance_id="one")
    await disabled.start()
    try:
        async with grpc.aio.insecure_channel(disabled.address) as channel:
            error, _ = await _rpc_error(
                _unary(
                    channel,
                    Methods.SHUTDOWN,
                    _encoded(ShutdownRequest(expected_instance_id="one")),
                )
            )
            assert error.code() is grpc.StatusCode.UNIMPLEMENTED
    finally:
        await disabled.stop(0.2)

    shutdown_events = []

    def on_shutdown():
        shutdown_events.append(True)

    enabled = create_service_server(
        service,
        token=TOKEN,
        instance_id="one",
        on_shutdown=on_shutdown,
    )
    await enabled.start()
    try:
        async with grpc.aio.insecure_channel(enabled.address) as channel:
            error, trailers = await _rpc_error(
                _unary(
                    channel,
                    Methods.SHUTDOWN,
                    _encoded(ShutdownRequest(expected_instance_id="stale")),
                )
            )
            assert error.code() is grpc.StatusCode.FAILED_PRECONDITION
            assert trailers["msgflux-error-code"] == "instance_mismatch"
            assert shutdown_events == []
            raw = await _unary(
                channel,
                Methods.SHUTDOWN,
                _encoded(ShutdownRequest(expected_instance_id="one")),
            )
            assert msgspec.json.decode(raw, type=ShutdownResponse) == ShutdownResponse(
                "one"
            )
            for _ in range(50):
                if shutdown_events:
                    break
                await asyncio.sleep(0.01)
            assert shutdown_events == [True]
    finally:
        await enabled.stop(0.2)
