"""Contract and error tests for the AgentService gRPC client."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest

grpc = pytest.importorskip("grpc")
import grpc.aio
import msgspec

from msgflux.runtime.approvals import ApprovalConflictError
from msgflux.runtime.compaction import CompactionResult
from msgflux.runtime.event_hub import ThreadSnapshot
from msgflux.runtime.service import (
    AdmissionReceipt,
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
    ServiceThread,
)
from msgflux.runtime.service.grpc import (
    AgentServiceGrpcClient,
    AgentServiceGrpcError,
    AgentServiceProtocolError,
    ServiceGrpcConfig,
    ServiceGrpcInspection,
    create_service_server,
)
from msgflux.runtime.service.grpc.protocol import (
    SERVICE_NAME,
    Methods,
    deserialize_raw,
    method_path,
    serialize_raw,
)
from msgflux.runtime.service.remote import AgentServiceRemoteClient
from msgflux.runtime.service.records import (
    AccountModelCatalog,
    AgentInspection,
    ApprovalReview,
    EventRecord,
    ModelAccounts,
    RunActivity,
    RunInspection,
    RunResult,
    RunToolCalls,
    SnapshotRecord,
    ThreadReasoningEffort,
    ThreadStatus,
    ThreadSteerResult,
)
from msgflux.runtime.service.contracts import HealthRecord
from msgflux.runtime.service.serialization import encode_json
from msgflux.runtime.workspace.policy import WorkspacePolicy

TOKEN = "grpc-client-token"


@asynccontextmanager
async def _raw_server(*, unary=None, stream=None):
    server = grpc.aio.server()
    handlers = {}
    for name, handler in (unary or {}).items():
        handlers[name] = grpc.unary_unary_rpc_method_handler(
            handler,
            request_deserializer=deserialize_raw,
            response_serializer=serialize_raw,
        )
    for name, handler in (stream or {}).items():
        handlers[name] = grpc.unary_stream_rpc_method_handler(
            handler,
            request_deserializer=deserialize_raw,
            response_serializer=serialize_raw,
        )
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler(SERVICE_NAME, handlers),)
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        yield f"127.0.0.1:{port}"
    finally:
        await server.stop(0.1)


def test_grpc_client_validates_configuration():
    for token in ("", None, 1):
        with pytest.raises(ValueError, match="token must be a non-empty string"):
            AgentServiceGrpcClient("127.0.0.1:1", token=token)
    for target in ("", "  ", "grpc://", None):
        with pytest.raises(ValueError, match="target must be a non-empty string"):
            AgentServiceGrpcClient(target, token=TOKEN)
    with pytest.raises(TypeError, match="ServiceGrpcConfig"):
        AgentServiceGrpcClient("127.0.0.1:1", token=TOKEN, config=object())
    client = AgentServiceGrpcClient("grpc://127.0.0.1:1", token=TOKEN)
    assert client.target == "127.0.0.1:1"
    assert client.base_url == "grpc://127.0.0.1:1"
    assert isinstance(client, AgentServiceRemoteClient)
    for target in ("0.0.0.0:1", "192.168.1.10:443", "[::]:443", "service.example:443"):
        with pytest.raises(ValueError, match="remote gRPC targets require TLS"):
            AgentServiceGrpcClient(target, token=TOKEN)
    credentials = grpc.ssl_channel_credentials()
    remote = AgentServiceGrpcClient(
        "service.example:443", token=TOKEN, credentials=credentials
    )
    assert remote.target == "service.example:443"
    injected = AgentServiceGrpcClient(
        "service.example:443", token=TOKEN, channel=Mock()
    )
    assert injected.target == "service.example:443"


@pytest.mark.asyncio
async def test_grpc_client_injected_channel_is_borrowed():
    service = Mock()
    service.default_agent = None
    server = create_service_server(service, token=TOKEN, instance_id="one")
    await server.start()
    channel = grpc.aio.insecure_channel(server.address)
    client = AgentServiceGrpcClient(server.address, token=TOKEN, channel=channel)
    try:
        assert (await client.health()).instance_id == "one"
        await client.aclose()
        assert (await client.health()).instance_id == "one"
    finally:
        await channel.close()
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_grpc_client_unauthorized_and_domain_errors():
    service = Mock()
    service.default_agent = None
    service.agents = Mock(return_value=("main",))
    server = create_service_server(service, token=TOKEN)
    await server.start()
    client = AgentServiceGrpcClient(server.address, token="wrong")
    try:
        with pytest.raises(
            AgentServiceGrpcError, match="Bearer token required"
        ) as raised:
            await client.agents()
        assert raised.value.code == "unauthorized"
        assert raised.value.grpc_status is grpc.StatusCode.UNAUTHENTICATED
        assert raised.value.status_code is None
    finally:
        await client.aclose()
        await server.stop(0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raised", "exception", "code", "message"),
    [
        (ServiceBusyError("busy"), ServiceBusyError, "service_busy", "busy"),
        (
            ServiceConflictError("conflict"),
            ServiceConflictError,
            "service_conflict",
            "conflict",
        ),
        (
            ServiceRecoveryRequiredError("recover"),
            ServiceRecoveryRequiredError,
            "recovery_required",
            "recover",
        ),
        (
            ApprovalConflictError("approval"),
            ApprovalConflictError,
            "approval_conflict",
            "approval",
        ),
        (
            PermissionError("private-detail"),
            PermissionError,
            "forbidden",
            "The operation is not authorized",
        ),
    ],
)
async def test_grpc_client_maps_domain_exceptions_and_keeps_cause(
    raised, exception, code, message
):
    service = Mock()
    service.default_agent = None
    service.agents = Mock(side_effect=raised)
    server = create_service_server(service, token=TOKEN)
    await server.start()
    client = AgentServiceGrpcClient(server.address, token=TOKEN)
    try:
        with pytest.raises(exception, match=message) as error:
            await client.agents()
        cause = error.value.__cause__
        assert isinstance(cause, AgentServiceGrpcError)
        assert cause.code == code
        assert cause.grpc_status is not None
        assert "private-detail" not in str(cause)
    finally:
        await client.aclose()
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_grpc_client_maps_not_found_and_invalid_request_to_remote_errors():
    service = Mock()
    service.default_agent = None
    service.agents = Mock(side_effect=KeyError("private"))
    server = create_service_server(service, token=TOKEN)
    await server.start()
    client = AgentServiceGrpcClient(server.address, token=TOKEN)
    try:
        with pytest.raises(AgentServiceGrpcError) as error:
            await client.agents()
        assert error.value.code == "not_found"
        assert error.value.grpc_status is grpc.StatusCode.NOT_FOUND
    finally:
        await client.aclose()
        await server.stop(0.2)

    with pytest.raises(TypeError, match="content must be a string"):
        await client.steer_thread("t", 1)
    with pytest.raises(ValueError, match="non-empty"):
        await client.steer_thread("t", " ")
    with pytest.raises(TypeError, match="require_waitable must be a bool"):
        await client.receipt("t", "request", require_waitable=1)
    with pytest.raises(ValueError, match="tool call limit"):
        await client.run_tool_calls("t", "r", limit=0)


@pytest.mark.asyncio
async def test_grpc_client_shutdown_and_optional_method():
    service = Mock()
    service.default_agent = None
    calls = []
    server = create_service_server(
        service,
        token=TOKEN,
        instance_id="one",
        on_shutdown=lambda: calls.append(True),
    )
    await server.start()
    client = AgentServiceGrpcClient(server.address, token=TOKEN)
    disabled = create_service_server(service, token=TOKEN, instance_id="one")
    await disabled.start()
    disabled_client = AgentServiceGrpcClient(disabled.address, token=TOKEN)
    try:
        with pytest.raises(AgentServiceGrpcError) as mismatch:
            await client.shutdown(expected_instance_id="other")
        assert mismatch.value.code == "instance_mismatch"
        assert mismatch.value.grpc_status is grpc.StatusCode.FAILED_PRECONDITION
        response = await client.shutdown(expected_instance_id="one")
        assert response.instance_id == "one"
        assert response.accepted is True
        for _ in range(50):
            if calls:
                break
            await client.health()
        assert calls == [True]
        with pytest.raises(AgentServiceGrpcError) as unsupported:
            await disabled_client.shutdown(expected_instance_id="one")
        assert unsupported.value.grpc_status is grpc.StatusCode.UNIMPLEMENTED
    finally:
        await disabled_client.aclose()
        await client.aclose()
        await disabled.stop(0.2)
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_grpc_client_all_typed_operations():
    service = Mock()
    service.default_agent = "main"
    service.agents = Mock(return_value=("main",))
    service.inspect_agent = Mock(return_value=AgentInspection("main", True, "default"))
    service.active_runs = AsyncMock(
        return_value=(AdmissionReceipt("t", "request-1", "r", "running"),)
    )
    service.threads = Mock(return_value=(ServiceThread("t", "main"),))
    service.thread_status = AsyncMock(return_value=ThreadStatus("t", "default"))
    service.thread_reasoning_effort = AsyncMock(
        return_value=ThreadReasoningEffort(None, None, ("low", "high"))
    )
    service.set_thread_reasoning_effort = AsyncMock(
        return_value=ThreadReasoningEffort("high", None, ("low", "high"))
    )
    service.model_accounts = AsyncMock(
        return_value=ModelAccounts("default", ("default",))
    )
    service.account_model_catalog = AsyncMock(
        return_value=AccountModelCatalog("default", ())
    )
    service.open_thread = AsyncMock(return_value=ServiceThread("t", "main"))
    service.delete_thread = AsyncMock()
    policy = WorkspacePolicy("t", ("filesystem.read",), revision=1)
    updated_policy = WorkspacePolicy(
        "t", ("filesystem.read",), approval_policy="on-request", revision=2
    )
    service.workspace_policy = AsyncMock(return_value=policy)
    service.update_workspace_policy = AsyncMock(return_value=updated_policy)
    service.snapshot = AsyncMock(return_value=ThreadSnapshot("t"))
    service.runs = AsyncMock(return_value=())
    service.compact = AsyncMock(
        return_value=CompactionResult("t", "r", "completed", "manual")
    )
    service.thread_result = AsyncMock(
        return_value=RunResult("t", "r", "completed", "answer")
    )
    service.run_result = AsyncMock(
        return_value=RunResult("t", "r", "completed", "answer")
    )
    service.run_activity = AsyncMock(return_value=RunActivity("t", "r", "completed"))
    service.run_tool_calls = AsyncMock(return_value=RunToolCalls("t", "r", "completed"))
    service.inspect_run = AsyncMock(return_value=RunInspection("r"))
    service.prompt = AsyncMock(
        return_value=AdmissionReceipt("t", "request-1", "r", "accepted")
    )
    service._aread_receipt = AsyncMock(
        return_value=AdmissionReceipt("t", "request-1", "r", "completed")
    )
    service.interrupt = AsyncMock(return_value=True)
    service.steer_thread = AsyncMock(
        return_value=ThreadSteerResult("t", "r", "started", request_id="request-2")
    )
    service.steer = AsyncMock(return_value={"notification_id": "n"})
    service.resume_checkpoint = AsyncMock(
        return_value=AdmissionReceipt("t", "request-1", "r", "accepted")
    )
    review = ApprovalReview("request-1", "call-1", "write", "pending", 1, 100.0)
    service.approval_reviews = AsyncMock(return_value=(review,))
    decided = ApprovalReview(
        "request-1", "call-1", "write", "approved", 2, 100.0, feedback="ok"
    )
    service.decide_approval = AsyncMock(return_value=decided)
    server = create_service_server(service, token=TOKEN, instance_id="one")
    await server.start()
    client = AgentServiceGrpcClient(server.address, token=TOKEN, timeout=2)
    try:
        assert await client.health() == HealthRecord("one", default_agent="main")
        assert await client.inspect_service() == ServiceGrpcInspection(
            "one", ServiceGrpcConfig()
        )
        assert await client.agents() == ("main",)
        assert await client.inspect_agent("main") == AgentInspection(
            "main", True, "default"
        )
        assert await client.active_runs() == (
            AdmissionReceipt("t", "request-1", "r", "running"),
        )
        assert await client.threads() == (ServiceThread("t", "main"),)
        assert await client.thread_status("t") == ThreadStatus("t", "default")
        assert await client.thread_reasoning_effort("t") == ThreadReasoningEffort(
            None, None, ("low", "high")
        )
        assert await client.set_thread_reasoning_effort("t", "high") == (
            ThreadReasoningEffort("high", None, ("low", "high"))
        )
        assert await client.model_accounts() == ModelAccounts("default", ("default",))
        assert await client.account_model_catalog("default") == AccountModelCatalog(
            "default", ()
        )
        assert await client.open_thread("main", cwd="/project") == ServiceThread(
            "t", "main"
        )
        assert await client.delete_thread("t") is None
        assert await client.workspace_policy("t") == policy
        assert (
            await client.update_workspace_policy(
                "t", permissions="read-only", expected_revision=1
            )
            == updated_policy
        )
        snapshot = await client.snapshot("t", limit=2, at_item_id="item")
        assert isinstance(snapshot, SnapshotRecord)
        assert snapshot.thread_id == "t"
        assert await client.runs("t") == ()
        assert await client.compact("t", run_id="r") == CompactionResult(
            "t", "r", "completed", "manual"
        )
        assert await client.thread_result("t") == RunResult(
            "t", "r", "completed", "answer"
        )
        assert await client.run_result("t", "r") == RunResult(
            "t", "r", "completed", "answer"
        )
        assert await client.run_activity("t", "r") == RunActivity("t", "r", "completed")
        assert await client.run_tool_calls("t", "r", limit=5) == RunToolCalls(
            "t", "r", "completed"
        )
        assert await client.inspect_run("t", "r") == RunInspection("r")
        assert await client.prompt(
            "t", "hello", request_id="request-1", run_id="fixed-run"
        ) == AdmissionReceipt("t", "request-1", "r", "accepted")
        assert service.prompt.await_args.kwargs["run_id"] == "fixed-run"
        assert await client.receipt(
            "t", "request-1", require_waitable=True
        ) == AdmissionReceipt("t", "request-1", "r", "completed")
        assert await client.interrupt("t", "r") is True
        assert await client.steer_thread("t", "focus") == ThreadSteerResult(
            "t", "r", "started", request_id="request-2"
        )
        assert await client.steer("t", "r", "focus") == {"notification_id": "n"}
        assert await client.resume_checkpoint("t", "r") == AdmissionReceipt(
            "t", "request-1", "r", "accepted"
        )
        assert await client.approval_reviews("t", "r") == (review,)
        assert (
            await client.decide_approval(
                "t",
                "r",
                "request-1",
                approved=True,
                expected_revision=1,
                feedback="ok",
            )
            == decided
        )
    finally:
        await client.aclose()
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_grpc_client_protocol_errors_and_watch_validation():
    async def bad_json(_request, _context):
        return b"{broken"

    async def empty_stream(_request, _context):
        if False:
            yield b""

    async def invalid_snapshot(_request, _context):
        yield b"{broken"

    async def invalid_event(_request, _context):
        yield encode_json(SnapshotRecord(thread_id="t"))
        yield b"{broken"

    async with _raw_server(
        unary={Methods.LIST_AGENTS: bad_json},
        stream={
            Methods.WATCH: empty_stream,
        },
    ) as target:
        client = AgentServiceGrpcClient(target, token=TOKEN)
        try:
            with pytest.raises(
                AgentServiceProtocolError, match="Invalid JSON response"
            ) as raised:
                await client.agents()
            assert raised.value.code == "protocol_error"
            with pytest.raises(
                AgentServiceProtocolError, match="ended before its snapshot"
            ):
                async with client.watch("t"):
                    pass
        finally:
            await client.aclose()

    async with _raw_server(stream={Methods.WATCH: invalid_snapshot}) as target:
        client = AgentServiceGrpcClient(target, token=TOKEN)
        try:
            with pytest.raises(
                AgentServiceProtocolError, match="Invalid initial snapshot"
            ):
                async with client.watch("t"):
                    pass
        finally:
            await client.aclose()

    async with _raw_server(stream={Methods.WATCH: invalid_event}) as target:
        client = AgentServiceGrpcClient(target, token=TOKEN)
        try:
            async with client.watch("t") as watcher:
                assert watcher.snapshot == SnapshotRecord(thread_id="t")
                with pytest.raises(
                    AgentServiceProtocolError, match="Invalid event record"
                ):
                    await anext(watcher)
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_grpc_client_unavailable_is_neutral_transport_error():
    client = AgentServiceGrpcClient("127.0.0.1:1", token=TOKEN, timeout=0.2)
    try:
        with pytest.raises(AgentServiceGrpcError) as raised:
            await client.agents()
        assert raised.value.code in {"unavailable", "timeout"}
        assert str(raised.value) == "AgentService request failed"
        assert raised.value.grpc_status is not None
    finally:
        await client.aclose()


def test_grpc_client_uses_secure_channel_for_credentials(monkeypatch):
    calls = []
    channel = Mock()

    def secure_channel(target, credentials, options=None):
        calls.append((target, credentials, options))
        return channel

    monkeypatch.setattr(grpc.aio, "secure_channel", secure_channel)
    credentials = grpc.ssl_channel_credentials()
    client = AgentServiceGrpcClient(
        "service.example:443", token=TOKEN, credentials=credentials
    )
    assert client._get_channel() is channel
    assert calls[0][0] == "service.example:443"
    assert calls[0][1] is credentials
    assert calls[0][2] is not None


@pytest.mark.asyncio
async def test_watch_initial_snapshot_uses_timeout_but_observation_stays_open():
    async def slow_snapshot(_request, _context):
        await asyncio.Event().wait()
        if False:
            yield b""

    async def delayed_event(_request, _context):
        yield encode_json(SnapshotRecord(thread_id="t"))
        await asyncio.sleep(0.2)
        yield encode_json(
            EventRecord(
                type="message.delta",
                timestamp="2026-01-01T00:00:00Z",
                data={"delta": "ok"},
            )
        )

    async with _raw_server(stream={Methods.WATCH: slow_snapshot}) as target:
        client = AgentServiceGrpcClient(target, token=TOKEN, timeout=0.05)
        try:
            with pytest.raises(AgentServiceGrpcError) as raised:
                async with client.watch("t"):
                    pass
            assert raised.value.code == "timeout"
            assert raised.value.grpc_status is grpc.StatusCode.DEADLINE_EXCEEDED
        finally:
            await client.aclose()

    async with _raw_server(stream={Methods.WATCH: delayed_event}) as target:
        client = AgentServiceGrpcClient(target, token=TOKEN, timeout=0.05)
        try:
            async with client.watch("t") as watcher:
                event = await asyncio.wait_for(anext(watcher), timeout=2)
                assert event.data == {"delta": "ok"}
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_oversized_message_uses_generic_resource_exhausted_code():
    service = Mock()
    service.default_agent = "main"
    server = create_service_server(service, token=TOKEN, instance_id="one")
    await server.start()
    client = AgentServiceGrpcClient(
        server.address,
        token=TOKEN,
        config=ServiceGrpcConfig(max_message_bytes=32),
    )
    try:
        with pytest.raises(AgentServiceGrpcError) as raised:
            await client.health()
        assert raised.value.code == "resource_exhausted"
        assert raised.value.code != "observer_overflow"
        assert raised.value.grpc_status is grpc.StatusCode.RESOURCE_EXHAUSTED
    finally:
        await client.aclose()
        await server.stop(0.2)


@pytest.mark.asyncio
async def test_watch_observer_overflow_trailer_maps_to_public_code():
    async def overflow(_request, context):
        yield encode_json(SnapshotRecord(thread_id="t"))
        await context.abort(
            grpc.StatusCode.RESOURCE_EXHAUSTED,
            "Observation buffer overflowed; reconnect for a fresh snapshot",
            trailing_metadata=(("msgflux-error-code", "observer_overflow"),),
        )

    async with _raw_server(stream={Methods.WATCH: overflow}) as target:
        client = AgentServiceGrpcClient(target, token=TOKEN)
        try:
            async with client.watch("t") as watcher:
                with pytest.raises(AgentServiceGrpcError) as raised:
                    await anext(watcher)
                assert raised.value.code == "observer_overflow"
                assert raised.value.grpc_status is grpc.StatusCode.RESOURCE_EXHAUSTED
        finally:
            await client.aclose()
