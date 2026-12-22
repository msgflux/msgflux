"""Authenticated gRPC adapter for :class:`AgentService`."""

from __future__ import annotations

import asyncio
import hmac
from collections.abc import AsyncIterator, Callable
from typing import Any, NoReturn
from uuid import uuid4

import grpc
import grpc.aio
import msgspec

from msgflux.data.stores.history import validate_history_window
from msgflux.exceptions import EventBufferOverflowError
from msgflux.logger import logger
from msgflux.runtime.approvals import ApprovalConflictError
from msgflux.runtime.event_buffer import validate_event_buffer_limit
from msgflux.runtime.permissions import PermissionSet
from msgflux.runtime.service.api import AgentService
from msgflux.runtime.service.contracts import (
    ActiveRunsResponse,
    AgentsResponse,
    ApprovalReviewsResponse,
    HealthRecord,
    InterruptResponse,
    OpenThreadRequest,
    RunsResponse,
    ShutdownRequest,
    ShutdownResponse,
    ThreadsResponse,
)
from msgflux.runtime.service.grpc.config import ServiceGrpcConfig
from msgflux.runtime.service.grpc.protocol import (
    ERROR_CODE_METADATA_KEY,
    SERVICE_NAME,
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
from msgflux.runtime.service.grpc.target import is_loopback_target
from msgflux.runtime.service.records import (
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
)
from msgflux.runtime.service.serialization import (
    encode_json,
    encode_snapshot,
    event_record,
)
from msgflux.runtime.workspace.errors import WorkspaceIdentityError


class _AbortDetailError(Exception):
    def __init__(self, status: grpc.StatusCode, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _status_code(exc: Exception) -> tuple[grpc.StatusCode, str, str] | None:
    if isinstance(exc, _AbortDetailError):
        return exc.status, exc.code, exc.message
    if isinstance(exc, ApprovalConflictError):
        return grpc.StatusCode.ABORTED, "approval_conflict", str(exc)
    if isinstance(exc, WorkspaceIdentityError):
        return grpc.StatusCode.FAILED_PRECONDITION, "recovery_required", str(exc)
    if isinstance(exc, PermissionError):
        return (
            grpc.StatusCode.PERMISSION_DENIED,
            "forbidden",
            "The operation is not authorized",
        )
    if isinstance(exc, ServiceBusyError):
        return grpc.StatusCode.FAILED_PRECONDITION, "service_busy", str(exc)
    if isinstance(exc, ServiceConflictError):
        return grpc.StatusCode.ABORTED, "service_conflict", str(exc)
    if isinstance(exc, ServiceRecoveryRequiredError):
        return grpc.StatusCode.FAILED_PRECONDITION, "recovery_required", str(exc)
    if isinstance(exc, KeyError):
        return (
            grpc.StatusCode.NOT_FOUND,
            "not_found",
            "The requested resource was not found",
        )
    if isinstance(exc, ValueError):
        return grpc.StatusCode.INVALID_ARGUMENT, "invalid_request", str(exc)
    return None


async def _abort_with_error(
    context: grpc.aio.ServicerContext, exc: Exception
) -> NoReturn:
    mapped = _status_code(exc)
    if mapped is None:
        logger.error("AgentService gRPC request failed", exc_info=exc)
        status, code, message = (
            grpc.StatusCode.INTERNAL,
            "internal_error",
            "The service could not complete the request",
        )
    else:
        status, code, message = mapped
    await context.abort(
        status,
        message,
        trailing_metadata=((ERROR_CODE_METADATA_KEY, code),),
    )


class AgentServiceGrpcServer:
    """A configured gRPC server around one AgentService instance."""

    def __init__(
        self,
        server: grpc.aio.Server,
        *,
        service: AgentService,
        port: int,
        address: str,
        close_service: bool,
    ) -> None:
        self._server = server
        self._service = service
        self._close_service = close_service
        self._stopped = False
        self.port = port
        self.address = address

    @property
    def server(self) -> grpc.aio.Server:
        return self._server

    async def start(self) -> None:
        await self._server.start()

    async def stop(self, grace: float | None = 1.0) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            await self._server.stop(grace)
        finally:
            if self._close_service:
                await self._service.aclose()

    async def wait_for_termination(self) -> None:
        await self._server.wait_for_termination()

    async def __aenter__(self) -> AgentServiceGrpcServer:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()


def _parse_target(address: str, port: int) -> str:
    if address.startswith("["):
        host, _, _ = address.rpartition(":")
        return f"{host}:{port}"
    host, separator, _ = address.rpartition(":")
    if not separator:
        return f"{address}:{port}"
    return f"{host}:{port}"


def create_service_server(  # noqa: C901
    service: AgentService,
    *,
    token: str,
    config: ServiceGrpcConfig | None = None,
    address: str = "127.0.0.1:0",
    close_service: bool = False,
    event_buffer_limit: int | None = 1024,
    instance_id: str | None = None,
    on_shutdown: Callable[[], None] | None = None,
) -> AgentServiceGrpcServer:
    """Create an authenticated loopback-only gRPC server around a service.

    The service is borrowed by default. Set ``close_service`` only when this
    server owns its lifecycle. The plaintext listener accepts only loopback bind
    addresses; remote deployments must terminate TLS in front of it.
    """
    validate_event_buffer_limit(event_buffer_limit)
    config = config if config is not None else ServiceGrpcConfig()
    if not isinstance(config, ServiceGrpcConfig):
        raise TypeError("config must be a ServiceGrpcConfig")
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")
    if not isinstance(address, str) or not address.strip():
        raise ValueError("address must be a non-empty string")
    if "://" in address or not is_loopback_target(address):
        raise ValueError(
            "address must bind to a loopback host (127.0.0.1, ::1 or localhost)"
        )
    if instance_id is None:
        instance_id = uuid4().hex
    elif not isinstance(instance_id, str) or not instance_id.strip():
        raise ValueError("instance_id must be a non-empty string")

    expected = f"Bearer {token}".encode()
    handlers: dict[str, Any] = {}

    async def authorize(context: grpc.aio.ServicerContext) -> None:
        credentials = [
            value.encode() if isinstance(value, str) else value
            for key, value in context.invocation_metadata()
            if key == "authorization"
        ]
        if len(credentials) != 1 or not hmac.compare_digest(credentials[0], expected):
            await context.abort(
                grpc.StatusCode.UNAUTHENTICATED,
                "Bearer token required",
                trailing_metadata=((ERROR_CODE_METADATA_KEY, "unauthorized"),),
            )

    async def decode(
        context: grpc.aio.ServicerContext, payload: bytes, request_type: Any
    ) -> Any:
        try:
            return msgspec.json.decode(payload, type=request_type)
        except (msgspec.DecodeError, msgspec.ValidationError, TypeError, ValueError):
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT,
                "Invalid request payload",
                trailing_metadata=((ERROR_CODE_METADATA_KEY, "invalid_request"),),
            )

    def unary(
        method: str,
        request_type: Any,
        operation: Callable[[Any], Any],
        *,
        encoder: Callable[[Any], bytes] = encode_json,
    ) -> None:
        async def invoke(payload: bytes, context: grpc.aio.ServicerContext) -> bytes:
            await authorize(context)
            request = await decode(context, payload, request_type)
            try:
                result = operation(request)
                if asyncio.iscoroutine(result):
                    result = await result
                encoded = encoder(result)
            except Exception as exc:
                await _abort_with_error(context, exc)
            return encoded

        handlers[method] = grpc.unary_unary_rpc_method_handler(
            invoke,
            request_deserializer=deserialize_raw,
            response_serializer=serialize_raw,
        )

    async def watch(
        payload: bytes, context: grpc.aio.ServicerContext
    ) -> AsyncIterator[bytes]:
        await authorize(context)
        request = await decode(context, payload, WatchCall)
        try:
            validate_history_window(request.limit)
            # Resolve the thread and trusted session before sending the snapshot.
            lease = await service.acquire_session(request.thread_id)
            await lease.aclose()
            async with service.watch(
                request.thread_id,
                event_buffer_limit=event_buffer_limit,
                limit=request.limit,
            ) as watcher:
                initial = encode_snapshot(watcher.snapshot)
                watcher.release_snapshot()
                yield initial
                del initial
                async for event in watcher:
                    yield encode_json(event_record(event))
        except EventBufferOverflowError:
            await _abort_with_error(
                context,
                _AbortDetailError(
                    grpc.StatusCode.RESOURCE_EXHAUSTED,
                    "observer_overflow",
                    "Observation buffer overflowed; reconnect for a fresh snapshot",
                ),
            )
        except Exception as exc:
            await _abort_with_error(context, exc)

    handlers[Methods.WATCH] = grpc.unary_stream_rpc_method_handler(
        watch,
        request_deserializer=deserialize_raw,
        response_serializer=serialize_raw,
    )

    unary(
        Methods.HEALTH,
        EmptyRequest,
        lambda _request: HealthRecord(instance_id, default_agent=service.default_agent),
    )
    unary(
        Methods.INSPECT_SERVICE,
        EmptyRequest,
        lambda _request: ServiceGrpcInspection(instance_id=instance_id, grpc=config),
    )
    unary(
        Methods.LIST_AGENTS,
        EmptyRequest,
        lambda _request: AgentsResponse(service.agents()),
    )
    unary(
        Methods.INSPECT_AGENT,
        InspectAgentCall,
        lambda request: _inspect_agent(service, request.agent_id),
    )
    unary(
        Methods.ACTIVE_RUNS,
        EmptyRequest,
        lambda _request: _active_runs(service),
    )
    unary(
        Methods.LIST_THREADS,
        EmptyRequest,
        lambda _request: ThreadsResponse(service.threads()),
    )
    unary(
        Methods.LIST_MODEL_ACCOUNTS,
        EmptyRequest,
        lambda _request: service.model_accounts(),
    )
    unary(
        Methods.ACCOUNT_MODEL_CATALOG,
        AccountModelCatalogCall,
        lambda request: service.account_model_catalog(request.account_name),
    )
    unary(
        Methods.OPEN_THREAD,
        OpenThreadRequest,
        lambda request: service.open_thread(
            request.agent_id,
            thread_id=request.thread_id,
            cwd=request.cwd,
            interactive=request.interactive,
            model=request.model,
            account_name=request.account_name,
            require_configured_model=request.require_configured_model,
        ),
    )
    unary(
        Methods.DELETE_THREAD,
        ThreadCall,
        lambda request: _delete_thread(service, request.thread_id),
    )
    unary(
        Methods.COMPACT,
        CompactCall,
        lambda request: service.compact(
            request.thread_id, run_id=request.request.run_id
        ),
    )
    unary(
        Methods.THREAD_STATUS,
        ThreadCall,
        lambda request: service.thread_status(request.thread_id),
    )
    unary(
        Methods.GET_THREAD_REASONING_EFFORT,
        ThreadCall,
        lambda request: service.thread_reasoning_effort(request.thread_id),
    )
    unary(
        Methods.SET_THREAD_REASONING_EFFORT,
        ThreadReasoningEffortCall,
        lambda request: service.set_thread_reasoning_effort(
            request.thread_id, request.request.effort
        ),
    )
    unary(
        Methods.GET_WORKSPACE_POLICY,
        ThreadCall,
        lambda request: service.workspace_policy(request.thread_id),
    )
    unary(
        Methods.UPDATE_WORKSPACE_POLICY,
        WorkspacePolicyCall,
        lambda request: _update_workspace_policy(service, request),
    )
    unary(
        Methods.SNAPSHOT,
        SnapshotCall,
        lambda request: service.snapshot(
            request.thread_id, limit=request.limit, at_item_id=request.at_item_id
        ),
        encoder=encode_snapshot,
    )
    unary(
        Methods.LIST_RUNS,
        ThreadCall,
        lambda request: _runs(service, request.thread_id),
    )
    unary(
        Methods.THREAD_RESULT,
        ThreadCall,
        lambda request: service.thread_result(request.thread_id),
    )
    unary(
        Methods.RUN_RESULT,
        RunCall,
        lambda request: service.run_result(request.thread_id, request.run_id),
    )
    unary(
        Methods.RUN_ACTIVITY,
        RunCall,
        lambda request: service.run_activity(request.thread_id, request.run_id),
    )
    unary(
        Methods.RUN_TOOL_CALLS,
        RunToolCallsCall,
        lambda request: service.run_tool_calls(
            request.thread_id, request.run_id, limit=request.limit
        ),
    )
    unary(
        Methods.INSPECT_RUN,
        RunCall,
        lambda request: service.inspect_run(request.thread_id, request.run_id),
    )
    unary(
        Methods.PROMPT,
        PromptCall,
        lambda request: service.prompt(
            request.thread_id,
            request.request.prompt,
            request_id=request.request.request_id,
            run_id=request.request.run_id,
            account_name=request.request.account_name,
        ),
    )
    unary(
        Methods.GET_RECEIPT,
        ReceiptCall,
        lambda request: service._aread_receipt(
            request.thread_id,
            request.request_id,
            require_waitable=request.require_waitable,
        ),
    )
    unary(
        Methods.INTERRUPT,
        RunCall,
        lambda request: _interrupt(service, request),
    )
    unary(
        Methods.STEER_THREAD,
        SteerThreadCall,
        lambda request: service.steer_thread(
            request.thread_id, request.request.content
        ),
    )
    unary(
        Methods.STEER,
        SteerCall,
        lambda request: service.steer(
            request.thread_id, request.run_id, request.request.content
        ),
    )
    unary(
        Methods.RESUME,
        RunCall,
        lambda request: service.resume_checkpoint(
            request.thread_id, request.run_id, worker_stopped=False
        ),
    )
    unary(
        Methods.APPROVAL_REVIEWS,
        RunCall,
        lambda request: _approval_reviews(service, request),
    )
    unary(
        Methods.DECIDE_APPROVAL,
        ApprovalDecisionCall,
        lambda request: service.decide_approval(
            request.thread_id,
            request.run_id,
            request.request_id,
            approved=request.request.approved,
            expected_revision=request.request.expected_revision,
            feedback=request.request.feedback,
        ),
    )

    if on_shutdown is not None:

        def shutdown_operation(request: ShutdownRequest) -> ShutdownResponse:
            if request.expected_instance_id != instance_id:
                raise _AbortDetailError(
                    grpc.StatusCode.FAILED_PRECONDITION,
                    "instance_mismatch",
                    "Runtime instance identity did not match",
                )
            loop = asyncio.get_running_loop()
            loop.call_soon(on_shutdown)
            return ShutdownResponse(instance_id)

        unary(Methods.SHUTDOWN, ShutdownRequest, shutdown_operation)

    options = (
        ("grpc.max_send_message_length", config.max_message_bytes),
        ("grpc.max_receive_message_length", config.max_message_bytes),
    )
    server = grpc.aio.server(options=options)
    server.add_generic_rpc_handlers(
        (grpc.method_handlers_generic_handler(SERVICE_NAME, handlers),)
    )
    port = server.add_insecure_port(address)
    if not port:
        raise ValueError(f"Could not bind gRPC server to {address!r}")
    target = _parse_target(address, port)
    return AgentServiceGrpcServer(
        server,
        service=service,
        port=port,
        address=target,
        close_service=close_service,
    )


async def _inspect_agent(service: AgentService, agent_id: str):
    try:
        return service.inspect_agent(agent_id)
    except KeyError as exc:
        raise _AbortDetailError(
            grpc.StatusCode.NOT_FOUND,
            "agent_not_found",
            f"Agent {agent_id!r} is not registered",
        ) from exc


async def _active_runs(service: AgentService):
    return ActiveRunsResponse(runs=await service.active_runs())


async def _delete_thread(service: AgentService, thread_id: str):
    await service.delete_thread(thread_id)


def _update_workspace_policy(service: AgentService, request: WorkspacePolicyCall):
    data = request.request
    if isinstance(data.permissions, str) and data.resources is not None:
        raise _AbortDetailError(
            grpc.StatusCode.INVALID_ARGUMENT,
            "invalid_request",
            "Resource permissions cannot be combined with a permission preset",
        )
    if data.permissions is None:
        permissions = (
            PermissionSet(resources=frozenset(data.resources))
            if data.resources is not None
            else None
        )
    elif isinstance(data.permissions, str):
        permissions = data.permissions
    else:
        permissions = PermissionSet(
            frozenset(data.permissions), frozenset(data.resources or ())
        )
    return service.update_workspace_policy(
        request.thread_id,
        permissions=permissions,
        approval_policy=data.approval_policy,
        expected_revision=data.expected_revision,
    )


async def _runs(service: AgentService, thread_id: str):
    return RunsResponse(runs=await service.runs(thread_id))


async def _interrupt(service: AgentService, request: RunCall):
    return InterruptResponse(
        interrupted=await service.interrupt(request.thread_id, request.run_id)
    )


async def _approval_reviews(service: AgentService, request: RunCall):
    return ApprovalReviewsResponse(
        approvals=await service.approval_reviews(request.thread_id, request.run_id)
    )


__all__ = [
    "AgentServiceGrpcServer",
    "create_service_server",
    "method_path",
]
