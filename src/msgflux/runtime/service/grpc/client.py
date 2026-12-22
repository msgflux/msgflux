"""Asynchronous gRPC client for a remote :class:`AgentService`."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, NoReturn

import grpc
import grpc.aio
import msgspec

from msgflux.runtime.compaction import CompactionResult
from msgflux.runtime.permissions import PermissionSet
from msgflux.runtime.service.activity import validate_tool_call_limit
from msgflux.runtime.service.contracts import (
    ActiveRunsResponse,
    AgentsResponse,
    ApprovalDecisionRequest,
    ApprovalReviewsResponse,
    CompactRequest,
    ErrorResponse,
    EventRecord,
    HealthRecord,
    InterruptResponse,
    OpenThreadRequest,
    PromptRequest,
    RunsResponse,
    ShutdownRequest,
    ShutdownResponse,
    SnapshotRecord,
    SteerRequest,
    ThreadReasoningEffortRequest,
    ThreadsResponse,
    WorkspacePolicyRequest,
)
from msgflux.runtime.service.grpc.config import ServiceGrpcConfig
from msgflux.runtime.service.grpc.protocol import (
    ERROR_CODE_METADATA_KEY,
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
    AccountModelCatalog,
    AdmissionReceipt,
    AgentInspection,
    ApprovalReview,
    ModelAccounts,
    RunActivity,
    RunInspection,
    RunResult,
    RunSummary,
    RunToolCalls,
    ServiceThread,
    ThreadReasoningEffort,
    ThreadStatus,
    ThreadSteerResult,
)
from msgflux.runtime.service.remote import (
    AgentServiceProtocolError,
    AgentServiceRemoteError,
    AgentServiceWatcher,
    raise_remote_error,
)
from msgflux.runtime.service.serialization import encode_json
from msgflux.runtime.workspace.policy import WorkspacePolicy

_FALLBACK_CODES = {
    grpc.StatusCode.UNAUTHENTICATED: "unauthorized",
    grpc.StatusCode.PERMISSION_DENIED: "forbidden",
    grpc.StatusCode.NOT_FOUND: "not_found",
    grpc.StatusCode.INVALID_ARGUMENT: "invalid_request",
    grpc.StatusCode.FAILED_PRECONDITION: "service_conflict",
    grpc.StatusCode.ABORTED: "service_conflict",
    grpc.StatusCode.RESOURCE_EXHAUSTED: "resource_exhausted",
    grpc.StatusCode.UNAVAILABLE: "unavailable",
    grpc.StatusCode.DEADLINE_EXCEEDED: "timeout",
}


class AgentServiceGrpcError(AgentServiceRemoteError):
    """A gRPC or wire-protocol failure from a remote AgentService."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        grpc_status: grpc.StatusCode | None = None,
    ) -> None:
        super().__init__(message, code=code)
        self.grpc_status = grpc_status


def _raise_rpc_error(exc: grpc.aio.AioRpcError) -> NoReturn:
    trailers = dict(exc.trailing_metadata() or ())
    code = trailers.get(ERROR_CODE_METADATA_KEY)
    if not code:
        code = _FALLBACK_CODES.get(exc.code(), exc.code().name.lower())
    details = exc.details()
    if exc.code() in {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.UNKNOWN}:
        message = "AgentService request failed"
    else:
        message = details or "AgentService request failed"
    remote = AgentServiceGrpcError(message, code=code, grpc_status=exc.code())
    try:
        error = ErrorResponse(code=code, message=message)
    except msgspec.ValidationError:
        fallback = "AgentService request failed"
        remote = AgentServiceGrpcError(fallback, code=code, grpc_status=exc.code())
        error = ErrorResponse(code=code, message=fallback)
    raise_remote_error(error, remote=remote)


class GrpcThreadWatcher:
    """One open observation stream. Closing it never interrupts the run."""

    def __init__(self, call, snapshot: SnapshotRecord) -> None:
        self.snapshot = snapshot
        self._call = call
        self._closed = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> EventRecord:
        if self._closed:
            raise StopAsyncIteration
        try:
            raw = await self._call.read()
        except grpc.aio.AioRpcError as exc:
            self._closed = True
            _raise_rpc_error(exc)
        except asyncio.CancelledError:
            if self._closed:
                raise StopAsyncIteration from None
            raise
        if raw == grpc.aio.EOF:
            self._closed = True
            raise StopAsyncIteration
        try:
            return msgspec.json.decode(raw, type=EventRecord)
        except (msgspec.DecodeError, TypeError, ValueError) as exc:
            await self.aclose()
            raise AgentServiceProtocolError(
                "Invalid event record in gRPC stream"
            ) from exc

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._call.cancel()


class AgentServiceGrpcClient:
    """Async client for the authenticated AgentService gRPC transport.

    A client created here owns its channel. Plaintext channels are restricted
    to loopback targets unless TLS credentials or an injected channel are
    supplied. An injected ``grpc.aio.Channel`` is borrowed and remains open
    after :meth:`aclose`.
    """

    def __init__(
        self,
        target: str,
        *,
        token: str,
        channel: grpc.aio.Channel | None = None,
        credentials: grpc.ChannelCredentials | None = None,
        timeout: float = 30.0,
        config: ServiceGrpcConfig | None = None,
    ) -> None:
        if not isinstance(token, str) or not token:
            raise ValueError("token must be a non-empty string")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target must be a non-empty string")
        if config is not None and not isinstance(config, ServiceGrpcConfig):
            raise TypeError("config must be a ServiceGrpcConfig")
        config = config if config is not None else ServiceGrpcConfig()
        normalized = (
            target[len("grpc://") :] if target.startswith("grpc://") else target
        )
        if not normalized:
            raise ValueError("target must be a non-empty string")
        if (
            channel is None
            and credentials is None
            and not is_loopback_target(normalized)
        ):
            raise ValueError(
                "remote gRPC targets require TLS credentials or an injected "
                "secure channel"
            )
        self.target = normalized
        self.base_url = (
            target if target.startswith("grpc://") else f"grpc://{normalized}"
        )
        self._timeout = timeout
        self._owns_channel = channel is None
        self._authorization = f"Bearer {token}"
        self._metadata = (("authorization", self._authorization),)
        self._credentials = credentials
        self._channel_options = (
            ("grpc.max_send_message_length", config.max_message_bytes),
            ("grpc.max_receive_message_length", config.max_message_bytes),
        )
        self._channel = channel
        self._unary_methods: dict[str, Any] = {}

    def _get_channel(self) -> grpc.aio.Channel:
        if self._channel is None:
            if self._credentials is not None:
                self._channel = grpc.aio.secure_channel(
                    self.target,
                    self._credentials,
                    options=self._channel_options,
                )
            else:
                self._channel = grpc.aio.insecure_channel(
                    self.target, options=self._channel_options
                )
        return self._channel

    async def aclose(self) -> None:
        if self._owns_channel and self._channel is not None:
            channel, self._channel = self._channel, None
            self._unary_methods.clear()
            await channel.close()

    def _method(self, method: str):
        call = self._unary_methods.get(method)
        if call is None:
            call = self._get_channel().unary_unary(
                method_path(method),
                request_serializer=serialize_raw,
                response_deserializer=deserialize_raw,
            )
            self._unary_methods[method] = call
        return call

    async def _call(
        self,
        method: str,
        request: Any,
        response_type: Any = None,
    ) -> Any:
        payload = encode_json(request)
        try:
            raw = await self._method(method)(
                payload,
                timeout=self._timeout,
                metadata=self._metadata,
            )
        except grpc.aio.AioRpcError as exc:
            _raise_rpc_error(exc)
        if response_type is None:
            return None
        try:
            return msgspec.json.decode(raw, type=response_type)
        except (msgspec.DecodeError, TypeError, ValueError) as exc:
            raise AgentServiceProtocolError(
                "Invalid JSON response from AgentService"
            ) from exc

    async def health(self) -> HealthRecord:
        """Return the authenticated runtime instance and protocol identity."""
        return await self._call(Methods.HEALTH, EmptyRequest(), HealthRecord)

    async def inspect_service(self) -> ServiceGrpcInspection:
        """Return the gRPC configuration loaded by the running server."""
        return await self._call(
            Methods.INSPECT_SERVICE, EmptyRequest(), ServiceGrpcInspection
        )

    async def shutdown(self, *, expected_instance_id: str) -> ShutdownResponse:
        """Request graceful shutdown of the expected runtime instance."""
        return await self._call(
            Methods.SHUTDOWN,
            ShutdownRequest(expected_instance_id=expected_instance_id),
            ShutdownResponse,
        )

    async def workspace_policy(self, thread_id: str) -> WorkspacePolicy:
        return await self._call(
            Methods.GET_WORKSPACE_POLICY, ThreadCall(thread_id), WorkspacePolicy
        )

    async def update_workspace_policy(
        self,
        thread_id: str,
        *,
        permissions: PermissionSet | Literal["read-only", "full-access"] | None = None,
        approval_policy: Literal["on-request", "never"] | None = None,
        expected_revision: int | None = None,
    ) -> WorkspacePolicy:
        if isinstance(permissions, PermissionSet):
            request = WorkspacePolicyRequest(
                permissions=tuple(sorted(permissions.grants)),
                resources=tuple(
                    sorted(
                        permissions.resources,
                        key=lambda item: (item.resource, item.action),
                    )
                ),
                approval_policy=approval_policy,
                expected_revision=expected_revision,
            )
        else:
            request = WorkspacePolicyRequest(
                permissions=permissions,
                approval_policy=approval_policy,
                expected_revision=expected_revision,
            )
        return await self._call(
            Methods.UPDATE_WORKSPACE_POLICY,
            WorkspacePolicyCall(thread_id, request),
            WorkspacePolicy,
        )

    async def agents(self) -> tuple[str, ...]:
        result = await self._call(Methods.LIST_AGENTS, EmptyRequest(), AgentsResponse)
        return result.agents

    async def inspect_agent(self, agent_id: str) -> AgentInspection:
        return await self._call(
            Methods.INSPECT_AGENT, InspectAgentCall(agent_id), AgentInspection
        )

    async def active_runs(self) -> tuple[AdmissionReceipt, ...]:
        result = await self._call(
            Methods.ACTIVE_RUNS, EmptyRequest(), ActiveRunsResponse
        )
        return result.runs

    async def threads(self) -> tuple[ServiceThread, ...]:
        result = await self._call(Methods.LIST_THREADS, EmptyRequest(), ThreadsResponse)
        return result.threads

    async def thread_status(self, thread_id: str) -> ThreadStatus:
        return await self._call(
            Methods.THREAD_STATUS, ThreadCall(thread_id), ThreadStatus
        )

    async def thread_reasoning_effort(self, thread_id: str) -> ThreadReasoningEffort:
        return await self._call(
            Methods.GET_THREAD_REASONING_EFFORT,
            ThreadCall(thread_id),
            ThreadReasoningEffort,
        )

    async def set_thread_reasoning_effort(
        self, thread_id: str, effort: str
    ) -> ThreadReasoningEffort:
        return await self._call(
            Methods.SET_THREAD_REASONING_EFFORT,
            ThreadReasoningEffortCall(thread_id, ThreadReasoningEffortRequest(effort)),
            ThreadReasoningEffort,
        )

    async def model_accounts(self) -> ModelAccounts:
        return await self._call(
            Methods.LIST_MODEL_ACCOUNTS, EmptyRequest(), ModelAccounts
        )

    async def account_model_catalog(self, account_name: str) -> AccountModelCatalog:
        return await self._call(
            Methods.ACCOUNT_MODEL_CATALOG,
            AccountModelCatalogCall(account_name),
            AccountModelCatalog,
        )

    async def open_thread(
        self,
        agent_id: str | None = None,
        *,
        thread_id: str | None = None,
        cwd: str | Path | None = None,
        interactive: bool | None = None,
        model: str | None = None,
        account_name: str | None = None,
        require_configured_model: bool = False,
    ) -> ServiceThread:
        request = OpenThreadRequest(
            agent_id=agent_id,
            thread_id=thread_id,
            cwd=str(cwd) if isinstance(cwd, Path) else cwd,
            interactive=interactive,
            model=model,
            account_name=account_name,
            require_configured_model=require_configured_model,
        )
        return await self._call(Methods.OPEN_THREAD, request, ServiceThread)

    async def snapshot(
        self,
        thread_id: str,
        *,
        limit: int | None = None,
        at_item_id: str | None = None,
    ) -> SnapshotRecord:
        return await self._call(
            Methods.SNAPSHOT,
            SnapshotCall(thread_id, limit=limit, at_item_id=at_item_id),
            SnapshotRecord,
        )

    async def runs(self, thread_id: str) -> tuple[RunSummary, ...]:
        result = await self._call(
            Methods.LIST_RUNS, ThreadCall(thread_id), RunsResponse
        )
        return result.runs

    async def delete_thread(self, thread_id: str) -> None:
        await self._call(Methods.DELETE_THREAD, ThreadCall(thread_id))

    async def compact(
        self, thread_id: str, *, run_id: str | None = None
    ) -> CompactionResult:
        return await self._call(
            Methods.COMPACT,
            CompactCall(thread_id, CompactRequest(run_id=run_id)),
            CompactionResult,
        )

    async def thread_result(self, thread_id: str) -> RunResult:
        return await self._call(Methods.THREAD_RESULT, ThreadCall(thread_id), RunResult)

    async def run_result(self, thread_id: str, run_id: str) -> RunResult:
        return await self._call(
            Methods.RUN_RESULT, RunCall(thread_id, run_id), RunResult
        )

    async def run_activity(self, thread_id: str, run_id: str) -> RunActivity:
        return await self._call(
            Methods.RUN_ACTIVITY, RunCall(thread_id, run_id), RunActivity
        )

    async def run_tool_calls(
        self,
        thread_id: str,
        run_id: str,
        *,
        limit: int | None = None,
    ) -> RunToolCalls:
        if limit is not None:
            validate_tool_call_limit(limit)
        return await self._call(
            Methods.RUN_TOOL_CALLS,
            RunToolCallsCall(thread_id, run_id, limit=limit),
            RunToolCalls,
        )

    async def inspect_run(self, thread_id: str, run_id: str) -> RunInspection:
        return await self._call(
            Methods.INSPECT_RUN, RunCall(thread_id, run_id), RunInspection
        )

    async def prompt(
        self,
        thread_id: str,
        prompt: str,
        *,
        request_id: str,
        run_id: str | None = None,
        account_name: str | None = None,
    ) -> AdmissionReceipt:
        return await self._call(
            Methods.PROMPT,
            PromptCall(
                thread_id,
                PromptRequest(
                    prompt=prompt,
                    request_id=request_id,
                    run_id=run_id,
                    account_name=account_name,
                ),
            ),
            AdmissionReceipt,
        )

    async def receipt(
        self,
        thread_id: str,
        request_id: str,
        *,
        require_waitable: bool = False,
    ) -> AdmissionReceipt:
        if not isinstance(require_waitable, bool):
            raise TypeError("require_waitable must be a bool")
        return await self._call(
            Methods.GET_RECEIPT,
            ReceiptCall(thread_id, request_id, require_waitable=require_waitable),
            AdmissionReceipt,
        )

    async def interrupt(self, thread_id: str, run_id: str) -> bool:
        result = await self._call(
            Methods.INTERRUPT, RunCall(thread_id, run_id), InterruptResponse
        )
        return result.interrupted

    async def steer_thread(self, thread_id: str, content: str) -> ThreadSteerResult:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if not content.strip():
            raise ValueError("`content` must be a non-empty string")
        return await self._call(
            Methods.STEER_THREAD,
            SteerThreadCall(thread_id, SteerRequest(content)),
            ThreadSteerResult,
        )

    async def steer(self, thread_id: str, run_id: str, content: str) -> dict[str, Any]:
        return await self._call(
            Methods.STEER,
            SteerCall(thread_id, run_id, SteerRequest(content)),
            dict[str, Any],
        )

    async def resume_checkpoint(self, thread_id: str, run_id: str) -> AdmissionReceipt:
        return await self._call(
            Methods.RESUME, RunCall(thread_id, run_id), AdmissionReceipt
        )

    async def approval_reviews(
        self, thread_id: str, run_id: str
    ) -> tuple[ApprovalReview, ...]:
        result = await self._call(
            Methods.APPROVAL_REVIEWS,
            RunCall(thread_id, run_id),
            ApprovalReviewsResponse,
        )
        return result.approvals

    async def decide_approval(
        self,
        thread_id: str,
        run_id: str,
        request_id: str,
        *,
        approved: bool,
        expected_revision: int,
        feedback: str | None = None,
    ) -> ApprovalReview:
        return await self._call(
            Methods.DECIDE_APPROVAL,
            ApprovalDecisionCall(
                thread_id,
                run_id,
                request_id,
                ApprovalDecisionRequest(
                    approved=approved,
                    expected_revision=expected_revision,
                    feedback=feedback,
                ),
            ),
            ApprovalReview,
        )

    @asynccontextmanager
    async def watch(self, thread_id: str, *, limit: int | None = None):
        """Connect and yield a watcher after receiving its atomic first snapshot."""
        call = self._get_channel().unary_stream(
            method_path(Methods.WATCH),
            request_serializer=serialize_raw,
            response_deserializer=deserialize_raw,
        )(
            encode_json(WatchCall(thread_id, limit=limit)),
            metadata=self._metadata,
            timeout=None,
        )
        try:
            try:
                if self._timeout is None:
                    first = await call.read()
                else:
                    async with asyncio.timeout(self._timeout):
                        first = await call.read()
            except TimeoutError as exc:
                raise AgentServiceGrpcError(
                    "Watch stream timed out before its snapshot",
                    code="timeout",
                    grpc_status=grpc.StatusCode.DEADLINE_EXCEEDED,
                ) from exc
            except grpc.aio.AioRpcError as exc:
                _raise_rpc_error(exc)
            if first == grpc.aio.EOF:
                raise AgentServiceProtocolError(
                    "Watch stream ended before its snapshot"
                )
            try:
                snapshot = msgspec.json.decode(first, type=SnapshotRecord)
            except (msgspec.DecodeError, TypeError, ValueError) as exc:
                raise AgentServiceProtocolError(
                    "Invalid initial snapshot in gRPC stream"
                ) from exc
            watcher = GrpcThreadWatcher(call, snapshot)
            try:
                yield watcher
            finally:
                await watcher.aclose()
        except BaseException:
            call.cancel()
            raise


__all__ = [
    "AgentServiceGrpcClient",
    "AgentServiceGrpcError",
    "AgentServiceProtocolError",
    "AgentServiceWatcher",
    "GrpcThreadWatcher",
]
