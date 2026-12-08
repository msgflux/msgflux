"""Optional authenticated Litestar adapter for :class:`AgentService`."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

import msgspec
from litestar import Litestar, Request, Response, delete, get, post, put
from litestar.background_tasks import BackgroundTask
from litestar.config.cors import CORSConfig
from litestar.exceptions import HTTPException, ValidationException
from litestar.middleware import DefineMiddleware
from litestar.params import FromPath, FromQuery
from litestar.response.sse import ServerSentEvent, ServerSentEventMessage

from msgflux.data.stores.history import validate_history_window
from msgflux.exceptions import EventBufferOverflowError
from msgflux.logger import logger
from msgflux.runtime.approvals import ApprovalConflictError
from msgflux.runtime.event_buffer import validate_event_buffer_limit
from msgflux.runtime.permissions import PermissionSet
from msgflux.runtime.service.api import AgentService
from msgflux.runtime.service.http.compression import service_compression_config
from msgflux.runtime.service.http.config import ServiceHTTPConfig
from msgflux.runtime.service.http.records import (
    ActiveRunsResponse,
    AgentsResponse,
    ApprovalDecisionRequest,
    ApprovalReviewsResponse,
    CompactRequest,
    ErrorResponse,
    HealthRecord,
    InterruptResponse,
    OpenThreadRequest,
    PromptRequest,
    ResumeRequest,
    RunsResponse,
    ServiceInspection,
    ShutdownRequest,
    ShutdownResponse,
    SteerRequest,
    ThreadExtensionsResponse,
    ThreadReasoningEffortRequest,
    ThreadTitleRequest,
    WorkspacePolicyRequest,
    WorktreeCreateRequest,
    WorktreesResponse,
)
from msgflux.runtime.service.http.serialization import (
    encode_json,
    encode_snapshot,
    event_record,
)
from msgflux.runtime.service.http.telemetry import (
    annotate_http_response,
    annotate_http_result,
    service_telemetry_plugin,
)
from msgflux.runtime.service.records import (
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
)
from msgflux.runtime.workspace.errors import WorkspaceIdentityError

PathValue = FromPath[str]


def _response(
    value: object, status_code: int = 200, *, encoder=encode_json
) -> Response:
    annotate_http_result(value)
    return Response(
        content=encoder(value),
        status_code=status_code,
        media_type="application/json",
    )


def _error(code: str, message: str, status_code: int) -> Response:
    return _response(ErrorResponse(code=code, message=message), status_code)


def _thread_payload(thread):
    payload = msgspec.to_builtins(thread)
    for name in ("title", "account_name"):
        if payload[name] is None:
            payload.pop(name)
    return payload


def _encode_thread(thread):
    return encode_json(_thread_payload(thread))


class _BearerAuthMiddleware:
    """Authenticate before Litestar parses request bodies or calls handlers."""

    def __init__(self, app, *, token: str) -> None:
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", ()))
        presented = headers.get(b"authorization", b"")
        if not hmac.compare_digest(presented, self.expected):
            body = encode_json(ErrorResponse("unauthorized", "Bearer token required"))
            await send(
                {
                    "type": "http.response.start",
                    "status": 401,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"www-authenticate", b"Bearer"),
                        (b"content-length", str(len(body)).encode()),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)


def create_service_app(  # noqa: C901
    service: AgentService,
    *,
    token: str,
    http_config: ServiceHTTPConfig | None = None,
    close_service: bool = False,
    event_buffer_limit: int | None = 1024,
    instance_id: str | None = None,
    on_shutdown: Callable[[], None] | None = None,
) -> Litestar:
    """Create an authenticated HTTP/SSE app around an existing service.

    The service is borrowed by default. Set ``close_service`` only when this
    application owns its lifecycle.
    """
    validate_event_buffer_limit(event_buffer_limit)
    http_config = http_config if http_config is not None else ServiceHTTPConfig()
    if not isinstance(http_config, ServiceHTTPConfig):
        raise TypeError("http_config must be a ServiceHTTPConfig")
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")

    if instance_id is None:
        instance_id = uuid4().hex
    elif not isinstance(instance_id, str) or not instance_id.strip():
        raise ValueError("instance_id must be a non-empty string")

    @asynccontextmanager
    async def lifespan(_: Litestar) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if close_service:
                await service.aclose()

    @get("/v1/health")
    async def health() -> Response:
        # Check service availability without invoking a configured Agent factory.
        service.threads()
        return _response(HealthRecord(instance_id, default_agent=service.default_agent))

    @get("/v1/service/inspection")
    async def inspect_service() -> Response:
        return _response(ServiceInspection(instance_id, http_config))

    async def shutdown(data: ShutdownRequest) -> Response:
        if data.expected_instance_id != instance_id:
            return _error(
                "instance_mismatch", "Runtime instance identity did not match", 409
            )
        return Response(
            content=encode_json(ShutdownResponse(instance_id)),
            status_code=202,
            media_type="application/json",
            background=BackgroundTask(on_shutdown),
        )

    @get("/v1/agents")
    async def list_agents() -> Response:
        return _response(AgentsResponse(agents=service.agents()))

    @get("/v1/agents/{agent_id:str}/inspection")
    async def inspect_agent(agent_id: PathValue) -> Response:
        try:
            result = service.inspect_agent(agent_id)
        except KeyError:
            return _error(
                "agent_not_found", f"Agent {agent_id!r} is not registered", 404
            )
        return _response(result)

    @get("/v1/runs/active")
    async def active_runs() -> Response:
        return _response(ActiveRunsResponse(runs=await service.active_runs()))

    @get("/v1/threads")
    async def list_threads(
        *, recent: FromQuery[bool] = False, previews: FromQuery[bool] = False
    ) -> Response:
        if previews:
            threads, prompts = service.thread_previews()
            return _response(
                {
                    "threads": [_thread_payload(thread) for thread in threads],
                    "previews": prompts,
                }
            )
        return _response(
            {
                "threads": [
                    _thread_payload(thread) for thread in service.threads(recent=recent)
                ]
            }
        )

    @get("/v1/model-accounts")
    async def list_model_accounts() -> Response:
        return _response(await service.model_accounts())

    @get("/v1/model-accounts/{account_name:str}/models")
    async def list_account_models(account_name: FromPath[str]) -> Response:
        return _response(await service.account_model_catalog(account_name))

    @post("/v1/threads")
    async def open_thread(data: OpenThreadRequest) -> Response:
        thread = await service.open_thread(
            data.agent_id,
            thread_id=data.thread_id,
            cwd=data.cwd,
            interactive=data.interactive,
            model=data.model,
            account_name=data.account_name,
            require_configured_model=data.require_configured_model,
        )
        return _response(thread, 201, encoder=_encode_thread)

    @put("/v1/threads/{thread_id:str}/title")
    async def set_thread_title(
        thread_id: PathValue, data: ThreadTitleRequest
    ) -> Response:
        thread = await service.set_thread_title(thread_id, data.title)
        return _response(thread, encoder=_encode_thread)

    @delete("/v1/threads/{thread_id:str}")
    async def delete_thread(thread_id: PathValue) -> None:
        await service.delete_thread(thread_id)

    @get("/v1/threads/{thread_id:str}/worktrees")
    async def list_worktrees(thread_id: PathValue) -> Response:
        return _response(WorktreesResponse(await service.list_worktrees(thread_id)))

    @post("/v1/threads/{thread_id:str}/worktrees")
    async def create_worktree(
        thread_id: PathValue, data: WorktreeCreateRequest
    ) -> Response:
        worktree = await service.create_worktree(
            thread_id, data.branch, base=data.base, directory=data.directory
        )
        return _response(worktree, 201)

    @post("/v1/threads/{thread_id:str}/compact")
    async def compact(thread_id: PathValue, data: CompactRequest) -> Response:
        return _response(await service.compact(thread_id, run_id=data.run_id))

    @get("/v1/threads/{thread_id:str}/status")
    async def thread_status(thread_id: PathValue) -> Response:
        return _response(await service.thread_status(thread_id))

    @get("/v1/threads/{thread_id:str}/reasoning-effort")
    async def get_thread_reasoning_effort(thread_id: PathValue) -> Response:
        return _response(await service.thread_reasoning_effort(thread_id))

    @put("/v1/threads/{thread_id:str}/reasoning-effort")
    async def set_thread_reasoning_effort(
        thread_id: PathValue, data: ThreadReasoningEffortRequest
    ) -> Response:
        return _response(
            await service.set_thread_reasoning_effort(thread_id, data.effort)
        )

    @get("/v1/threads/{thread_id:str}/workspace-policy")
    async def get_workspace_policy(thread_id: PathValue) -> Response:
        return _response(await service.workspace_policy(thread_id))

    @put("/v1/threads/{thread_id:str}/workspace-policy")
    async def update_workspace_policy(
        thread_id: PathValue, data: WorkspacePolicyRequest
    ) -> Response:
        if isinstance(data.permissions, str) and data.resources is not None:
            return _error(
                "invalid_request",
                "Resource permissions cannot be combined with a permission preset",
                422,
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
        policy = await service.update_workspace_policy(
            thread_id,
            permissions=permissions,
            approval_policy=data.approval_policy,
            expected_revision=data.expected_revision,
        )
        return _response(policy)

    @get("/v1/threads/{thread_id:str}/extensions")
    async def list_thread_extensions(thread_id: PathValue) -> Response:
        extensions = await service.thread_extensions(thread_id)
        return _response(ThreadExtensionsResponse(extensions=extensions))

    @get("/v1/threads/{thread_id:str}/snapshot")
    async def get_snapshot(
        thread_id: PathValue,
        *,
        limit: FromQuery[int | None] = None,
        at_item_id: FromQuery[str | None] = None,
    ) -> Response:
        return _response(
            await service.snapshot(thread_id, limit=limit, at_item_id=at_item_id),
            encoder=encode_snapshot,
        )

    @get("/v1/threads/{thread_id:str}/runs")
    async def list_runs(thread_id: PathValue) -> Response:
        return _response(RunsResponse(runs=await service.runs(thread_id)))

    @get("/v1/threads/{thread_id:str}/result")
    async def thread_result(thread_id: PathValue) -> Response:
        return _response(await service.thread_result(thread_id))

    @get("/v1/threads/{thread_id:str}/runs/{run_id:str}/result")
    async def run_result(thread_id: PathValue, run_id: PathValue) -> Response:
        return _response(await service.run_result(thread_id, run_id))

    @get("/v1/threads/{thread_id:str}/runs/{run_id:str}/activity")
    async def run_activity(thread_id: PathValue, run_id: PathValue) -> Response:
        return _response(await service.run_activity(thread_id, run_id))

    @get("/v1/threads/{thread_id:str}/runs/{run_id:str}/tool-calls")
    async def run_tool_calls(
        thread_id: PathValue,
        run_id: PathValue,
        limit: int | None = None,
    ) -> Response:
        return _response(await service.run_tool_calls(thread_id, run_id, limit=limit))

    @get("/v1/threads/{thread_id:str}/runs/{run_id:str}/inspection")
    async def inspect_run(thread_id: PathValue, run_id: PathValue) -> Response:
        return _response(await service.inspect_run(thread_id, run_id))

    @post("/v1/threads/{thread_id:str}/prompt")
    async def prompt(thread_id: PathValue, data: PromptRequest) -> Response:
        receipt = await service.prompt(
            thread_id,
            data.prompt,
            request_id=data.request_id,
            account_name=data.account_name,
        )
        return _response(receipt, 202)

    @get("/v1/threads/{thread_id:str}/requests/{request_id:str}")
    async def get_receipt(
        thread_id: PathValue,
        request_id: PathValue,
        *,
        require_waitable: FromQuery[bool] = False,
    ) -> Response:
        receipt = (
            service._wait_receipt(thread_id, request_id)
            if require_waitable
            else service.receipt(thread_id, request_id)
        )
        return _response(receipt)

    @post("/v1/threads/{thread_id:str}/runs/{run_id:str}/interrupt")
    async def interrupt(thread_id: PathValue, run_id: PathValue) -> Response:
        return _response(
            InterruptResponse(interrupted=await service.interrupt(thread_id, run_id))
        )

    @post("/v1/threads/{thread_id:str}/steer")
    async def steer_thread(thread_id: PathValue, data: SteerRequest) -> Response:
        # A live run queues into its inbox; an idle thread admits a new prompt.
        return _response(await service.steer_thread(thread_id, data.content), 202)

    @post("/v1/threads/{thread_id:str}/runs/{run_id:str}/steer")
    async def steer(
        thread_id: PathValue, run_id: PathValue, data: SteerRequest
    ) -> Response:
        notification = await service.steer(thread_id, run_id, data.content)
        return _response(notification)

    @post("/v1/threads/{thread_id:str}/runs/{run_id:str}/resume")
    async def resume(
        thread_id: PathValue, run_id: PathValue, data: ResumeRequest
    ) -> Response:
        # HTTP callers cannot assert worker quiescence. This only admits the
        # service's safe default recovery path.
        del data
        return _response(
            await service.resume_checkpoint(thread_id, run_id, worker_stopped=False),
            202,
        )

    @get("/v1/threads/{thread_id:str}/runs/{run_id:str}/approvals")
    async def approval_reviews(thread_id: PathValue, run_id: PathValue) -> Response:
        approvals = await service.approval_reviews(thread_id, run_id)
        return _response(ApprovalReviewsResponse(approvals=approvals))

    @post(
        "/v1/threads/{thread_id:str}/runs/{run_id:str}/approvals/{request_id:str}/decision"
    )
    async def decide_approval(
        thread_id: PathValue,
        run_id: PathValue,
        request_id: PathValue,
        data: ApprovalDecisionRequest,
    ) -> Response:
        review = await service.decide_approval(
            thread_id,
            run_id,
            request_id,
            approved=data.approved,
            expected_revision=data.expected_revision,
            feedback=data.feedback,
        )
        return _response(review)

    @get("/v1/threads/{thread_id:str}/watch")
    async def watch(
        request: Request, thread_id: PathValue, *, limit: FromQuery[int | None] = None
    ) -> Response:
        if request.headers.get("last-event-id") is not None:
            return _error(
                "invalid_request",
                "Last-Event-ID replay is unsupported; reconnect for a fresh snapshot",
                422,
            )

        try:
            validate_history_window(limit)
            # Resolve the thread and trusted session before sending SSE headers.
            # The watcher captures the live projection atomically with attach.
            lease = await service.acquire_session(thread_id)
            await lease.aclose()
        except Exception as exc:
            return _exception_response(exc)

        async def records() -> AsyncIterator[ServerSentEventMessage]:
            async with service.watch(
                thread_id, event_buffer_limit=event_buffer_limit, limit=limit
            ) as watcher:
                # Live events are queued at attach, while durable history loads.
                initial = ServerSentEventMessage(
                    event="snapshot",
                    data=encode_snapshot(watcher.snapshot).decode(),
                )
                watcher.release_snapshot()
                yield initial
                del initial
                try:
                    async for event in watcher:
                        yield ServerSentEventMessage(
                            event="event",
                            data=encode_json(event_record(event)).decode(),
                        )
                except EventBufferOverflowError:
                    yield ServerSentEventMessage(
                        event="error",
                        data=encode_json(
                            ErrorResponse(
                                "observer_overflow",
                                "Observation buffer overflowed; "
                                "reconnect for a fresh snapshot",
                            )
                        ).decode(),
                    )

        # ASGIStreamingResponse does not explicitly close its async iterator if
        # a send is cancelled after yielding a chunk. Close it after the
        # response to ensure the observer detaches on a disconnect.
        stream = records()

        async def close_stream() -> None:
            # An async generator's aclose method is not a coroutine function;
            # BackgroundTask otherwise calls it without awaiting its result.
            await stream.aclose()

        return ServerSentEvent(stream, background=BackgroundTask(close_stream))

    route_handlers = [
        health,
        inspect_service,
        list_agents,
        inspect_agent,
        active_runs,
        list_threads,
        list_model_accounts,
        list_account_models,
        open_thread,
        delete_thread,
        set_thread_title,
        list_worktrees,
        create_worktree,
        thread_status,
        get_thread_reasoning_effort,
        set_thread_reasoning_effort,
        get_workspace_policy,
        update_workspace_policy,
        get_snapshot,
        list_thread_extensions,
        list_runs,
        run_activity,
        run_tool_calls,
        inspect_run,
        thread_result,
        run_result,
        prompt,
        get_receipt,
        interrupt,
        steer,
        steer_thread,
        compact,
        resume,
        approval_reviews,
        decide_approval,
        watch,
    ]
    if on_shutdown is not None:
        route_handlers.append(post("/v1/shutdown")(shutdown))

    return Litestar(
        route_handlers=route_handlers,
        compression_config=service_compression_config(enabled=http_config.compression),
        cors_config=(
            CORSConfig(
                allow_origins=list(http_config.cors_allow_origins),
                allow_methods=["GET", "POST", "PUT", "OPTIONS"],
                allow_headers=[
                    "Authorization",
                    "Content-Type",
                    "Last-Event-ID",
                    "traceparent",
                    "tracestate",
                    "baggage",
                ],
                expose_headers=["WWW-Authenticate"],
                allow_credentials=False,
            )
            if http_config.cors_allow_origins
            else None
        ),
        middleware=[DefineMiddleware(_BearerAuthMiddleware, token=token)],
        lifespan=[lifespan],
        plugins=[service_telemetry_plugin(instance_id)],
        before_send=[annotate_http_response],
        exception_handlers={
            ServiceBusyError: _domain_error,
            ServiceConflictError: _domain_error,
            ServiceRecoveryRequiredError: _domain_error,
            ApprovalConflictError: _domain_error,
            WorkspaceIdentityError: _domain_error,
            PermissionError: _domain_error,
            KeyError: _domain_error,
            ValueError: _domain_error,
            ValidationException: _validation_error,
            HTTPException: _http_error,
            Exception: _unexpected_error,
        },
    )


def _domain_error(request: Request, exc: Exception) -> Response:
    del request
    return _exception_response(exc)


def _exception_response(exc: Exception) -> Response:
    if isinstance(exc, ApprovalConflictError):
        return _error("approval_conflict", str(exc), 409)
    if isinstance(exc, WorkspaceIdentityError):
        return _error("recovery_required", str(exc), 409)
    if isinstance(exc, PermissionError):
        return _error("forbidden", "The operation is not authorized", 403)
    if isinstance(exc, ServiceBusyError):
        return _error("service_busy", str(exc), 409)
    if isinstance(exc, ServiceConflictError):
        return _error("service_conflict", str(exc), 409)
    if isinstance(exc, ServiceRecoveryRequiredError):
        return _error("recovery_required", str(exc), 409)
    if isinstance(exc, KeyError):
        return _error("not_found", "The requested resource was not found", 404)
    if isinstance(exc, ValueError):
        return _error("invalid_request", str(exc), 422)
    return _error("internal_error", "The service could not complete the request", 500)


def _validation_error(request: Request, exc: ValidationException) -> Response:
    del request, exc
    return _error("invalid_request", "The request body is invalid", 422)


def _http_error(request: Request, exc: HTTPException) -> Response:
    del request
    if exc.status_code == 404:
        return _error("not_found", "The requested resource was not found", 404)
    if exc.status_code in {400, 422}:
        return _error("invalid_request", "The request is invalid", 422)
    if 400 <= exc.status_code < 500:
        return _error("http_error", "The HTTP request is unsupported", exc.status_code)
    return _error("internal_error", "The service could not complete the request", 500)


def _unexpected_error(request: Request, exc: Exception) -> Response:
    del request
    logger.error("AgentService HTTP request failed", exc_info=exc)
    return _error("internal_error", "The service could not complete the request", 500)
