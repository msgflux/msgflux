"""Optional authenticated ASGI adapter for :class:`AgentService`."""

from __future__ import annotations

import asyncio
import hmac
import math
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from uuid import uuid4

import msgspec

from msgflux._private.async_join import run_joined
from msgflux.data.stores.history import _projection_options, validate_history_window
from msgflux.exceptions import EventBufferOverflowError
from msgflux.logger import logger
from msgflux.runtime.approvals import ApprovalConflictError
from msgflux.runtime.event_buffer import validate_event_buffer_limit
from msgflux.runtime.permissions import PermissionSet
from msgflux.runtime.service.api import AgentService
from msgflux.runtime.service.extensions import (
    ServiceExtension,
    ServiceExtensionInstallation,
)
from msgflux.runtime.service.http.asgi import (
    EventStream,
    Response,
    Router,
    lifespan,
)
from msgflux.runtime.service.http.asgi import (
    error as _error,
)
from msgflux.runtime.service.http.auth import (
    AUTH_IDENTITY_SCOPE_KEY,
    DEFAULT_ROUTE_AUTH,
    PUBLIC_ROUTE_AUTH,
    AuthIdentity,
)
from msgflux.runtime.service.http.compression import compression_middleware
from msgflux.runtime.service.http.config import ServiceHTTPConfig
from msgflux.runtime.service.http.cors import cors_middleware
from msgflux.runtime.service.http.records import (
    ActiveRunsResponse,
    AgentsResponse,
    ApprovalDecisionRequest,
    ApprovalReviewsResponse,
    CompactRequest,
    ErrorResponse,
    HealthRecord,
    InterruptResponse,
    MCPAddServerRequest,
    MCPServerRecord,
    MCPServersResponse,
    MCPToolsResponse,
    OpenThreadRequest,
    PromptRequest,
    ResumeRequest,
    RunsResponse,
    ScheduleRequest,
    SchedulesResponse,
    ServiceInspection,
    ShutdownRequest,
    ShutdownResponse,
    SteerRequest,
    ThreadReasoningEffortRequest,
    WorkspacePolicyRequest,
)
from msgflux.runtime.service.http.telemetry import (
    annotate_http_result,
    annotate_http_route,
    telemetry_middleware,
)
from msgflux.runtime.service.records import (
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
)
from msgflux.runtime.service.serialization import (
    _encode_event,
    encode_json,
    encode_snapshot,
    snapshot_block_iter,
)
from msgflux.runtime.service.subscriptions import (
    AgentSubscribeRequest,
    SubscribeRequest,
)
from msgflux.runtime.workspace.errors import WorkspaceIdentityError

_SSE_BATCH = 32
_SSE_YIELD_EVENTS = _SSE_BATCH * 4
_MCP_SERVER_FIELDS = (
    "name",
    "scope",
    "startup",
    "transport",
    "status",
    "tool_count",
)
_MCP_OPTIONAL_FIELDS = ("schema_cache", "schema_ttl", "idle_timeout")
_MCP_TOOL_FIELDS = (
    "name",
    "description",
    "inputSchema",
    "outputSchema",
    "annotations",
    "title",
    "icons",
)


def _mcp_registry(service):
    return getattr(service, "mcp_registry", None)


def _mcp_unavailable() -> Response:
    return _error("mcp_unavailable", "MCP registry is not configured", 503)


def _mcp_server_record(item) -> MCPServerRecord:
    if not isinstance(item, Mapping) or any(
        field not in item for field in _MCP_SERVER_FIELDS
    ):
        raise RuntimeError("MCP registry returned malformed server metadata")
    payload = {field: item[field] for field in _MCP_SERVER_FIELDS}
    for field in _MCP_OPTIONAL_FIELDS:
        if field in item and item[field] is not None:
            payload[field] = item[field]
    return msgspec.convert(payload, type=MCPServerRecord, strict=True)


def _mcp_tool_payload(tool) -> dict:
    if isinstance(tool, Mapping):
        payload = {
            field: tool[field]
            for field in _MCP_TOOL_FIELDS
            if field in tool and tool[field] is not None
        }
    else:
        payload = {}
        for field in _MCP_TOOL_FIELDS:
            value = getattr(tool, field, None)
            if value is not None:
                payload[field] = value
    if not isinstance(payload.get("name"), str) or not payload["name"].strip():
        raise RuntimeError("MCP tool metadata is missing a name")
    return payload


def _require_mcp_admin(*, enabled: bool) -> None:
    if not enabled:
        raise PermissionError("MCP server administration is disabled")


def _mcp_add_config(data: MCPAddServerRequest) -> dict:  # noqa: C901
    if not data.name.strip():
        raise ValueError("MCP server name must be non-empty")
    config = {
        "name": data.name,
        "transport": data.transport,
        "scope": data.scope,
        "startup": data.startup,
    }
    if data.command is not None:
        if not data.command.strip():
            raise ValueError("MCP stdio command must be non-empty")
        config["command"] = data.command
    if data.args is not None:
        config["args"] = data.args
    if data.base_url is not None:
        if not data.base_url.strip():
            raise ValueError("MCP HTTP base_url must be non-empty")
        config["base_url"] = data.base_url
    if data.transport == "stdio":
        if "command" not in config:
            raise ValueError("MCP stdio transport requires command")
        if "base_url" in config:
            raise ValueError("MCP stdio transport does not accept base_url")
    else:
        if "base_url" not in config:
            raise ValueError("MCP HTTP transport requires base_url")
        if "command" in config or "args" in config:
            raise ValueError("MCP HTTP transport does not accept command or args")
    if data.idle_timeout is not None:
        if not math.isfinite(data.idle_timeout) or data.idle_timeout <= 0:
            raise ValueError("idle_timeout must be a finite positive number of seconds")
        config["idle_timeout"] = data.idle_timeout
    ttl = data.schema_ttl
    if not math.isfinite(ttl) or ttl <= 0:
        raise ValueError("schema_ttl must be a finite positive number of seconds")
    if data.schema_cache:
        config["schema_cache"] = True
    if ttl != 86400.0:
        config["schema_ttl"] = ttl
    return config


async def _encode_snapshot_off_loop(snapshot, encoder=None) -> bytes:
    """Serialize a detached snapshot in a worker and join on cancellation."""
    encode = encode_snapshot if encoder is None else encoder
    return await run_joined(encode, snapshot)


async def _yield_loop() -> None:
    """Cooperative yield point used by the SSE watcher generator."""
    await asyncio.sleep(0)


def _prepare_watch_snapshot(snapshot):
    """Prepare streamed snapshot blocks or one fallback frame in a worker."""
    blocks = snapshot_block_iter(snapshot)
    if blocks is not None:
        return blocks, None
    return None, encode_snapshot(snapshot)


def _sse_frame(event: bytes, data: bytes) -> bytes:
    # Only fixed event names and compact msgspec JSON reach this helper.
    # JSON escapes CR and LF in strings, so each payload occupies one data line.
    return b"".join((b"event: ", event, b"\r\ndata: ", data, b"\r\n\r\n"))


def _response(
    value: object, status_code: int = 200, *, encoder=encode_json
) -> Response:
    annotate_http_result(value)
    return Response(encoder(value), status_code)


def _thread_payload(thread):
    payload = msgspec.to_builtins(thread)
    if thread.account_name is None:
        payload.pop("account_name")
    return payload


def _encode_thread(thread):
    return encode_json(_thread_payload(thread))


def create_service_app(  # noqa: C901
    service: AgentService,
    *,
    token: str,
    http_config: ServiceHTTPConfig | None = None,
    close_service: bool = False,
    event_buffer_limit: int | None = 1024,
    instance_id: str | None = None,
    on_shutdown: Callable[[], None] | None = None,
    extensions: Sequence[ServiceExtension] = (),
    mcp_admin: bool = False,
):
    """Create an authenticated HTTP/SSE app around an existing service.

    The service is borrowed by default. Set ``close_service`` only when this
    application owns its lifecycle. Selected ``extensions`` are bound to the
    service, may register HTTP routes, and own their asynchronous lifecycle for
    the duration of the application.
    """
    validate_event_buffer_limit(event_buffer_limit)
    http_config = http_config if http_config is not None else ServiceHTTPConfig()
    if not isinstance(http_config, ServiceHTTPConfig):
        raise TypeError("http_config must be a ServiceHTTPConfig")
    if not isinstance(token, str) or not token:
        raise ValueError("token must be a non-empty string")
    if not isinstance(mcp_admin, bool):
        raise TypeError("mcp_admin must be a bool")

    if instance_id is None:
        instance_id = uuid4().hex
    elif not isinstance(instance_id, str) or not instance_id.strip():
        raise ValueError("instance_id must be a non-empty string")

    router = Router()
    installation = ServiceExtensionInstallation(extensions)
    expected = f"Bearer {token}".encode()

    @router.route("GET", "/v1/health")
    async def health() -> Response:
        # Check service availability without invoking a configured Agent factory.
        await asyncio.to_thread(service.threads)
        return _response(HealthRecord(instance_id, default_agent=service.default_agent))

    @router.route("GET", "/v1/service/inspection")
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
            on_sent=on_shutdown,
        )

    @router.route("GET", "/v1/agents")
    async def list_agents() -> Response:
        return _response(AgentsResponse(agents=service.agents()))

    @router.route("GET", "/v1/events/status")
    async def event_source_status() -> Response:
        return _response({"sources": await service.event_source_status()})

    @router.route("GET", "/v1/agents/status")
    async def agents_status() -> Response:
        return _response({"agents": await service.agents_status()})

    @router.route("GET", "/v1/agents/{agent_id}/activity")
    async def agent_activity(agent_id: str, *, limit: int = 50) -> Response:
        return _response(
            {"deliveries": await service.agent_activity(agent_id, limit=limit)}
        )

    @router.route("GET", "/v1/deliveries")
    async def list_deliveries(*, failed: bool = False, limit: int = 50) -> Response:
        items = await service.list_deliveries(failed=failed, limit=limit)
        return _response({"deliveries": items})

    @router.route("GET", "/v1/deliveries/{delivery_id}")
    async def inspect_delivery(delivery_id: str) -> Response:
        return _response(await service.inspect_delivery(delivery_id))

    @router.route("POST", "/v1/deliveries/{delivery_id}/retry")
    async def retry_delivery(delivery_id: str) -> Response:
        return _response(await service.retry_delivery(delivery_id), 202)

    @router.route("GET", "/v1/agents/{agent_id}/inspection")
    async def inspect_agent(agent_id: str) -> Response:
        try:
            result = service.inspect_agent(agent_id)
        except KeyError:
            return _error(
                "agent_not_found", f"Agent {agent_id!r} is not registered", 404
            )
        return _response(result)

    @router.route("GET", "/v1/mcp/servers")
    async def list_mcp_servers() -> Response:
        registry = _mcp_registry(service)
        if registry is None:
            return _mcp_unavailable()
        records = tuple(_mcp_server_record(item) for item in registry.list())
        return _response(MCPServersResponse(records))

    @router.route("GET", "/v1/mcp/servers/{name}")
    async def get_mcp_server(name: str) -> Response:
        registry = _mcp_registry(service)
        if registry is None:
            return _mcp_unavailable()
        for item in registry.list():
            record = _mcp_server_record(item)
            if record.name == name:
                return _response(record)
        return _error("not_found", f"MCP server {name!r} is not registered", 404)

    @router.route("GET", "/v1/mcp/servers/{name}/tools")
    async def mcp_server_tools(
        name: str,
        *,
        workspace_id: str | None = None,
        thread_id: str | None = None,
    ) -> Response:
        registry = _mcp_registry(service)
        if registry is None:
            return _mcp_unavailable()
        async with registry.lease(
            name, workspace_id=workspace_id, thread_id=thread_id
        ) as binding:
            tools = tuple(_mcp_tool_payload(tool) for tool in binding.tools)
        return _response(MCPToolsResponse(name, tools))

    @router.route("POST", "/v1/mcp/servers")
    async def add_mcp_server(data: MCPAddServerRequest) -> Response:
        _require_mcp_admin(enabled=mcp_admin)
        registry = _mcp_registry(service)
        if registry is None:
            return _mcp_unavailable()
        await registry.add(_mcp_add_config(data))
        return Response(b"", 204)

    @router.route("DELETE", "/v1/mcp/servers/{name}")
    async def remove_mcp_server(name: str) -> Response:
        _require_mcp_admin(enabled=mcp_admin)
        registry = _mcp_registry(service)
        if registry is None:
            return _mcp_unavailable()
        await registry.remove(name)
        return Response(b"", 204)

    @router.route("POST", "/v1/mcp/servers/{name}/connect")
    async def connect_mcp_server(name: str) -> Response:
        registry = _mcp_registry(service)
        if registry is None:
            return _mcp_unavailable()
        await registry.connect(name)
        return Response(b"", 204)

    @router.route("POST", "/v1/mcp/servers/{name}/disconnect")
    async def disconnect_mcp_server(name: str) -> Response:
        registry = _mcp_registry(service)
        if registry is None:
            return _mcp_unavailable()
        await registry.disconnect(name)
        return Response(b"", 204)

    @router.route("GET", "/v1/runs/active")
    async def active_runs() -> Response:
        return _response(ActiveRunsResponse(runs=await service.active_runs()))

    @router.route("GET", "/v1/threads")
    async def list_threads() -> Response:
        threads = await asyncio.to_thread(service.threads)
        return _response({"threads": [_thread_payload(thread) for thread in threads]})

    @router.route("GET", "/v1/model-accounts")
    async def list_model_accounts() -> Response:
        return _response(await service.model_accounts())

    @router.route("GET", "/v1/model-accounts/{account_name}/models")
    async def list_account_models(account_name: str) -> Response:
        return _response(await service.account_model_catalog(account_name))

    @router.route("POST", "/v1/threads")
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

    @router.route("DELETE", "/v1/threads/{thread_id}")
    async def delete_thread(thread_id: str) -> Response:
        await service.delete_thread(thread_id)
        return Response(b"", 204)

    @router.route("POST", "/v1/threads/{thread_id}/subscriptions")
    async def subscribe_thread(thread_id: str, data: SubscribeRequest) -> Response:
        subscription = await service.subscribe_thread(
            thread_id, **msgspec.structs.asdict(data)
        )
        return _response(subscription, 201)

    @router.route("GET", "/v1/threads/{thread_id}/subscriptions")
    async def list_thread_subscriptions(thread_id: str) -> Response:
        subscriptions = await service.list_thread_subscriptions(thread_id)
        return _response({"subscriptions": subscriptions})

    @router.route("DELETE", "/v1/threads/{thread_id}/subscriptions/{subscription_id}")
    async def unsubscribe_thread(thread_id: str, subscription_id: str) -> Response:
        await service.unsubscribe_thread(thread_id, subscription_id)
        return Response(b"", 204)

    @router.route("POST", "/v1/agents/{agent_id}/subscriptions")
    async def subscribe_agent(agent_id: str, data: AgentSubscribeRequest) -> Response:
        subscription = await service.subscribe_agent(
            agent_id,
            **msgspec.structs.asdict(data),
        )
        return _response(subscription, 201)

    @router.route("GET", "/v1/agents/{agent_id}/subscriptions")
    async def list_agent_subscriptions(agent_id: str) -> Response:
        subscriptions = await service.list_agent_subscriptions(agent_id)
        return _response({"subscriptions": subscriptions})

    @router.route("DELETE", "/v1/agents/{agent_id}/subscriptions/{subscription_id}")
    async def unsubscribe_agent(agent_id: str, subscription_id: str) -> Response:
        await service.unsubscribe_agent(agent_id, subscription_id)
        return Response(b"", 204)

    @router.route("POST", "/v1/threads/{thread_id}/compact")
    async def compact(thread_id: str, data: CompactRequest) -> Response:
        return _response(await service.compact(thread_id, run_id=data.run_id))

    @router.route("GET", "/v1/threads/{thread_id}/status")
    async def thread_status(thread_id: str) -> Response:
        return _response(await service.thread_status(thread_id))

    @router.route("GET", "/v1/threads/{thread_id}/reasoning-effort")
    async def get_thread_reasoning_effort(thread_id: str) -> Response:
        return _response(await service.thread_reasoning_effort(thread_id))

    @router.route("PUT", "/v1/threads/{thread_id}/reasoning-effort")
    async def set_thread_reasoning_effort(
        thread_id: str, data: ThreadReasoningEffortRequest
    ) -> Response:
        return _response(
            await service.set_thread_reasoning_effort(thread_id, data.effort)
        )

    @router.route("GET", "/v1/threads/{thread_id}/workspace-policy")
    async def get_workspace_policy(thread_id: str) -> Response:
        return _response(await service.workspace_policy(thread_id))

    @router.route("PUT", "/v1/threads/{thread_id}/workspace-policy")
    async def update_workspace_policy(
        thread_id: str, data: WorkspacePolicyRequest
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

    @router.route("GET", "/v1/threads/{thread_id}/snapshot")
    async def get_snapshot(
        thread_id: str,
        *,
        limit: int | None = None,
        at_item_id: str | None = None,
    ) -> Response:
        snapshot = await service.snapshot(
            thread_id,
            limit=limit,
            at_item_id=at_item_id,
            **_projection_options(service.snapshot, limit is not None),
        )
        annotate_http_result(snapshot)
        return Response(await _encode_snapshot_off_loop(snapshot))

    @router.route("GET", "/v1/threads/{thread_id}/runs")
    async def list_runs(thread_id: str) -> Response:
        return _response(RunsResponse(runs=await service.runs(thread_id)))

    @router.route("GET", "/v1/threads/{thread_id}/result")
    async def thread_result(thread_id: str) -> Response:
        return _response(await service.thread_result(thread_id))

    @router.route("GET", "/v1/threads/{thread_id}/runs/{run_id}/result")
    async def run_result(thread_id: str, run_id: str) -> Response:
        return _response(await service.run_result(thread_id, run_id))

    @router.route("GET", "/v1/threads/{thread_id}/runs/{run_id}/activity")
    async def run_activity(thread_id: str, run_id: str) -> Response:
        return _response(await service.run_activity(thread_id, run_id))

    @router.route("GET", "/v1/threads/{thread_id}/runs/{run_id}/tool-calls")
    async def run_tool_calls(
        thread_id: str,
        run_id: str,
        *,
        limit: int | None = None,
    ) -> Response:
        return _response(await service.run_tool_calls(thread_id, run_id, limit=limit))

    @router.route("GET", "/v1/threads/{thread_id}/runs/{run_id}/inspection")
    async def inspect_run(thread_id: str, run_id: str) -> Response:
        return _response(await service.inspect_run(thread_id, run_id))

    @router.route("POST", "/v1/threads/{thread_id}/prompt")
    async def prompt(thread_id: str, data: PromptRequest) -> Response:
        receipt = await service.prompt(
            thread_id,
            data.prompt,
            request_id=data.request_id,
            run_id=data.run_id,
            account_name=data.account_name,
        )
        return _response(receipt, 202)

    @router.route("GET", "/v1/threads/{thread_id}/requests/{request_id}")
    async def get_receipt(
        thread_id: str,
        request_id: str,
        *,
        require_waitable: bool = False,
    ) -> Response:
        receipt = await service._aread_receipt(
            thread_id, request_id, require_waitable=require_waitable
        )
        return _response(receipt)

    @router.route("POST", "/v1/threads/{thread_id}/runs/{run_id}/interrupt")
    async def interrupt(thread_id: str, run_id: str) -> Response:
        return _response(
            InterruptResponse(interrupted=await service.interrupt(thread_id, run_id))
        )

    @router.route("POST", "/v1/threads/{thread_id}/steer")
    async def steer_thread(thread_id: str, data: SteerRequest) -> Response:
        # A live run queues into its inbox; an idle thread admits a new prompt.
        if data.schedule is not None:
            return _response(
                await service.schedule_thread(thread_id, data.content, data.schedule),
                202,
            )
        return _response(await service.steer_thread(thread_id, data.content), 202)

    @router.route("POST", "/v1/threads/{thread_id}/schedules")
    async def schedule_thread(thread_id: str, data: ScheduleRequest) -> Response:
        return _response(
            await service.schedule_thread(thread_id, data.content, data.schedule),
            202,
        )

    @router.route("GET", "/v1/threads/{thread_id}/schedules")
    async def list_schedules(thread_id: str) -> Response:
        schedules = await service.list_schedules(thread_id)
        return _response(SchedulesResponse(schedules=tuple(schedules)))

    @router.route("DELETE", "/v1/threads/{thread_id}/schedules/{delivery_id}")
    async def cancel_schedule(thread_id: str, delivery_id: str) -> Response:
        return _response(await service.cancel_schedule(thread_id, delivery_id))

    @router.route("POST", "/v1/threads/{thread_id}/schedules/{delivery_id}/cancel")
    async def cancel_schedule_post(thread_id: str, delivery_id: str) -> Response:
        return _response(await service.cancel_schedule(thread_id, delivery_id))

    @router.route("POST", "/v1/threads/{thread_id}/runs/{run_id}/steer")
    async def steer(thread_id: str, run_id: str, data: SteerRequest) -> Response:
        notification = await service.steer(thread_id, run_id, data.content)
        return _response(notification)

    @router.route("POST", "/v1/threads/{thread_id}/runs/{run_id}/resume")
    async def resume(thread_id: str, run_id: str, data: ResumeRequest) -> Response:
        # HTTP callers cannot assert worker quiescence. This only admits the
        # service's safe default recovery path.
        del data
        return _response(
            await service.resume_checkpoint(thread_id, run_id, worker_stopped=False),
            202,
        )

    @router.route("GET", "/v1/threads/{thread_id}/runs/{run_id}/approvals")
    async def approval_reviews(thread_id: str, run_id: str) -> Response:
        approvals = await service.approval_reviews(thread_id, run_id)
        return _response(ApprovalReviewsResponse(approvals=approvals))

    @router.route(
        "POST", "/v1/threads/{thread_id}/runs/{run_id}/approvals/{request_id}/decision"
    )
    async def decide_approval(
        thread_id: str,
        run_id: str,
        request_id: str,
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

    @router.route("GET", "/v1/threads/{thread_id}/watch")
    async def watch(
        headers: dict, thread_id: str, *, limit: int | None = None
    ) -> Response | EventStream:
        if b"last-event-id" in headers:
            return _error(
                "invalid_request",
                "Last-Event-ID replay is unsupported; reconnect for a fresh snapshot",
                422,
            )

        validate_history_window(limit)
        # Resolve the thread and trusted session before sending SSE headers.
        lease = await service.acquire_session(thread_id)
        await lease.aclose()

        async def records() -> AsyncGenerator[bytes, None]:
            async with service.watch(
                thread_id,
                event_buffer_limit=event_buffer_limit,
                limit=limit,
                **_projection_options(service.watch, limit is not None),
            ) as watcher:
                # Live events are queued at attach, while durable history loads.
                try:
                    snapshot_blocks, initial = await run_joined(
                        _prepare_watch_snapshot, watcher.snapshot
                    )
                finally:
                    watcher.release_snapshot()
                if snapshot_blocks is not None:
                    yield b"event: snapshot\r\ndata: "
                    for block in snapshot_blocks:
                        yield block
                    del snapshot_blocks
                    yield b"\r\n\r\n"
                else:
                    yield _sse_frame(b"snapshot", initial)
                    del initial
                pending = 0
                try:
                    async for event in watcher:
                        # Send immediately, amortizing ASGI writes only on backlog.
                        ready = watcher._take_ready(_SSE_BATCH - 1)
                        items = (event, *ready) if ready else (event,)
                        frames = [
                            _sse_frame(b"event", _encode_event(item)) for item in items
                        ]
                        frame = frames[0] if len(frames) == 1 else b"".join(frames)
                        pending += len(frames)
                        del frames, items, ready
                        yield frame
                        del frame
                        if pending >= _SSE_YIELD_EVENTS:
                            pending = 0
                            await _yield_loop()
                except EventBufferOverflowError:
                    yield _sse_frame(
                        b"error",
                        encode_json(
                            ErrorResponse(
                                "observer_overflow",
                                "Observation buffer overflowed; "
                                "reconnect for a fresh snapshot",
                            )
                        ),
                    )

        return EventStream(records())

    if on_shutdown is not None:
        router.route("POST", "/v1/shutdown")(shutdown)

    installation.bind(service, router)

    def resolve(scope):
        route, params, methods = router.match(scope)
        if route:
            annotate_http_route(scope["method"], route.template, params)
        return route, params, methods

    async def dispatch(scope, receive, send):
        route, params, methods = resolve(scope)
        if route is None:
            if methods:
                response = Response(
                    encode_json(
                        ErrorResponse("http_error", "The HTTP request is unsupported")
                    ),
                    405,
                    allow=b", ".join(method.encode() for method in methods),
                )
            else:
                response = _error(
                    "not_found", "The requested resource was not found", 404
                )
        else:
            try:
                response = await route.call(scope, receive, params)
            except Exception as exc:
                response = _exception_response(exc)
        if response is not None:
            await response.send(receive, send)

    authorized = (
        compression_middleware(dispatch) if http_config.compression else dispatch
    )

    async def reject_unauthorized(scope, receive, send):
        resolve(scope)
        await _error("unauthorized", "Bearer token required", 401).send(receive, send)

    async def authenticate(scope, receive, send):
        route, _params, _methods = router.match(scope)
        policy = DEFAULT_ROUTE_AUTH if route is None else route.auth
        if policy is PUBLIC_ROUTE_AUTH:
            await authorized(scope, receive, send)
            return
        credentials = [
            value for key, value in scope["headers"] if key == b"authorization"
        ]
        if policy is DEFAULT_ROUTE_AUTH:
            if len(credentials) != 1 or not hmac.compare_digest(
                credentials[0], expected
            ):
                await reject_unauthorized(scope, receive, send)
                return
            identity = AuthIdentity(id="service", scheme="bearer")
        else:
            if len(credentials) > 1:
                await reject_unauthorized(scope, receive, send)
                return
            headers: dict[bytes, bytes] = {}
            for key, value in scope["headers"]:
                if key in headers:
                    headers[key] = headers[key] + b", " + value
                else:
                    headers[key] = value
            try:
                identity = policy.authenticate(headers)
            except Exception:
                logger.exception("Route authentication failed")
                identity = None
            if not isinstance(identity, AuthIdentity):
                await reject_unauthorized(scope, receive, send)
                return
        scope[AUTH_IDENTITY_SCOPE_KEY] = identity
        await authorized(scope, receive, send)

    http = authenticate
    if http_config.cors_allow_origins:
        http = cors_middleware(http, http_config.cors_allow_origins)
    http = telemetry_middleware(http, instance_id)

    async def close_resources() -> None:
        errors: list[Exception] = []
        try:
            await installation.aclose()
        except Exception as error:
            errors.append(error)
        if close_service:
            try:
                await service.aclose()
            except Exception as error:
                errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Service cleanup failed", errors)

    close_callback = (
        close_resources if close_service or installation.extensions else None
    )

    async def startup_callback():
        await installation.startup()
        await service.start()

    async def app(scope, receive, send):
        if scope["type"] == "http":
            await http(scope, receive, send)
        elif scope["type"] == "lifespan":
            await lifespan(
                receive,
                send,
                close_callback,
                startup=startup_callback,
            )
        elif scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
        else:
            raise ValueError("Unsupported ASGI scope")

    return app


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
    logger.error("AgentService HTTP request failed", exc_info=exc)
    return _error("internal_error", "The service could not complete the request", 500)
