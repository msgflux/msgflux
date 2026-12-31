"""Native asynchronous HTTP/SSE client for a remote :class:`AgentService`."""

from __future__ import annotations

from contextlib import aclosing, asynccontextmanager
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Literal, NoReturn
from urllib.parse import quote, urlencode

import httpx2
import msgspec

from msgflux.runtime.approvals import ApprovalConflictError
from msgflux.runtime.compaction import CompactionResult
from msgflux.runtime.permissions import PermissionSet
from msgflux.runtime.service import (
    AdmissionReceipt,
    AgentInspection,
    ApprovalReview,
    RunActivity,
    RunInspection,
    RunResult,
    RunSummary,
    RunToolCalls,
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
    ServiceThread,
    ThreadSteerResult,
)
from msgflux.runtime.service.activity import (
    validate_tool_call_limit,
)
from msgflux.runtime.service.coalescing import CoalescePolicy
from msgflux.runtime.service.delivery import (
    AgentDeliveryStatus,
    DeliveryInfo,
    ThreadDelivery,
    validate_delivery_limit,
)
from msgflux.runtime.service.event_sources import EventSourceStatus
from msgflux.runtime.service.http.records import (
    ActiveRunsResponse,
    AgentsResponse,
    ApprovalDecisionRequest,
    ApprovalReviewsResponse,
    CompactRequest,
    ErrorResponse,
    EventRecord,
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
    SnapshotRecord,
    SteerRequest,
    ThreadReasoningEffortRequest,
    ThreadsResponse,
    WorkspacePolicyRequest,
)
from msgflux.runtime.service.records import (
    AccountModelCatalog,
    ModelAccounts,
    ThreadReasoningEffort,
    ThreadStatus,
)
from msgflux.runtime.service.subscriptions import (
    AgentSubscribeRequest,
    AgentSubscription,
    SubscribeRequest,
    ThreadSubscription,
)
from msgflux.runtime.workspace.policy import WorkspacePolicy


class AgentServiceHTTPError(RuntimeError):
    """An HTTP or wire-protocol failure from a remote AgentService."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class AgentServiceProtocolError(AgentServiceHTTPError):
    """The server returned a malformed or incompatible response."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message, code="protocol_error", status_code=status_code)


_DOMAIN_ERRORS = {
    "service_busy": ServiceBusyError,
    "service_conflict": ServiceConflictError,
    "recovery_required": ServiceRecoveryRequiredError,
    "approval_conflict": ApprovalConflictError,
    "forbidden": PermissionError,
}


def _raise_service_error(
    error: ErrorResponse, *, status_code: int | None = None
) -> NoReturn:
    remote = AgentServiceHTTPError(
        error.message, code=error.code, status_code=status_code
    )
    exception = _DOMAIN_ERRORS.get(error.code)
    if exception is not None:
        raise exception(error.message) from remote
    raise remote


def _raise_sse_error(data: str) -> NoReturn:
    try:
        error = msgspec.json.decode(data, type=ErrorResponse)
    except msgspec.DecodeError as exc:
        raise AgentServiceProtocolError("Invalid SSE error record") from exc
    _raise_service_error(error)


class _DeliveriesResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    deliveries: tuple[DeliveryInfo, ...]


class _SourceStatusResponse(msgspec.Struct, frozen=True):
    sources: tuple[EventSourceStatus, ...]


class _AgentsStatusResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    agents: tuple[AgentDeliveryStatus, ...]


class _ThreadSubscriptionsResponse(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    subscriptions: tuple[ThreadSubscription, ...]


class _AgentSubscriptionsResponse(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    subscriptions: tuple[AgentSubscription, ...]


class RemoteThreadWatcher:
    """One open observation stream. Closing it never interrupts the run."""

    def __init__(self, response, snapshot: SnapshotRecord, events) -> None:
        self.snapshot = snapshot
        self._response = response
        self._source_events = events
        self._events = self._iter_events(events)
        self._closed = False

    def __aiter__(self):
        return self

    async def __anext__(self) -> EventRecord:
        if self._closed:
            raise StopAsyncIteration
        try:
            return await anext(self._events)
        except StopAsyncIteration:
            await self.aclose()
            raise
        finally:
            if self._closed:
                await self._close_events()

    async def _iter_events(self, events):
        async for name, data in events:
            if name == "error":
                _raise_sse_error(data)
            if name != "event":
                continue
            try:
                yield msgspec.json.decode(data, type=EventRecord)
            except (msgspec.DecodeError, TypeError, ValueError) as exc:
                raise AgentServiceProtocolError(
                    "Invalid event record in SSE stream"
                ) from exc

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                await self._response.aclose()
            finally:
                await self._close_events()

    async def _close_events(self) -> None:
        # An in-flight read owns the generator until __anext__ finishes.
        if not self._events.ag_running:
            try:
                await self._events.aclose()
            finally:
                await self._source_events.aclose()


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class AgentServiceClient:
    """Async client for the versioned AgentService HTTP API.

    A client created here owns its HTTP connection pool and ignores ambient
    proxy environment variables, so service bearer credentials are only sent to
    ``base_url``. An injected client is borrowed, keeps its caller configuration
    (including an explicit proxy), and remains open after :meth:`aclose`.

    ``max_event_size`` bounds a single server-sent event, in bytes, for
    :meth:`watch` streams. ``None`` (the default) keeps events unbounded so
    large initial snapshots are never rejected by the native 1 MiB default.
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str,
        client: httpx2.AsyncClient | None = None,
        timeout: float = 30.0,
        max_event_size: int | None = None,
    ) -> None:
        if not isinstance(token, str) or not token:
            raise ValueError("token must be a non-empty string")
        if max_event_size is not None and (
            isinstance(max_event_size, bool) or not isinstance(max_event_size, int)
        ):
            raise TypeError("max_event_size must be a positive int or None")
        if max_event_size is not None and max_event_size <= 0:
            raise ValueError("max_event_size must be a positive int or None")
        self.base_url = base_url.rstrip("/")
        # ``None`` keeps watch streams unbounded: service snapshots are
        # legitimately large, so the native 1 MiB default must not apply
        # unless the caller opts into a limit.
        self._max_event_size = max_event_size
        self._owns_client = client is None
        self._authorization = f"Bearer {token}"
        self._client = client or httpx2.AsyncClient(
            timeout=timeout,
            # Service requests carry a bearer token; never route them through
            # ambient HTTP_PROXY/ALL_PROXY configuration.
            trust_env=False,
        )
        if self._owns_client and _is_loopback(httpx2.URL(self.base_url).host):
            # Avoid compressing large snapshots and flushing each local SSE delta.
            self._client.headers["Accept-Encoding"] = "identity"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def health(self) -> HealthRecord:
        """Return the authenticated runtime instance and protocol identity."""
        return await self._json("GET", "/v1/health", HealthRecord)

    async def inspect_service(self) -> ServiceInspection:
        """Return the HTTP configuration loaded by the running server."""
        try:
            return await self._json("GET", "/v1/service/inspection", ServiceInspection)
        except AgentServiceHTTPError as error:
            if error.status_code == 404:
                raise AgentServiceHTTPError(
                    "The running service does not support service inspection "
                    "(GET /v1/service/inspection). Restart or upgrade the server.",
                    code=error.code,
                    status_code=404,
                ) from error
            raise

    async def shutdown(self, *, expected_instance_id: str) -> ShutdownResponse:
        """Request graceful shutdown of the expected runtime instance."""
        request = ShutdownRequest(expected_instance_id=expected_instance_id)
        return await self._json("POST", "/v1/shutdown", ShutdownResponse, request)

    async def workspace_policy(self, thread_id: str) -> WorkspacePolicy:
        """Return the host-selected current workspace policy for a thread."""
        return await self._json(
            "GET",
            self._thread_path(thread_id) + "/workspace-policy",
            WorkspacePolicy,
        )

    async def update_workspace_policy(
        self,
        thread_id: str,
        *,
        permissions: PermissionSet | Literal["read-only", "full-access"] | None = None,
        approval_policy: Literal["on-request", "never"] | None = None,
        expected_revision: int | None = None,
    ) -> WorkspacePolicy:
        """Replace selected policy fields, optionally using revision CAS."""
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
        return await self._json(
            "PUT",
            self._thread_path(thread_id) + "/workspace-policy",
            WorkspacePolicy,
            request,
        )

    async def agents(self) -> tuple[str, ...]:
        result = await self._json("GET", "/v1/agents", AgentsResponse)
        return result.agents

    async def inspect_agent(self, agent_id: str) -> AgentInspection:
        """Inspect registered defaults without creating a session or loading models."""
        try:
            return await self._json(
                "GET",
                "/v1/agents/" + _segment(agent_id) + "/inspection",
                AgentInspection,
            )
        except AgentServiceHTTPError as error:
            if error.status_code == 404 and agent_id in await self.agents():
                raise AgentServiceHTTPError(
                    "The running service does not support agent inspection. "
                    "Restart or upgrade the server.",
                    code=error.code,
                    status_code=404,
                ) from error
            raise

    async def active_runs(self) -> tuple[AdmissionReceipt, ...]:
        """List live root workers without loading sessions."""
        try:
            result = await self._json("GET", "/v1/runs/active", ActiveRunsResponse)
        except AgentServiceHTTPError as error:
            if error.status_code == 404:
                raise AgentServiceHTTPError(
                    "The running service does not support active-run listing "
                    "(GET /v1/runs/active). Restart or upgrade the server.",
                    code=error.code,
                    status_code=404,
                ) from error
            raise
        return result.runs

    async def threads(self) -> tuple[ServiceThread, ...]:
        result = await self._json("GET", "/v1/threads", ThreadsResponse)
        return result.threads

    async def thread_status(self, thread_id: str) -> ThreadStatus:
        """Return the model, account and workspace status for a thread."""
        return await self._json(
            "GET", self._thread_path(thread_id) + "/status", ThreadStatus
        )

    async def thread_reasoning_effort(self, thread_id: str) -> ThreadReasoningEffort:
        return await self._json(
            "GET",
            self._thread_path(thread_id) + "/reasoning-effort",
            ThreadReasoningEffort,
        )

    async def set_thread_reasoning_effort(
        self, thread_id: str, effort: str
    ) -> ThreadReasoningEffort:
        return await self._json(
            "PUT",
            self._thread_path(thread_id) + "/reasoning-effort",
            ThreadReasoningEffort,
            ThreadReasoningEffortRequest(effort),
        )

    async def model_accounts(self) -> ModelAccounts:
        return await self._json("GET", "/v1/model-accounts", ModelAccounts)

    async def account_model_catalog(self, account_name: str) -> AccountModelCatalog:
        path = "/v1/model-accounts/" + quote(account_name, safe="") + "/models"
        return await self._json("GET", path, AccountModelCatalog)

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
        )
        payload = msgspec.to_builtins(request)
        if model is not None:
            payload["model"] = model
        else:
            payload.pop("model", None)
        if account_name is None:
            payload.pop("account_name")
        else:
            payload["account_name"] = account_name
        if require_configured_model:
            payload["require_configured_model"] = True
        else:
            payload.pop("require_configured_model")
        return await self._json("POST", "/v1/threads", ServiceThread, payload)

    async def snapshot(
        self, thread_id: str, *, limit: int | None = None, at_item_id: str | None = None
    ) -> SnapshotRecord:
        path = self._thread_path(thread_id) + "/snapshot"
        query = {}
        if limit is not None:
            query["limit"] = limit
        if at_item_id is not None:
            query["at_item_id"] = at_item_id
        if query:
            path += "?" + urlencode(query)
        return await self._json("GET", path, SnapshotRecord)

    async def runs(self, thread_id: str) -> tuple[RunSummary, ...]:
        """Return typed saved-run metadata without exposing checkpoint state."""
        result = await self._json(
            "GET", self._thread_path(thread_id) + "/runs", RunsResponse
        )
        return result.runs

    async def delete_thread(self, thread_id: str) -> None:
        """Remove an idle thread from service listings and admission."""
        await self._request("DELETE", self._thread_path(thread_id))

    async def subscribe_thread(
        self,
        thread_id: str,
        *,
        server: str,
        event: str,
        source: str = "mcp",
        arguments: dict | None = None,
        filters: dict | None = None,
        once: bool = False,
        expires_at: float | None = None,
        event_ttl: float | None = None,
        min_interval: float = 0.0,
        coalesce: CoalescePolicy | None = None,
    ) -> ThreadSubscription:
        """Create a durable thread event subscription."""
        request = SubscribeRequest(
            server=server,
            event=event,
            source=source,
            arguments=arguments,
            filters=filters,
            once=once,
            expires_at=expires_at,
            event_ttl=event_ttl,
            min_interval=min_interval,
            coalesce=coalesce,
        )
        return await self._json(
            "POST",
            self._thread_path(thread_id) + "/subscriptions",
            ThreadSubscription,
            request,
        )

    async def list_thread_subscriptions(
        self, thread_id: str
    ) -> tuple[ThreadSubscription, ...]:
        """List durable subscriptions attached to a thread."""
        result = await self._json(
            "GET",
            self._thread_path(thread_id) + "/subscriptions",
            _ThreadSubscriptionsResponse,
        )
        return result.subscriptions

    async def unsubscribe_thread(self, thread_id: str, subscription_id: str) -> None:
        """Delete one thread subscription by its opaque ID."""
        await self._request(
            "DELETE",
            self._thread_path(thread_id)
            + "/subscriptions/"
            + _segment(subscription_id),
        )

    async def subscribe_agent(
        self,
        agent_id: str,
        *,
        server: str,
        event: str,
        source: str = "mcp",
        arguments: dict | None = None,
        filters: dict | None = None,
        once: bool = False,
        expires_at: float | None = None,
        event_ttl: float | None = None,
        min_interval: float = 0.0,
        coalesce: CoalescePolicy | None = None,
        routing: Literal["inbox", "conversation"] = "inbox",
        conversation_key: str = "data.thread",
    ) -> AgentSubscription:
        """Create a durable agent event subscription."""
        request = AgentSubscribeRequest(
            server=server,
            event=event,
            source=source,
            arguments=arguments,
            filters=filters,
            once=once,
            expires_at=expires_at,
            event_ttl=event_ttl,
            min_interval=min_interval,
            coalesce=coalesce,
            routing=routing,
            conversation_key=conversation_key,
        )
        return await self._json(
            "POST",
            self._agent_path(agent_id) + "/subscriptions",
            AgentSubscription,
            request,
        )

    async def list_agent_subscriptions(
        self, agent_id: str
    ) -> tuple[AgentSubscription, ...]:
        """List durable subscriptions attached to an agent."""
        result = await self._json(
            "GET",
            self._agent_path(agent_id) + "/subscriptions",
            _AgentSubscriptionsResponse,
        )
        return result.subscriptions

    async def unsubscribe_agent(self, agent_id: str, subscription_id: str) -> None:
        """Delete one agent subscription by its opaque ID."""
        await self._request(
            "DELETE",
            self._agent_path(agent_id) + "/subscriptions/" + _segment(subscription_id),
        )

    async def compact(
        self, thread_id: str, *, run_id: str | None = None
    ) -> CompactionResult:
        """Compact a paused/failed thread and return the committed operation result."""
        return await self._json(
            "POST",
            self._thread_path(thread_id) + "/compact",
            CompactionResult,
            CompactRequest(run_id=run_id),
        )

    async def thread_result(self, thread_id: str) -> RunResult:
        """Fetch the latest admitted run's status and final answer without waiting."""
        return await self._json(
            "GET", self._thread_path(thread_id) + "/result", RunResult
        )

    async def run_result(self, thread_id: str, run_id: str) -> RunResult:
        """Fetch only the status and final answer for a recorded run."""
        path = self._thread_path(thread_id) + "/runs/" + _segment(run_id) + "/result"
        return await self._json("GET", path, RunResult)

    async def run_activity(self, thread_id: str, run_id: str) -> RunActivity:
        """Read process-local activity without reconstructing conversation state."""
        path = self._thread_path(thread_id) + "/runs/" + _segment(run_id) + "/activity"
        return await self._json("GET", path, RunActivity)

    async def run_tool_calls(
        self,
        thread_id: str,
        run_id: str,
        *,
        limit: int | None = None,
    ) -> RunToolCalls:
        """Read recent started calls without tool outputs or conversation state."""
        if limit is not None:
            validate_tool_call_limit(limit)
        path = (
            self._thread_path(thread_id)
            + "/runs/"
            + _segment(run_id)
            + "/tool-calls"
            + (f"?limit={limit}" if limit is not None else "")
        )
        try:
            return await self._json("GET", path, RunToolCalls)
        except AgentServiceHTTPError as error:
            if error.status_code == 404:
                # Unknown runs also return404: retain that distinction instead
                # of incorrectly diagnosing every missing run as an old daemon.
                await self.run_activity(thread_id, run_id)
                raise AgentServiceHTTPError(
                    "The running service does not support recent tool calls. "
                    "Restart or upgrade the server.",
                    code=error.code,
                    status_code=404,
                ) from error
            raise

    async def inspect_run(self, thread_id: str, run_id: str) -> RunInspection:
        """Read execution diagnostics without admitting or resuming work."""
        path = (
            self._thread_path(thread_id) + "/runs/" + _segment(run_id) + "/inspection"
        )
        return await self._json(
            "GET",
            path,
            RunInspection,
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
        request = PromptRequest(
            prompt=prompt,
            request_id=request_id,
            run_id=run_id,
            account_name=account_name,
        )
        payload = msgspec.to_builtins(request)
        if run_id is None:
            payload.pop("run_id")
        return await self._json(
            "POST", self._thread_path(thread_id) + "/prompt", AdmissionReceipt, payload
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
        path = self._thread_path(thread_id) + "/requests/" + _segment(request_id)
        if require_waitable:
            path += "?require_waitable=true"
        return await self._json("GET", path, AdmissionReceipt)

    async def interrupt(self, thread_id: str, run_id: str) -> bool:
        path = self._thread_path(thread_id) + "/runs/" + _segment(run_id) + "/interrupt"
        result = await self._json("POST", path, InterruptResponse)
        return result.interrupted

    async def steer_thread(
        self,
        thread_id: str,
        content: str,
        *,
        schedule: str | None = None,
    ):
        """Queue into a live run or admit a new prompt on an idle thread.

        The server decides atomically. Nothing is retried here: after an
        uncertain transport failure, inspect the thread instead of resending.
        Supplying ``schedule`` delegates to the scheduled steering contract.
        """
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if not content.strip():
            raise ValueError("`content` must be a non-empty string")
        if schedule is not None:
            return await self.schedule_thread(thread_id, content, schedule)
        return await self._json(
            "POST",
            self._thread_path(thread_id) + "/steer",
            ThreadSteerResult,
            {"content": content},
        )

    async def event_source_status(self) -> tuple[EventSourceStatus, ...]:
        response = await self._json("GET", "/v1/events/status", _SourceStatusResponse)
        return response.sources

    async def agents_status(self) -> tuple[AgentDeliveryStatus, ...]:
        response = await self._json("GET", "/v1/agents/status", _AgentsStatusResponse)
        return response.agents

    async def agent_activity(
        self, agent_id: str, *, limit: int = 50
    ) -> tuple[DeliveryInfo, ...]:
        validate_delivery_limit(limit)
        response = await self._json(
            "GET",
            self._agent_path(agent_id) + f"/activity?limit={limit}",
            _DeliveriesResponse,
        )
        return response.deliveries

    async def list_deliveries(
        self, *, failed: bool = False, limit: int = 50
    ) -> tuple[DeliveryInfo, ...]:
        validate_delivery_limit(limit)
        if type(failed) is not bool:
            raise TypeError("failed must be a boolean")
        path = f"/v1/deliveries?limit={limit}" + ("&failed=true" if failed else "")
        response = await self._json("GET", path, _DeliveriesResponse)
        return response.deliveries

    async def inspect_delivery(self, delivery_id: str) -> DeliveryInfo:
        return await self._json(
            "GET", "/v1/deliveries/" + _segment(delivery_id), DeliveryInfo
        )

    async def retry_delivery(self, delivery_id: str) -> DeliveryInfo:
        return await self._json(
            "POST", "/v1/deliveries/" + _segment(delivery_id) + "/retry", DeliveryInfo
        )

    async def schedule_thread(self, thread_id: str, content: str, schedule: str):
        """Schedule steering content for a thread at a relative or ISO time."""
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if not content.strip():
            raise ValueError("`content` must be a non-empty string")
        if not isinstance(schedule, str):
            raise TypeError("schedule must be a string")
        if not schedule.strip():
            raise ValueError("`schedule` must be a non-empty string")
        return await self._json(
            "POST",
            self._thread_path(thread_id) + "/schedules",
            ThreadDelivery,
            ScheduleRequest(content=content, schedule=schedule),
        )

    async def list_schedules(self, thread_id: str):
        """List pending thread deliveries in service order."""
        result = await self._json(
            "GET",
            self._thread_path(thread_id) + "/schedules",
            SchedulesResponse,
        )
        return result.schedules

    async def cancel_schedule(self, thread_id: str, delivery_id: str):
        """Cancel one pending schedule without affecting other deliveries."""
        return await self._json(
            "DELETE",
            self._thread_path(thread_id) + "/schedules/" + _segment(delivery_id),
            ThreadDelivery,
        )

    async def steer(self, thread_id: str, run_id: str, content: str) -> dict[str, Any]:
        path = self._thread_path(thread_id) + "/runs/" + _segment(run_id) + "/steer"
        response = await self._request(
            "POST", path, json=msgspec.to_builtins(SteerRequest(content))
        )
        try:
            return msgspec.json.decode(response.content, type=dict[str, Any])
        except (msgspec.DecodeError, TypeError, ValueError) as exc:
            raise AgentServiceProtocolError("Invalid steer response") from exc

    async def resume_checkpoint(self, thread_id: str, run_id: str) -> AdmissionReceipt:
        path = self._thread_path(thread_id) + "/runs/" + _segment(run_id) + "/resume"
        return await self._json("POST", path, AdmissionReceipt, ResumeRequest())

    async def approval_reviews(
        self, thread_id: str, run_id: str
    ) -> tuple[ApprovalReview, ...]:
        """List reviewable approval requests for one run."""
        path = self._thread_path(thread_id) + "/runs/" + _segment(run_id) + "/approvals"
        result = await self._json("GET", path, ApprovalReviewsResponse)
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
        """Record a reviewer decision without resuming the paused run."""
        path = (
            self._thread_path(thread_id)
            + "/runs/"
            + _segment(run_id)
            + "/approvals/"
            + _segment(request_id)
            + "/decision"
        )
        request = ApprovalDecisionRequest(
            approved=approved,
            expected_revision=expected_revision,
            feedback=feedback,
        )
        return await self._json("POST", path, ApprovalReview, request)

    async def mcp_servers(self) -> list[dict]:
        """List sanitized MCP server status records."""
        result = await self._json("GET", "/v1/mcp/servers", MCPServersResponse)
        return [msgspec.to_builtins(item) for item in result.servers]

    async def list_mcp_servers(self) -> list[dict]:
        """Alias for :meth:`mcp_servers`."""
        return await self.mcp_servers()

    async def mcp_server(self, name: str) -> dict:
        """Return one sanitized MCP server status record."""
        path = "/v1/mcp/servers/" + _segment(name)
        result = await self._json("GET", path, MCPServerRecord)
        return msgspec.to_builtins(result)

    async def add_mcp_server(self, config: dict) -> None:
        """Add a trusted MCP server configuration through the admin route."""
        request = msgspec.convert(config, type=MCPAddServerRequest, strict=True)
        await self._request(
            "POST", "/v1/mcp/servers", json=msgspec.to_builtins(request)
        )

    async def remove_mcp_server(self, name: str) -> None:
        await self._request("DELETE", "/v1/mcp/servers/" + _segment(name))

    async def connect_mcp_server(self, name: str) -> None:
        await self._request("POST", "/v1/mcp/servers/" + _segment(name) + "/connect")

    async def disconnect_mcp_server(self, name: str) -> None:
        await self._request("POST", "/v1/mcp/servers/" + _segment(name) + "/disconnect")

    async def mcp_server_tools(
        self,
        name: str,
        *,
        workspace_id: str | None = None,
        thread_id: str | None = None,
    ) -> list[dict]:
        """Lease one MCP server briefly and return its tool metadata."""
        params = {
            key: value
            for key, value in (
                ("workspace_id", workspace_id),
                ("thread_id", thread_id),
            )
            if value is not None
        }
        result = await self._json(
            "GET",
            "/v1/mcp/servers/" + _segment(name) + "/tools",
            MCPToolsResponse,
            params=params,
        )
        return [dict(tool) for tool in result.tools]

    @asynccontextmanager
    async def watch(self, thread_id: str, *, limit: int | None = None):
        """Connect and yield a watcher after receiving its atomic first snapshot.

        Reconnection is caller controlled; each new connection starts with a
        fresh snapshot and does not replay missed deltas.
        """
        path = self._thread_path(thread_id) + "/watch"
        if limit is not None:
            path += "?" + urlencode({"limit": limit})
        async with self._client.sse(
            self.base_url + path,
            headers={
                "Accept": "text/event-stream",
                "Authorization": self._authorization,
            },
            timeout=httpx2.Timeout(connect=10.0, read=None, write=10.0, pool=10.0),
            # ``None`` keeps genuinely large snapshots readable; an explicit
            # caller limit is enforced by the native event decoder.
            max_event_size=self._max_event_size,
        ) as source:
            response = source.response
            await self._raise_for_response(response)
            events = _sse_events(source)
            try:
                try:
                    name, data = await anext(events)
                except StopAsyncIteration as exc:
                    raise AgentServiceProtocolError(
                        "Watch stream ended before its snapshot"
                    ) from exc
                if name == "error":
                    _raise_sse_error(data)
                if name != "snapshot":
                    raise AgentServiceProtocolError(
                        "Watch stream did not begin with a snapshot"
                    )
                try:
                    snapshot = msgspec.json.decode(data, type=SnapshotRecord)
                except (msgspec.DecodeError, TypeError, ValueError) as exc:
                    raise AgentServiceProtocolError(
                        "Invalid initial snapshot in SSE stream"
                    ) from exc
                watcher = RemoteThreadWatcher(response, snapshot, events)
                try:
                    yield watcher
                finally:
                    await watcher.aclose()
            except BaseException:
                # An in-flight read owns the generator until __anext__ returns;
                # closing it concurrently raises. The native SSE context still
                # closes the response, which unblocks that pending read.
                if not events.ag_running:
                    await events.aclose()
                raise

    async def _json(self, method: str, path: str, result_type, body=None, **kwargs):
        payload = msgspec.to_builtins(body) if body is not None else None
        response = await self._request(method, path, json=payload, **kwargs)
        try:
            return msgspec.json.decode(response.content, type=result_type)
        except (msgspec.DecodeError, TypeError, ValueError) as exc:
            raise AgentServiceProtocolError(
                "Invalid JSON response from AgentService"
            ) from exc

    async def _request(self, method: str, path: str, **kwargs):
        kwargs.setdefault("headers", {})["Authorization"] = self._authorization
        response = await self._client.request(method, self.base_url + path, **kwargs)
        await self._raise_for_response(response)
        return response

    async def _raise_for_response(self, response: httpx2.Response) -> None:
        if response.is_success:
            return
        await response.aread()
        _raise_service_error(_error_payload(response), status_code=response.status_code)

    @staticmethod
    def _resource_path(resource: str, resource_id: str) -> str:
        return f"/v1/{resource}/" + _segment(resource_id)

    @classmethod
    def _thread_path(cls, thread_id: str) -> str:
        return cls._resource_path("threads", thread_id)

    @classmethod
    def _agent_path(cls, agent_id: str) -> str:
        return cls._resource_path("agents", agent_id)


def _segment(value: str) -> str:
    encoded = quote(value, safe="")
    # Dot segments are unreserved characters, but HTTP clients normalize them
    # before dispatch. Encode them so they remain opaque identifiers.
    if encoded in {".", ".."}:
        return encoded.replace(".", "%2E")
    return encoded


def _error_payload(response: httpx2.Response) -> ErrorResponse:
    try:
        return msgspec.json.decode(response.content, type=ErrorResponse)
    except (msgspec.DecodeError, TypeError, ValueError):
        return ErrorResponse("http_error", "AgentService request failed")


async def _sse_events(source: httpx2.EventSource):
    """Adapt native httpx2 SSE events to ``(event, data)`` tuples.

    Event framing, content-type validation, CRLF handling, and the size limit
    stay in :class:`httpx2.EventSource`; this adapter only exposes the tuple
    shape the watcher consumes and owns closing the native iteration, so watch
    teardown and cancellation release the connection deterministically.

    Native :class:`httpx2.SSEError` failures (non-SSE media type, oversized
    event, undecodable body) are wire-protocol failures for this client.
    """
    native = aiter(source)
    try:
        async with aclosing(native):
            async for sse in native:
                yield sse.event, sse.data
    except (httpx2.SSEError, httpx2.DecodingError) as exc:
        raise AgentServiceProtocolError(
            f"Invalid SSE stream from AgentService: {exc}"
        ) from exc
