"""Versioned native JSON/SSE contracts for AgentService clients."""

from typing import Annotated, Any, Literal

import msgspec

from msgflux.runtime.approvals.records import MAX_APPROVAL_FEEDBACK_LENGTH
from msgflux.runtime.permissions import ResourcePermission
from msgflux.runtime.service.delivery import ThreadDelivery
from msgflux.runtime.service.http.config import ServiceHTTPConfig
from msgflux.runtime.service.records import (
    AdmissionReceipt,
    ApprovalReview,
    EventRecord,
    RunResult,
    RunSummary,
    ServiceThread,
    SnapshotRecord,
    ThreadSteerResult,
)

__all__ = [
    "ActiveRunsResponse",
    "AgentsResponse",
    "ApprovalDecisionRequest",
    "ApprovalReview",
    "ApprovalReviewsResponse",
    "ErrorResponse",
    "EventRecord",
    "HealthRecord",
    "Identifier",
    "InterruptResponse",
    "MCPAddServerRequest",
    "MCPServerRecord",
    "MCPServersResponse",
    "MCPToolsResponse",
    "OpenThreadRequest",
    "PromptRequest",
    "ResourcePermission",
    "ResumeRequest",
    "ScheduleRequest",
    "SchedulesResponse",
    "RunSummary",
    "RunResult",
    "RunsResponse",
    "ServiceThread",
    "ServiceInspection",
    "ShutdownRequest",
    "ShutdownResponse",
    "SnapshotRecord",
    "SteerRequest",
    "ThreadSteerResult",
    "ThreadsResponse",
    "WorkspacePolicyRequest",
]

Identifier = Annotated[str, msgspec.Meta(min_length=1, max_length=512)]


class OpenThreadRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    agent_id: Identifier | None = None
    thread_id: Identifier | None = None
    cwd: str | None = None
    interactive: bool | None = None
    model: str | None = None
    account_name: Identifier | None = None
    require_configured_model: bool = False


class ThreadReasoningEffortRequest(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    effort: str


class PromptRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    prompt: str
    request_id: Identifier
    run_id: Identifier | None = None
    account_name: Identifier | None = None


class SteerRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    content: str
    schedule: str | None = None


class ScheduleRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    content: str
    schedule: str


class SchedulesResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    schedules: tuple[ThreadDelivery, ...]


class CompactRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    run_id: Identifier | None = None


class ResumeRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    pass


class ShutdownRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    expected_instance_id: Identifier


class ShutdownResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    instance_id: str
    accepted: bool = True


class ApprovalDecisionRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    approved: bool
    expected_revision: Annotated[int, msgspec.Meta(gt=0)]
    feedback: (
        Annotated[str, msgspec.Meta(max_length=MAX_APPROVAL_FEEDBACK_LENGTH)] | None
    ) = None


class WorkspacePolicyRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    permissions: tuple[str, ...] | Literal["read-only", "full-access"] | None = None
    resources: tuple[ResourcePermission, ...] | None = None
    approval_policy: Literal["on-request", "never"] | None = None
    expected_revision: Annotated[int, msgspec.Meta(ge=0)] | None = None


class AgentsResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    agents: tuple[str, ...]


class ThreadsResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    threads: tuple[ServiceThread, ...]


class RunsResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    runs: tuple[RunSummary, ...]


class ApprovalReviewsResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    approvals: tuple[ApprovalReview, ...]


class ActiveRunsResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    runs: tuple[AdmissionReceipt, ...]


class InterruptResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    interrupted: bool


class ErrorResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    code: Annotated[str, msgspec.Meta(min_length=1)]
    message: Annotated[str, msgspec.Meta(min_length=1)]


class HealthRecord(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    instance_id: str
    version: Literal[1] = 1
    default_agent: Identifier | None = None


class ServiceInspection(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Runtime identity and the HTTP policy loaded by this instance."""

    instance_id: str
    http: ServiceHTTPConfig


class MCPServerRecord(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True
):
    """Sanitized public metadata for one configured MCP server."""

    name: str
    scope: str
    startup: str
    transport: str
    status: str
    tool_count: int
    schema_cache: bool = False
    schema_ttl: float = 86400.0
    idle_timeout: float | None = None


class MCPServersResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    servers: tuple[MCPServerRecord, ...]


class MCPAddServerRequest(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True, omit_defaults=True
):
    name: Annotated[str, msgspec.Meta(min_length=1)]
    transport: Literal["stdio", "http"]
    command: str | None = None
    args: list[str] | None = None
    base_url: str | None = None
    scope: Literal["service", "workspace", "thread"] = "service"
    startup: Literal["lazy", "eager", "disabled"] = "lazy"
    schema_cache: bool = False
    schema_ttl: float = 86400.0
    idle_timeout: float | None = None


class MCPToolsResponse(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    server: str
    tools: tuple[dict[str, Any], ...]
