"""Versioned native JSON/SSE contracts for AgentService clients."""

import msgspec

from msgflux.runtime.service.contracts import (
    ActiveRunsResponse,
    AgentsResponse,
    ApprovalDecisionRequest,
    ApprovalReview,
    ApprovalReviewsResponse,
    CompactRequest,
    ErrorResponse,
    EventRecord,
    HealthRecord,
    Identifier,
    InterruptResponse,
    OpenThreadRequest,
    PromptRequest,
    ResourcePermission,
    ResumeRequest,
    RunResult,
    RunsResponse,
    RunSummary,
    ServiceThread,
    ShutdownRequest,
    ShutdownResponse,
    SnapshotRecord,
    SteerRequest,
    ThreadReasoningEffortRequest,
    ThreadsResponse,
    ThreadSteerResult,
    WorkspacePolicyRequest,
)
from msgflux.runtime.service.http.config import ServiceHTTPConfig

__all__ = [
    "ActiveRunsResponse",
    "AgentsResponse",
    "ApprovalDecisionRequest",
    "ApprovalReview",
    "ApprovalReviewsResponse",
    "CompactRequest",
    "ErrorResponse",
    "EventRecord",
    "HealthRecord",
    "Identifier",
    "InterruptResponse",
    "OpenThreadRequest",
    "PromptRequest",
    "ResourcePermission",
    "ResumeRequest",
    "RunSummary",
    "RunResult",
    "RunsResponse",
    "ServiceThread",
    "ServiceInspection",
    "ShutdownRequest",
    "ShutdownResponse",
    "SnapshotRecord",
    "SteerRequest",
    "ThreadReasoningEffortRequest",
    "ThreadSteerResult",
    "ThreadsResponse",
    "WorkspacePolicyRequest",
]


class ServiceInspection(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Runtime identity and the HTTP policy loaded by this instance."""

    instance_id: str
    http: ServiceHTTPConfig
