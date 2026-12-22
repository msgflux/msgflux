"""JSON-encoded request and response envelopes for the gRPC transport."""

from __future__ import annotations

import msgspec

from msgflux.runtime.service.contracts import (
    ApprovalDecisionRequest,
    CompactRequest,
    Identifier,
    PromptRequest,
    ShutdownRequest,
    ShutdownResponse,
    SteerRequest,
    ThreadReasoningEffortRequest,
    WorkspacePolicyRequest,
)
from msgflux.runtime.service.grpc.config import ServiceGrpcConfig


class EmptyRequest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Marker payload for unary RPCs that need no arguments."""


class InspectAgentCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    agent_id: Identifier


class AccountModelCatalogCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    account_name: Identifier


class ThreadCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier


class SnapshotCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    limit: int | None = None
    at_item_id: str | None = None


class WatchCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    limit: int | None = None


class RunCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    run_id: Identifier


class RunToolCallsCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    run_id: Identifier
    limit: int | None = None


class PromptCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    request: PromptRequest


class ReceiptCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    request_id: Identifier
    require_waitable: bool = False


class CompactCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    request: CompactRequest


class ThreadReasoningEffortCall(
    msgspec.Struct, frozen=True, forbid_unknown_fields=True
):
    thread_id: Identifier
    request: ThreadReasoningEffortRequest


class WorkspacePolicyCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    request: WorkspacePolicyRequest


class SteerThreadCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    request: SteerRequest


class SteerCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    run_id: Identifier
    request: SteerRequest


class ApprovalDecisionCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: Identifier
    run_id: Identifier
    request_id: Identifier
    request: ApprovalDecisionRequest


class ServiceGrpcInspection(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Runtime identity and the gRPC policy loaded by this instance."""

    instance_id: str
    grpc: ServiceGrpcConfig


__all__ = [
    "AccountModelCatalogCall",
    "ApprovalDecisionCall",
    "CompactCall",
    "EmptyRequest",
    "InspectAgentCall",
    "PromptCall",
    "ReceiptCall",
    "RunCall",
    "RunToolCallsCall",
    "ServiceGrpcInspection",
    "ShutdownRequest",
    "ShutdownResponse",
    "SnapshotCall",
    "SteerCall",
    "SteerThreadCall",
    "ThreadCall",
    "ThreadReasoningEffortCall",
    "WatchCall",
    "WorkspacePolicyCall",
]
