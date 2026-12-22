"""Wire names shared by the AgentService gRPC server and client."""

from __future__ import annotations

SERVICE_NAME = "msgflux.service.v1.AgentService"
ERROR_CODE_METADATA_KEY = "msgflux-error-code"


class Methods:
    HEALTH = "Health"
    INSPECT_SERVICE = "InspectService"
    SHUTDOWN = "Shutdown"
    LIST_AGENTS = "ListAgents"
    INSPECT_AGENT = "InspectAgent"
    ACTIVE_RUNS = "ActiveRuns"
    LIST_THREADS = "ListThreads"
    LIST_MODEL_ACCOUNTS = "ListModelAccounts"
    ACCOUNT_MODEL_CATALOG = "AccountModelCatalog"
    OPEN_THREAD = "OpenThread"
    DELETE_THREAD = "DeleteThread"
    COMPACT = "Compact"
    THREAD_STATUS = "ThreadStatus"
    GET_THREAD_REASONING_EFFORT = "GetThreadReasoningEffort"
    SET_THREAD_REASONING_EFFORT = "SetThreadReasoningEffort"
    GET_WORKSPACE_POLICY = "GetWorkspacePolicy"
    UPDATE_WORKSPACE_POLICY = "UpdateWorkspacePolicy"
    SNAPSHOT = "Snapshot"
    LIST_RUNS = "ListRuns"
    THREAD_RESULT = "ThreadResult"
    RUN_RESULT = "RunResult"
    RUN_ACTIVITY = "RunActivity"
    RUN_TOOL_CALLS = "RunToolCalls"
    INSPECT_RUN = "InspectRun"
    PROMPT = "Prompt"
    GET_RECEIPT = "GetReceipt"
    INTERRUPT = "Interrupt"
    STEER_THREAD = "SteerThread"
    STEER = "Steer"
    RESUME = "Resume"
    APPROVAL_REVIEWS = "ApprovalReviews"
    DECIDE_APPROVAL = "DecideApproval"
    WATCH = "Watch"


def method_path(name: str) -> str:
    return f"/{SERVICE_NAME}/{name}"


def serialize_raw(value: bytes) -> bytes:
    """Pass pre-encoded msgspec JSON bytes through the gRPC frame codec."""
    return value


def deserialize_raw(value: bytes) -> bytes:
    """Keep the gRPC request payload as msgspec JSON bytes for strict decoding."""
    return value
