"""Serializable records for the Agent service and its portable projections."""

from typing import Any, Literal

import msgspec

from msgflux.runtime.workspace.policy import WorkspacePolicy
from msgflux.tasks.records import TaskSummary

AdmissionStatus = Literal[
    "accepted", "running", "completed", "paused", "interrupted", "failed"
]


class AgentModelDeployment(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Safe metadata for one named model deployment, never credentials.

    ``account_name`` is ``None`` when the deployment inherits the execution
    account. ``is_default`` marks the first (default) deployment.
    """

    model_name: str
    model: str
    description: str
    reasoning_effort: str | None = None
    account_name: str | None = None
    is_default: bool = False


class AgentConfiguration(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Host-published registration defaults, never live sessions or credentials."""

    harness: str | None = None
    factory: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    permissions: tuple[str, ...] | None = None
    tools_active: tuple[str, ...] | None = None
    tools_deferred: tuple[str, ...] | None = None
    subagents: tuple[str, ...] | None = None
    extensions: tuple[str, ...] | None = None
    preset: str | None = None
    prompt_source: Literal["default", "preset", "file"] | None = None
    prompt_file: str | None = None
    config_path: str | None = None
    config_digest: str | None = None
    supports_model_override: bool = False
    models: tuple[AgentModelDeployment, ...] = ()
    model_fallback: bool = False


class AgentInspection(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Loaded service registration, without thread/run-specific overrides."""

    agent_id: str
    is_default: bool
    account_name: str
    configuration: AgentConfiguration | None = None


class ThreadSteerResult(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Outcome of one thread-scoped steering attempt, without promising retries.

    ``queued`` published the content to the live run's existing AgentInbox;
    ``started`` admitted the content as a new prompt on an idle thread. Neither
    outcome is idempotent: a repeated call publishes or admits again.
    """

    thread_id: str
    run_id: str
    status: Literal["queued", "started"]
    notification_id: str | None = None
    request_id: str | None = None


class RunSummary(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Public metadata for a saved execution, without checkpoint state."""

    run_id: str
    status: str
    updated_at: float | None = None


class ApprovalReview(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Safe review metadata for one host-authorized approval request."""

    request_id: str
    tool_call_id: str
    tool_name: str
    status: str
    revision: int
    expires_at: float
    diff: str | None = None
    feedback: str | None = None


class ServiceConflictError(RuntimeError):
    """A request identity, thread binding, or ownership conflicts with stored state."""


class ServiceBusyError(RuntimeError):
    """A thread already has work that must settle or be resumed."""


class ServiceRecoveryRequiredError(RuntimeError):
    """An old execution cannot be safely dispatched without host reconciliation."""


class ServiceThread(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: str
    agent_id: str
    cwd: str | None = None
    interactive: bool = True
    model: str | None = None
    account_name: str | None = None


class ModelAccounts(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    default: str
    accounts: tuple[str, ...]
    providers_by_account: dict[str, tuple[str, ...]] | None = None


class CatalogModel(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    id: str
    name: str


class CatalogProvider(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    id: str
    models: tuple[CatalogModel, ...]


class AccountModelCatalog(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    account_name: str
    providers: tuple[CatalogProvider, ...]


class ThreadReasoningEffort(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    current: str | None
    pending: str | None
    options: tuple[str, ...]
    native_update: bool = False


class ThreadStatus(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Current model, account and effective workspace policy for one thread."""

    thread_id: str
    default_account: str
    active_account: str | None = None
    model_id: str | None = None
    provider: str | None = None
    reasoning_effort: str | None = None
    context_capacity: int | None = None
    policy: WorkspacePolicy | None = None


class AdmissionReceipt(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    thread_id: str
    request_id: str
    run_id: str
    status: AdmissionStatus
    error: str | None = None
    version: Literal[1] = 1
    revision: int = 0


class RunResult(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Settled answer from one recorded run, without events or full history."""

    thread_id: str
    run_id: str
    status: AdmissionStatus
    output: str | None = None
    error: str | None = None


class RunActivityEvent(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Bounded diagnostic labels; never tool arguments or event payloads."""

    event_type: str
    timestamp: str
    source_path: tuple[str, ...] = ()
    tool_name: str | None = None


class RunActivity(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Locally observed execution activity, separate from recovery evidence."""

    thread_id: str
    run_id: str
    status: AdmissionStatus
    local_worker: bool = False
    last_event_type: str | None = None
    last_event_at: str | None = None
    seconds_since_event: float | None = None
    interrupt_requested: bool | None = None
    interrupt_requested_at: str | None = None
    seconds_since_interrupt: float | None = None
    recent_events: tuple[RunActivityEvent, ...] = ()


class RunToolCall(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One started call with a bounded argument preview, never its output."""

    tool_name: str
    timestamp: str
    tool_call_id: str | None = None
    run_id: str | None = None
    source_path: tuple[str, ...] = ()
    arguments_preview: str = ""
    arguments_truncated: bool = False


class RunToolCalls(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Recent process-local calls; an inactive worker has no retained timeline."""

    thread_id: str
    run_id: str
    status: AdmissionStatus
    local_worker: bool = False
    tool_calls: tuple[RunToolCall, ...] = ()


class RunInspection(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Read-only recovery evidence for one foreground service run."""

    run_id: str
    receipt: AdmissionReceipt | None = None
    checkpoint_status: str | None = None
    checkpoint_revision: int | None = None
    local_worker: bool = False
    requires_quiescence: bool = False
    approval_phase: str | None = None
    approval_request_count: int = 0
    background_tasks: tuple[TaskSummary, ...] = ()
    reasons: tuple[str, ...] = ()


class AdmissionRecord(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    receipt: AdmissionReceipt
    namespace: str
    prompt: str
    owner_id: str | None = None
    account_name: str | None = None
    reasoning_effort: str | None = None


class SnapshotRecord(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Portable projection of a thread's durable and live presentation state."""

    thread_id: str
    namespace: str | None = None
    messages: tuple[dict[str, Any], ...] | None = None
    active_runs: tuple[dict[str, Any], ...] = ()
    running_tools: tuple[dict[str, Any], ...] = ()
    background_tasks: tuple[dict[str, Any], ...] = ()
    approvals: tuple[dict[str, Any], ...] = ()
    version: Literal[1] = 1
    at_item_id: str | msgspec.UnsetType = msgspec.UNSET


class EventRecord(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Portable event projection shared by local and remote observers."""

    type: str
    timestamp: str
    data: dict[str, Any]
    run_id: str | None = None
    source_path: tuple[str, ...] = ()
    version: Literal[1] = 1
