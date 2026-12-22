"""Transport-neutral contracts shared by remote AgentService clients."""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, Literal, NoReturn, Protocol, runtime_checkable

from msgflux.runtime.approvals import ApprovalConflictError
from msgflux.runtime.compaction import CompactionResult
from msgflux.runtime.permissions import PermissionSet
from msgflux.runtime.service.contracts import ErrorResponse, ShutdownResponse
from msgflux.runtime.service.records import (
    AccountModelCatalog,
    AdmissionReceipt,
    AgentInspection,
    ApprovalReview,
    EventRecord,
    ModelAccounts,
    RunActivity,
    RunInspection,
    RunResult,
    RunSummary,
    RunToolCalls,
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
    ServiceThread,
    SnapshotRecord,
    ThreadReasoningEffort,
    ThreadStatus,
    ThreadSteerResult,
)
from msgflux.runtime.workspace.policy import WorkspacePolicy


class AgentServiceRemoteError(RuntimeError):
    """A transport or wire-protocol failure from a remote AgentService."""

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


class AgentServiceProtocolError(AgentServiceRemoteError):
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


def raise_remote_error(error: ErrorResponse, *, remote: RuntimeError) -> NoReturn:
    """Raise the public domain exception when the error code maps to one."""
    exception = _DOMAIN_ERRORS.get(error.code)
    if exception is not None:
        raise exception(error.message) from remote
    raise remote


@runtime_checkable
class AgentServiceWatcher(Protocol):
    """Portable snapshot and event observation stream."""

    @property
    def snapshot(self) -> SnapshotRecord: ...

    def __aiter__(self): ...

    async def __anext__(self) -> EventRecord: ...

    async def aclose(self) -> None: ...


@runtime_checkable
class AgentServiceRemoteClient(Protocol):
    """Transport-neutral async client contract used by remote facades."""

    async def aclose(self) -> None: ...

    async def health(self) -> Any: ...

    async def inspect_service(self) -> Any: ...

    async def shutdown(self, *, expected_instance_id: str) -> ShutdownResponse: ...

    async def workspace_policy(self, thread_id: str) -> WorkspacePolicy: ...

    async def update_workspace_policy(
        self,
        thread_id: str,
        *,
        permissions: PermissionSet | Literal["read-only", "full-access"] | None = None,
        approval_policy: Literal["on-request", "never"] | None = None,
        expected_revision: int | None = None,
    ) -> WorkspacePolicy: ...

    async def agents(self) -> tuple[str, ...]: ...

    async def inspect_agent(self, agent_id: str) -> AgentInspection: ...

    async def active_runs(self) -> tuple[AdmissionReceipt, ...]: ...

    async def threads(self) -> tuple[ServiceThread, ...]: ...

    async def thread_status(self, thread_id: str) -> ThreadStatus: ...

    async def thread_reasoning_effort(
        self, thread_id: str
    ) -> ThreadReasoningEffort: ...

    async def set_thread_reasoning_effort(
        self, thread_id: str, effort: str
    ) -> ThreadReasoningEffort: ...

    async def model_accounts(self) -> ModelAccounts: ...

    async def account_model_catalog(self, account_name: str) -> AccountModelCatalog: ...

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
    ) -> ServiceThread: ...

    async def snapshot(
        self, thread_id: str, *, limit: int | None = None, at_item_id: str | None = None
    ) -> SnapshotRecord: ...

    async def runs(self, thread_id: str) -> tuple[RunSummary, ...]: ...

    async def delete_thread(self, thread_id: str) -> None: ...

    async def compact(
        self, thread_id: str, *, run_id: str | None = None
    ) -> CompactionResult: ...

    async def thread_result(self, thread_id: str) -> RunResult: ...

    async def run_result(self, thread_id: str, run_id: str) -> RunResult: ...

    async def run_activity(self, thread_id: str, run_id: str) -> RunActivity: ...

    async def run_tool_calls(
        self, thread_id: str, run_id: str, *, limit: int | None = None
    ) -> RunToolCalls: ...

    async def inspect_run(self, thread_id: str, run_id: str) -> RunInspection: ...

    async def prompt(
        self,
        thread_id: str,
        prompt: str,
        *,
        request_id: str,
        run_id: str | None = None,
        account_name: str | None = None,
    ) -> AdmissionReceipt: ...

    async def receipt(
        self,
        thread_id: str,
        request_id: str,
        *,
        require_waitable: bool = False,
    ) -> AdmissionReceipt: ...

    async def interrupt(self, thread_id: str, run_id: str) -> bool: ...

    async def steer_thread(self, thread_id: str, content: str) -> ThreadSteerResult: ...

    async def steer(
        self, thread_id: str, run_id: str, content: str
    ) -> dict[str, Any]: ...

    async def resume_checkpoint(
        self, thread_id: str, run_id: str
    ) -> AdmissionReceipt: ...

    async def approval_reviews(
        self, thread_id: str, run_id: str
    ) -> tuple[ApprovalReview, ...]: ...

    async def decide_approval(
        self,
        thread_id: str,
        run_id: str,
        request_id: str,
        *,
        approved: bool,
        expected_revision: int,
        feedback: str | None = None,
    ) -> ApprovalReview: ...

    def watch(
        self, thread_id: str, *, limit: int | None = None
    ) -> AbstractAsyncContextManager[AgentServiceWatcher]: ...


__all__ = [
    "AgentServiceProtocolError",
    "AgentServiceRemoteClient",
    "AgentServiceRemoteError",
    "AgentServiceWatcher",
    "raise_remote_error",
]
