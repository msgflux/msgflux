"""Execution context propagated through msgFlux runtimes.

This module owns the shared ContextVars used by components that need execution
identity and inherited runtime configuration. The first durable features mainly
use `thread_id`, `run_id`, and `namespace`, but the extra fields are already
present so nested runtimes can propagate lineage consistently later.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Mapping
from uuid import uuid4

import msgspec

from msgflux.runtime.abort import AbortSignal
from msgflux.runtime.permissions import PermissionSet, intersect_permissions
from msgflux.runtime.workspace.policy import WorkspacePolicyState

if TYPE_CHECKING:
    from msgflux.runtime.workspace.api import AgentWorkspace

DEFAULT_NAMESPACE = "default_namespace"


class _HistoryOrigin(msgspec.Struct, frozen=True, kw_only=True):
    """Checkpoint source selected for one agent invocation."""

    namespace: str
    thread_id: str
    run_id: str
    source_run_id: str | None = None


_CURRENT_HISTORY_ORIGIN: contextvars.ContextVar[_HistoryOrigin | None] = (
    contextvars.ContextVar("msgflux_history_origin", default=None)
)

_INLINE_STATE_ENVELOPE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "msgflux_inline_state_envelope", default=False
)


@contextmanager
def inline_state_context():
    """Mark plain mappings as Inline state envelopes for built-in modules."""
    token = _INLINE_STATE_ENVELOPE.set(True)
    try:
        yield
    finally:
        _INLINE_STATE_ENVELOPE.reset(token)


def is_inline_state_context() -> bool:
    return _INLINE_STATE_ENVELOPE.get()


@contextmanager
def _history_origin_context(origin: _HistoryOrigin | None):
    origin_token = _CURRENT_HISTORY_ORIGIN.set(origin)
    try:
        yield
    finally:
        _CURRENT_HISTORY_ORIGIN.reset(origin_token)


def _get_history_origin() -> _HistoryOrigin | None:
    return _CURRENT_HISTORY_ORIGIN.get()


def new_thread_id() -> str:
    return f"thd_{uuid4().hex}"


def new_run_id() -> str:
    return f"run_{uuid4().hex}"


@dataclass(frozen=True)
class ExecutionScope:
    """Durable execution identity propagated through runtime components."""

    thread_id: str | None = None
    namespace: str = DEFAULT_NAMESPACE
    run_id: str | None = None
    parent_run_id: str | None = None
    root_run_id: str | None = None
    abort_signal: AbortSignal | None = None
    principal: str | None = None
    permissions: PermissionSet | None = None
    workspace: AgentWorkspace | None = None
    account_name: str | None = None

    def __post_init__(self) -> None:
        from msgflux.runtime.workspace.api import AgentWorkspace  # noqa: PLC0415

        if self.workspace is not None:
            if not isinstance(self.workspace, AgentWorkspace):
                raise TypeError(
                    "ExecutionScope.workspace must be AgentWorkspace or None"
                )
        if self.permissions is not None and not isinstance(
            self.permissions, PermissionSet
        ):
            raise TypeError(
                "ExecutionScope.permissions must be a PermissionSet or None"
            )
        if self.principal is not None and (
            not isinstance(self.principal, str) or not self.principal.strip()
        ):
            raise ValueError(
                "ExecutionScope.principal must be a non-empty string or None"
            )
        if self.account_name is not None and (
            not isinstance(self.account_name, str) or not self.account_name.strip()
        ):
            raise ValueError(
                "ExecutionScope.account_name must be a non-empty string or None"
            )

    def with_overrides(
        self,
        *,
        thread_id: str | None = None,
        namespace: str | None = None,
        run_id: str | None = None,
        parent_run_id: str | None = None,
        root_run_id: str | None = None,
        abort_signal: AbortSignal | None = None,
        principal: str | None = None,
        permissions: PermissionSet | None = None,
        workspace: AgentWorkspace | None = None,
        account_name: str | None = None,
    ) -> ExecutionScope:
        resolved_run_id = run_id if run_id is not None else self.run_id
        resolved_workspace = workspace if workspace is not None else self.workspace
        return ExecutionScope(
            thread_id=thread_id if thread_id is not None else self.thread_id,
            namespace=namespace if namespace is not None else self.namespace,
            run_id=resolved_run_id,
            parent_run_id=(
                parent_run_id if parent_run_id is not None else self.parent_run_id
            ),
            root_run_id=(
                root_run_id
                if root_run_id is not None
                else self.root_run_id or resolved_run_id
            ),
            abort_signal=(
                abort_signal if abort_signal is not None else self.abort_signal
            ),
            principal=principal if principal is not None else self.principal,
            permissions=permissions if permissions is not None else self.permissions,
            workspace=resolved_workspace,
            account_name=account_name
            if account_name is not None
            else self.account_name,
        )

    def to_dict(self) -> dict[str, str | None]:
        return {
            "thread_id": self.thread_id,
            "namespace": self.namespace,
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "root_run_id": self.root_run_id,
            "account_name": self.account_name,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExecutionScope:
        """Restore durable identity fields while accepting pre-account snapshots."""
        return cls(
            **{
                key: value[key]
                for key in (
                    "thread_id",
                    "namespace",
                    "run_id",
                    "parent_run_id",
                    "root_run_id",
                    "account_name",
                )
                if key in value
            }
        )


_CURRENT_SCOPE: contextvars.ContextVar[ExecutionScope | None] = contextvars.ContextVar(
    "msgflux_execution_scope",
    default=None,
)
_CURRENT_WORKSPACE_POLICY: contextvars.ContextVar[WorkspacePolicyState | None] = (
    contextvars.ContextVar("msgflux_workspace_policy", default=None)
)
_CURRENT_THREAD_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "msgflux_thread_id",
    default=None,
)
_CURRENT_NAMESPACE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "msgflux_namespace",
    default=DEFAULT_NAMESPACE,
)
_CURRENT_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "msgflux_run_id",
    default=None,
)
_CURRENT_PARENT_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "msgflux_parent_run_id",
    default=None,
)
_CURRENT_ROOT_RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "msgflux_root_run_id",
    default=None,
)
_CURRENT_CHECKPOINT_STORE: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "msgflux_checkpoint_store",
    default=None,
)
_CURRENT_TASK_STORE: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "msgflux_task_store",
    default=None,
)
_CURRENT_AGENT_INBOX: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "msgflux_agent_inbox",
    default=None,
)
_CURRENT_TASK_HANDLE: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "msgflux_task_handle",
    default=None,
)
_CURRENT_TASK_ACTIVITY_RECORDER: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "msgflux_task_activity_recorder",
    default=None,
)
_CURRENT_ABORT_SIGNAL: contextvars.ContextVar[AbortSignal | None] = (
    contextvars.ContextVar(
        "msgflux_abort_signal",
        default=None,
    )
)
_CURRENT_TOOL_CALL_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "msgflux_tool_call_id", default=None
)
_CURRENT_TOOL_CALL_MESSAGE_OFFSET: contextvars.ContextVar[int | None] = (
    contextvars.ContextVar("msgflux_tool_call_message_offset", default=None)
)


@contextmanager
def execution_context(  # noqa: C901
    *,
    scope: ExecutionScope | None = None,
    thread_id: str | None = None,
    namespace: str | None = None,
    run_id: str | None = None,
    parent_run_id: str | None = None,
    root_run_id: str | None = None,
    checkpoint_store: Any = None,
    task_store: Any = None,
    agent_inbox: Any = None,
    task_handle: Any = None,
    task_activity_recorder: Any = None,
    abort_signal: AbortSignal | None = None,
    tool_call_id: str | None = None,
    tool_call_message_offset: int | None = None,
    workspace_policy: WorkspacePolicyState | None = None,
):
    """Set execution identity for the enclosed scope.

    Resolution rules intentionally favor explicit inputs and otherwise inherit
    from the current context. Call boundaries that require durable identities
    should materialize missing thread/run ids explicitly.
    """
    if scope is not None and not isinstance(scope, ExecutionScope):
        raise TypeError(
            f"`scope` must be an ExecutionScope or None, given `{type(scope)}`"
        )

    current_scope = _get_execution_scope_ceiling()
    base_scope = scope or current_scope
    principal = base_scope.principal
    permissions = base_scope.permissions
    workspace = base_scope.workspace
    account_name = base_scope.account_name
    if _CURRENT_SCOPE.get() is not None:
        if account_name is not None and account_name != current_scope.account_name:
            raise ValueError("Nested execution cannot change its account")
        account_name = current_scope.account_name
        if workspace is not None and (
            current_scope.workspace is None
            or not workspace.shares_environment(current_scope.workspace)
        ):
            raise ValueError("Nested execution cannot replace its workspace driver")
        workspace = workspace or current_scope.workspace
        if principal is not None and principal != current_scope.principal:
            raise ValueError("Nested execution cannot change its principal")
        principal = current_scope.principal
        inherited = current_scope.permissions
        if inherited is None:
            inherited = (
                current_scope.workspace.permissions
                if current_scope.workspace is not None
                else PermissionSet()
            )
        permissions = intersect_permissions(
            inherited,
            permissions if permissions is not None else inherited,
            workspace_id=(workspace.workspace_id if workspace is not None else None),
        )
    elif permissions is None:
        permissions = (
            workspace.permissions if workspace is not None else PermissionSet()
        )

    current_thread_id = _CURRENT_THREAD_ID.get()
    resolved_thread_id = (
        thread_id
        if thread_id is not None
        else base_scope.thread_id or current_thread_id
    )
    current_namespace = _CURRENT_NAMESPACE.get()
    resolved_namespace = (
        namespace
        if namespace is not None
        else base_scope.namespace or current_namespace or DEFAULT_NAMESPACE
    )

    current_run_id = _CURRENT_RUN_ID.get()
    resolved_run_id = run_id if run_id is not None else base_scope.run_id
    if resolved_run_id is None:
        resolved_run_id = current_run_id

    current_parent_run_id = _CURRENT_PARENT_RUN_ID.get()
    resolved_parent_run_id = (
        parent_run_id
        if parent_run_id is not None
        else base_scope.parent_run_id or current_parent_run_id
    )

    current_root_run_id = _CURRENT_ROOT_RUN_ID.get()
    if root_run_id is not None:
        resolved_root_run_id = root_run_id
    elif base_scope.root_run_id is not None:
        resolved_root_run_id = base_scope.root_run_id
    elif current_root_run_id is not None:
        resolved_root_run_id = current_root_run_id
    else:
        resolved_root_run_id = resolved_run_id

    current_abort_signal = _CURRENT_ABORT_SIGNAL.get()
    resolved_abort_signal = (
        abort_signal
        if abort_signal is not None
        else base_scope.abort_signal or current_abort_signal
    )

    active_policy = _CURRENT_WORKSPACE_POLICY.get()
    if workspace_policy is not None:
        if not isinstance(workspace_policy, WorkspacePolicyState):
            raise TypeError("workspace_policy must be WorkspacePolicyState or None")
        if active_policy is not None and active_policy is not workspace_policy:
            raise ValueError("Nested execution cannot replace workspace policy")
        active_policy = workspace_policy
    elif active_policy is not None and workspace is not None:
        if active_policy.workspace is not None and not workspace.shares_environment(
            active_policy.workspace
        ):
            raise ValueError("Nested execution cannot replace the policy workspace")
    if active_policy is None and workspace is not None:
        permissions = workspace.effective_permissions(permissions)
    resolved_scope = ExecutionScope(
        thread_id=resolved_thread_id,
        namespace=resolved_namespace,
        run_id=resolved_run_id,
        parent_run_id=resolved_parent_run_id,
        root_run_id=resolved_root_run_id,
        abort_signal=resolved_abort_signal,
        principal=principal,
        permissions=permissions,
        workspace=workspace,
        account_name=account_name,
    )
    if (
        active_policy is not None
        and active_policy.current.thread_id != resolved_scope.thread_id
    ):
        raise ValueError("Workspace policy does not belong to this thread")
    current_checkpoint_store = _CURRENT_CHECKPOINT_STORE.get()
    resolved_checkpoint_store = (
        checkpoint_store if checkpoint_store is not None else current_checkpoint_store
    )
    current_task_store = _CURRENT_TASK_STORE.get()
    resolved_task_store = task_store if task_store is not None else current_task_store
    current_agent_inbox = _CURRENT_AGENT_INBOX.get()
    resolved_agent_inbox = (
        agent_inbox if agent_inbox is not None else current_agent_inbox
    )
    current_task_handle = _CURRENT_TASK_HANDLE.get()
    resolved_task_handle = (
        task_handle if task_handle is not None else current_task_handle
    )
    current_task_activity_recorder = _CURRENT_TASK_ACTIVITY_RECORDER.get()
    resolved_task_activity_recorder = (
        task_activity_recorder
        if task_activity_recorder is not None
        else current_task_activity_recorder
    )

    scope_token = _CURRENT_SCOPE.set(resolved_scope)
    policy_token = _CURRENT_WORKSPACE_POLICY.set(active_policy)
    thread_token = _CURRENT_THREAD_ID.set(resolved_scope.thread_id)
    namespace_token = _CURRENT_NAMESPACE.set(resolved_scope.namespace)
    run_token = _CURRENT_RUN_ID.set(resolved_scope.run_id)
    parent_run_token = _CURRENT_PARENT_RUN_ID.set(resolved_scope.parent_run_id)
    root_run_token = _CURRENT_ROOT_RUN_ID.set(resolved_scope.root_run_id)
    checkpoint_token = _CURRENT_CHECKPOINT_STORE.set(resolved_checkpoint_store)
    task_store_token = _CURRENT_TASK_STORE.set(resolved_task_store)
    inbox_token = _CURRENT_AGENT_INBOX.set(resolved_agent_inbox)
    task_handle_token = _CURRENT_TASK_HANDLE.set(resolved_task_handle)
    activity_token = _CURRENT_TASK_ACTIVITY_RECORDER.set(
        resolved_task_activity_recorder
    )
    abort_token = _CURRENT_ABORT_SIGNAL.set(resolved_abort_signal)
    tool_call_token = _CURRENT_TOOL_CALL_ID.set(
        tool_call_id if tool_call_id is not None else _CURRENT_TOOL_CALL_ID.get()
    )
    offset_token = _CURRENT_TOOL_CALL_MESSAGE_OFFSET.set(
        tool_call_message_offset
        if tool_call_message_offset is not None
        else _CURRENT_TOOL_CALL_MESSAGE_OFFSET.get()
    )
    try:
        yield get_execution_scope()
    finally:
        _CURRENT_SCOPE.reset(scope_token)
        _CURRENT_WORKSPACE_POLICY.reset(policy_token)
        _CURRENT_THREAD_ID.reset(thread_token)
        _CURRENT_NAMESPACE.reset(namespace_token)
        _CURRENT_RUN_ID.reset(run_token)
        _CURRENT_PARENT_RUN_ID.reset(parent_run_token)
        _CURRENT_ROOT_RUN_ID.reset(root_run_token)
        _CURRENT_CHECKPOINT_STORE.reset(checkpoint_token)
        _CURRENT_TASK_STORE.reset(task_store_token)
        _CURRENT_AGENT_INBOX.reset(inbox_token)
        _CURRENT_TASK_HANDLE.reset(task_handle_token)
        _CURRENT_TASK_ACTIVITY_RECORDER.reset(activity_token)
        _CURRENT_ABORT_SIGNAL.reset(abort_token)
        _CURRENT_TOOL_CALL_ID.reset(tool_call_token)
        _CURRENT_TOOL_CALL_MESSAGE_OFFSET.reset(offset_token)


@contextmanager
def thread_context(
    *,
    thread_id: str | None = None,
    namespace: str | None = None,
):
    """Compatibility helper for callers that only care about thread scope."""
    with execution_context(thread_id=thread_id, namespace=namespace):
        yield


def get_execution_scope() -> ExecutionScope:
    """Return the active execution scope."""
    scope = _CURRENT_SCOPE.get() or ExecutionScope()
    policy = _CURRENT_WORKSPACE_POLICY.get()
    if policy is not None:
        return replace(scope, permissions=policy.effective_permissions(scope))
    return scope


def _get_execution_scope_ceiling() -> ExecutionScope:
    """Return the immutable scope ceiling before live policy clipping.

    Trusted delegation code uses this to avoid converting a temporary runtime
    restriction into a permanent child ceiling.
    """
    return _CURRENT_SCOPE.get() or ExecutionScope()


def _get_abort_signal() -> AbortSignal | None:
    """Read the active cancellation signal without constructing a scope snapshot."""
    return _CURRENT_ABORT_SIGNAL.get()


def get_execution_context() -> Mapping[str, Any | None]:
    """Return the current execution context."""
    scope = get_execution_scope()
    return {
        "scope": scope,
        "thread_id": scope.thread_id,
        "namespace": scope.namespace,
        "run_id": scope.run_id,
        "parent_run_id": scope.parent_run_id,
        "root_run_id": scope.root_run_id,
        "checkpoint_store": _CURRENT_CHECKPOINT_STORE.get(),
        "task_store": _CURRENT_TASK_STORE.get(),
        "agent_inbox": _CURRENT_AGENT_INBOX.get(),
        "task_handle": _CURRENT_TASK_HANDLE.get(),
        "task_activity_recorder": _CURRENT_TASK_ACTIVITY_RECORDER.get(),
        "abort_signal": _get_abort_signal(),
        "tool_call_id": _CURRENT_TOOL_CALL_ID.get(),
        "tool_call_message_offset": _CURRENT_TOOL_CALL_MESSAGE_OFFSET.get(),
        "principal": scope.principal,
        "permissions": scope.permissions,
        "workspace": scope.workspace,
        "workspace_policy": _CURRENT_WORKSPACE_POLICY.get(),
    }


def get_thread_context() -> Mapping[str, str | None]:
    """Return the current thread-scoped context."""
    scope = get_execution_scope()
    return {
        "thread_id": scope.thread_id,
        "namespace": scope.namespace,
    }


def get_thread_id() -> str | None:
    """Return the active execution thread id."""
    return get_execution_scope().thread_id
