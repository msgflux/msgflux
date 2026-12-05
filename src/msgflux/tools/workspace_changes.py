"""Shared execution contract for provider-neutral workspace mutation tools."""

from abc import ABC, abstractmethod
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass

from msgflux.runtime.workspace.api import AgentWorkspace, resolve_workspace
from msgflux.runtime.workspace.changes import PreparedFileChange

_PREPARED_CHANGE = ContextVar("msgflux_prepared_workspace_change", default=None)


@dataclass
class WorkspaceChangeExecution:
    tool: "WorkspaceChangeTool"
    prepared: PreparedFileChange | None
    applied: dict[str, str] | None = None


def applied_workspace_change():
    execution = _PREPARED_CHANGE.get()
    return execution.applied if execution is not None else None


class WorkspaceChangeTool(ABC):
    """Prepare without effects; execute the exact proposal approved by the host."""

    def __init__(self):
        self.tool_config = deepcopy(self.tool_config)

    @abstractmethod
    def prepare_workspace_change(
        self, arguments, workspace: AgentWorkspace
    ) -> PreparedFileChange:
        """Return a read-only preview using only authorized workspace operations."""

    def _apply(self, arguments, workspace):
        workspace = resolve_workspace(workspace)
        execution = _PREPARED_CHANGE.get()
        if execution is not None and execution.tool is not self:
            execution = None
        change = execution.prepared if execution is not None else None
        if change is None:
            change = self.prepare_workspace_change(arguments, workspace)
        workspace.editor.apply(change)
        if execution is not None:
            execution.applied = {
                "path": change.path,
                "operation": change.operation,
                "diff": change.diff,
            }
        return {"status": "completed"}


def workspace_change_tool(definition):
    impl = getattr(definition.executor, "impl", None)
    return impl if isinstance(impl, WorkspaceChangeTool) else None


@contextmanager
def workspace_change_execution(impl, change):
    execution = WorkspaceChangeExecution(impl, change) if impl is not None else None
    token = _PREPARED_CHANGE.set(execution)
    try:
        yield execution
    finally:
        _PREPARED_CHANGE.reset(token)
