"""Durable runtime policy snapshots and their trusted live binding."""

from __future__ import annotations

from threading import RLock
from typing import Literal

import msgspec
from msgspec.structs import replace

from msgflux.runtime.permissions import (
    PermissionSet,
    ResourcePermission,
    intersect_permissions,
    normalize_permissions,
    normalize_resources,
)


class WorkspacePolicy(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Serializable, host-validated policy selected for one durable thread."""

    thread_id: str
    permissions: tuple[str, ...]
    resources: tuple[ResourcePermission, ...] = ()
    approval_policy: Literal["on-request", "never"] = "never"
    revision: int = 0
    updated_at: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.thread_id, str) or not self.thread_id.strip():
            raise ValueError("thread_id must be non-empty text")
        try:
            permissions = normalize_permissions(self.permissions)
            resources = normalize_resources(self.resources)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid workspace policy grants: {error}") from error
        msgspec.structs.force_setattr(self, "permissions", permissions)
        msgspec.structs.force_setattr(self, "resources", resources)
        if self.approval_policy not in ("on-request", "never"):
            raise ValueError("approval_policy must be 'on-request' or 'never'")
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("revision must be a non-negative integer")
        if self.updated_at is not None and (
            not isinstance(self.updated_at, str) or not self.updated_at.strip()
        ):
            raise ValueError("updated_at must be non-empty text or None")

    def permission_set(self) -> PermissionSet:
        """Return this snapshot's normalized grants as an immutable set."""
        return PermissionSet(frozenset(self.permissions), frozenset(self.resources))


class WorkspacePolicyState:
    """Trusted shared pointer to the current policy for one live thread.

    The service persists a proposed policy before replacing ``current``. Calls
    hold no stale permission snapshot: they ask this state for the current
    immutable value whenever execution scope is read.
    """

    def __init__(self, workspace, current: WorkspacePolicy) -> None:
        from msgflux.runtime.workspace.api import AgentWorkspace  # noqa: PLC0415

        if workspace is not None and not isinstance(workspace, AgentWorkspace):
            raise TypeError("workspace must be AgentWorkspace or None")
        if not isinstance(current, WorkspacePolicy):
            raise TypeError("current must be WorkspacePolicy")
        self.workspace = workspace
        self._current = current
        self._current_permissions = current.permission_set()
        self._lock = RLock()
        # One live policy normally serves one scope ceiling for many context
        # reads. Keep a tiny identity cache and publish a new policy atomically
        # when the host changes the policy revision.
        self._permission_cache: list[
            tuple[WorkspacePolicy, PermissionSet, object | None, PermissionSet]
        ] = []
        self._scope_cache: tuple[object, WorkspacePolicy, object] | None = None

    @property
    def current(self) -> WorkspacePolicy:
        with self._lock:
            return self._current

    @current.setter
    def current(self, policy: WorkspacePolicy) -> None:
        if not isinstance(policy, WorkspacePolicy):
            raise TypeError("current must be WorkspacePolicy")
        with self._lock:
            if policy.thread_id != self._current.thread_id:
                raise ValueError("Workspace policy cannot change thread identity")
            if policy.revision <= self._current.revision:
                raise ValueError("Workspace policy revision must increase")
            self._current = policy
            self._current_permissions = policy.permission_set()
            self._permission_cache.clear()
            self._scope_cache = None

    def _current_policy(self):
        with self._lock:
            return self._current, self._current_permissions

    def _validate_scope(self, scope, policy):
        if scope.thread_id != policy.thread_id:
            raise ValueError("Workspace policy does not belong to this thread")
        workspace = scope.workspace
        if self.workspace is not None:
            if workspace is None or not workspace.shares_environment(self.workspace):
                raise PermissionError("Execution is not bound to the policy workspace")
        elif workspace is not None:
            raise PermissionError(
                "Policy without a workspace cannot grant workspace access"
            )
        return workspace

    def _cached_permissions(self, policy, ceiling, workspace):
        with self._lock:
            for (
                cached_policy,
                cached_ceiling,
                cached_workspace,
                selected,
            ) in self._permission_cache:
                if cached_policy is not policy or cached_workspace is not workspace:
                    continue
                if cached_ceiling is ceiling or cached_ceiling == ceiling:
                    return selected
        return None

    def _store_permissions(self, policy, ceiling, workspace, selected):
        with self._lock:
            if self._current is not policy:
                return selected
            self._permission_cache.append((policy, ceiling, workspace, selected))
            if len(self._permission_cache) > 8:
                del self._permission_cache[:-8]
        return selected

    def _clip_permissions(self, requested, workspace, ceiling):
        if workspace is None:
            return intersect_permissions(ceiling, requested)
        # A workspace mode governs workspace filesystem/process authority.
        # Trusted host capabilities and exact resources for independent
        # services remain governed by the immutable per-call scope ceiling.
        workspace_grants = frozenset(
            grant
            for grant in ceiling.grants
            if grant.startswith(("filesystem.", "process."))
        )
        policy_grants = frozenset(
            grant
            for grant in requested.grants
            if grant.startswith(("filesystem.", "process."))
        )
        prefix = f"workspace:{workspace.workspace_id}:"
        workspace_resources = frozenset(
            resource
            for resource in ceiling.resources
            if resource.resource.startswith(prefix)
            and resource.action.startswith(("filesystem.", "process."))
        )
        policy_resources = frozenset(
            resource
            for resource in requested.resources
            if resource.resource.startswith(prefix)
            and resource.action.startswith(("filesystem.", "process."))
        )
        clipped = intersect_permissions(
            PermissionSet(workspace_grants, workspace_resources),
            PermissionSet(policy_grants, policy_resources),
            workspace_id=workspace.workspace_id,
        )
        independent_grants = ceiling.grants - workspace_grants
        independent_resources = frozenset(
            resource
            for resource in ceiling.resources
            if not resource.resource.startswith("workspace:")
        )
        selected = PermissionSet(
            independent_grants | clipped.grants,
            independent_resources | clipped.resources,
        )
        return workspace.effective_permissions(selected)

    def effective_permissions(self, scope) -> PermissionSet:
        """Clip a raw call ceiling against the latest policy and workspace."""
        policy, requested = self._current_policy()
        workspace = self._validate_scope(scope, policy)
        ceiling = scope.permissions
        if ceiling is None:
            ceiling = (
                workspace.permissions if workspace is not None else PermissionSet()
            )
        cached = self._cached_permissions(policy, ceiling, workspace)
        if cached is not None:
            return cached
        selected = self._clip_permissions(requested, workspace, ceiling)
        return self._store_permissions(policy, ceiling, workspace, selected)

    def effective_scope(self, scope):
        """Return the permission-clipped scope, cached for this live policy."""
        with self._lock:
            policy = self._current
            cached = self._scope_cache
            if cached is not None and cached[0] is scope and cached[1] is policy:
                return cached[2]
        selected = self.effective_permissions(scope)
        clipped = (
            scope
            if selected is scope.permissions or selected == scope.permissions
            else replace(scope, permissions=selected)
        )
        with self._lock:
            if self._current is policy:
                self._scope_cache = (scope, policy, clipped)
        return clipped


__all__ = ["WorkspacePolicy", "WorkspacePolicyState"]
