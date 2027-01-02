"""Durable execution-local state shared by Agent extensions."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from typing import Any, Iterator, Mapping

import msgspec

from msgflux._private.history_copy import copy_history

_CURRENT_AGENT_RUN: ContextVar[AgentRun | None] = ContextVar(
    "msgflux_agent_run", default=None
)


class AgentRun(msgspec.Struct, eq=False):
    """Mutable in-memory view of one durable Agent run.

    The run identity remains the caller's execution scope. Branch and budget
    changes are persisted as extension-neutral metadata and do not create a new
    thread, run, or budget.
    """

    namespace: str | None = None
    thread_id: str | None = None
    run_id: str | None = None
    parent_run_id: str | None = None
    root_run_id: str | None = None
    revision: int = 0
    branch_id: str = "root"
    head_item_id: str | None = None
    budgets: dict[str, Any] = msgspec.field(default_factory=dict)
    extension_state: dict[str, Any] = msgspec.field(default_factory=dict)
    # Run-local append validation token. It is intentionally not durable state,
    # not an extension and never part of semantic run equality or its repr.
    _checkpoint_tracker: Any = None
    _command_receipt_lock: RLock = msgspec.field(default_factory=RLock)

    __hash__ = None

    def _public_fields(self):
        return (
            self.namespace,
            self.thread_id,
            self.run_id,
            self.parent_run_id,
            self.root_run_id,
            self.revision,
            self.branch_id,
            self.head_item_id,
            self.budgets,
            self.extension_state,
        )

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is AgentRun and self._public_fields() == other._public_fields()
        )

    def __repr__(self) -> str:
        return (
            f"AgentRun(namespace={self.namespace!r}, thread_id={self.thread_id!r}, "
            f"run_id={self.run_id!r}, parent_run_id={self.parent_run_id!r}, "
            f"root_run_id={self.root_run_id!r}, revision={self.revision!r}, "
            f"branch_id={self.branch_id!r}, head_item_id={self.head_item_id!r}, "
            f"budgets={self.budgets!r}, extension_state={self.extension_state!r})"
        )

    def __post_init__(self) -> None:
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 0
        ):
            raise ValueError("`revision` must be non-negative")
        if not self.branch_id or not isinstance(self.branch_id, str):
            raise ValueError("`branch_id` must be a non-empty string")
        if not isinstance(self.budgets, Mapping) or not isinstance(
            self.extension_state, Mapping
        ):
            raise ValueError("AgentRun budgets and extensions must be mappings")
        self.budgets = copy_history(dict(self.budgets))
        self.extension_state = copy_history(dict(self.extension_state))

    @property
    def extensions(self) -> dict[str, Any]:
        return self.extension_state

    def get_extension(self, name: str, default: Any = None) -> Any:
        return self.extension_state.get(name, default)

    def set_extension(self, name: str, value: Any) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError("Extension names must be non-empty strings")
        self.extension_state[name] = copy_history(value)

    def durable_state(self) -> dict[str, Any]:
        """Return a JSON/msgpack-friendly snapshot for checkpoint state."""
        return {
            "schema_version": 1,
            "namespace": self.namespace,
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "parent_run_id": self.parent_run_id,
            "root_run_id": self.root_run_id,
            "revision": self.revision,
            "branch_id": self.branch_id,
            "head_item_id": self.head_item_id,
            "budgets": copy_history(self.budgets),
            "extensions": copy_history(self.extension_state),
        }

    @classmethod
    def from_durable_state(
        cls,
        state: Mapping[str, Any] | None,
        *,
        namespace: str | None = None,
        thread_id: str | None = None,
        run_id: str | None = None,
    ) -> AgentRun:
        if not isinstance(state, Mapping):
            return cls(namespace=namespace, thread_id=thread_id, run_id=run_id)
        schema_version = state.get("schema_version", 1)
        if (
            isinstance(schema_version, bool)
            or not isinstance(schema_version, int)
            or schema_version != 1
        ):
            raise ValueError(f"Unsupported AgentRun schema version `{schema_version}`")
        return cls(
            namespace=state.get("namespace", namespace),
            thread_id=state.get("thread_id", thread_id),
            run_id=state.get("run_id", run_id),
            parent_run_id=state.get("parent_run_id"),
            root_run_id=state.get("root_run_id"),
            revision=state.get("revision", 0),
            branch_id=state.get("branch_id", "root"),
            head_item_id=state.get("head_item_id"),
            budgets=state.get("budgets", {}),
            extension_state=state.get("extensions", {}),
        )


def get_agent_run() -> AgentRun | None:
    return _CURRENT_AGENT_RUN.get()


def get_current_agent_run() -> AgentRun | None:
    """Compatibility alias for extensions that need the active run."""
    return get_agent_run()


@contextmanager
def agent_run_context(run: AgentRun) -> Iterator[AgentRun]:
    if not isinstance(run, AgentRun):
        raise TypeError("`run` must be an AgentRun")
    token = _CURRENT_AGENT_RUN.set(run)
    try:
        yield run
    finally:
        _CURRENT_AGENT_RUN.reset(token)


__all__ = ["AgentRun", "agent_run_context", "get_agent_run", "get_current_agent_run"]
