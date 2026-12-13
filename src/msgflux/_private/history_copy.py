"""Copy mutable history snapshots without changing Python object semantics."""

from copy import deepcopy
from typing import Any

import msgspec


class HistoryPrefix(msgspec.Struct):
    """One resumable digest while all occurrences remain privately owned."""

    exclusive: bool = True
    saved: tuple[int, Any] | None = None

    def expose(self) -> None:
        # A reference can be retained across arbitrarily many checkpoints.
        self.exclusive = False
        self.saved = None


def _history_scalar(value: Any) -> bool:
    kind = type(value)
    return (
        kind is str
        or value is None
        or kind is int
        or kind is float
        or kind is bool
        or kind is bytes
    )


def _is_history_tree(value: Any, seen: set[int]) -> bool:
    """Require exact containers and reject repeated mutable references.

    Unlike store JSON validation, a snapshot must preserve Python aliases,
    arbitrary integers, non-finite floats and bytes without conversion.
    """
    kind = type(value)
    if kind is not list and kind is not dict:
        return _history_scalar(value)
    identity = id(value)
    if identity in seen:
        return False
    seen.add(identity)
    if kind is dict:
        for key, child in value.items():
            if type(key) is not str or (
                type(child) is not str and not _is_history_tree(child, seen)
            ):
                return False
    else:
        for child in value:
            if not _is_history_tree(child, seen):
                return False
    return True


def copy_history(value: Any, *, owner: HistoryPrefix | None = None) -> Any:
    """Copy ordinary history containers in C without a serialization buffer."""
    if type(value) is not list and type(value) is not dict:
        return value if _history_scalar(value) else deepcopy(value)
    try:
        if _is_history_tree(value, set()):
            return msgspec.to_builtins(value, builtin_types=(bytes,))
    except RecursionError:
        pass
    if owner is not None:
        # User-defined copy hooks can return containers the caller still owns.
        owner.expose()
    return deepcopy(value)
