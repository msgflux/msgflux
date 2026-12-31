"""Serialization and application helpers for Inline workflow state and deltas."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import msgspec

from msgflux.core.update import Update, validate_path

__all__ = [
    "STATE_OVERRIDE_MODULE",
    "StoredDelta",
    "apply_delta",
    "check_parallel_conflicts",
    "decode_delta",
    "decode_state",
    "encode_delta",
    "encode_state",
    "normalize_delta",
    "snapshot_state",
    "states_equal",
]

STATE_OVERRIDE_MODULE = "__inline_state_override__"


class StoredDelta(msgspec.Struct, frozen=True, kw_only=True):
    """Serializable representation of one module result."""

    kind: str = "none"
    sets: dict[str, Any] = msgspec.field(default_factory=dict)
    deletes: tuple[str, ...] = ()
    value: Any = None


_STATE_ENCODER = msgspec.msgpack.Encoder()
_STATE_DECODER = msgspec.msgpack.Decoder(dict)
_DELTA_ENCODER = msgspec.msgpack.Encoder()
_DELTA_DECODER = msgspec.msgpack.Decoder(StoredDelta)


def _validate_state_mapping(state: Any) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        raise TypeError(f"`state` must be a mapping, got `{type(state).__name__}`")
    value = state if type(state) is dict else dict(state)
    if any(not isinstance(key, str) for key in value):
        raise TypeError("Workflow state keys must be strings")
    return value


def _validate_msgpack_tree(value: Any, path: str) -> None:
    if value is None or type(value) in (str, int, float, bool, bytes):
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings")
            _validate_msgpack_tree(item, f"{path}.{key}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _validate_msgpack_tree(item, f"{path}[{index}]")
        return
    raise TypeError(
        f"{path} has unsupported type `{type(value).__name__}`; workflow "
        "state and deltas accept only MessagePack-native mappings, lists, "
        "strings, numbers, booleans, bytes, and None"
    )


def snapshot_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """Return an isolated MessagePack copy of *state* for a module invocation."""
    return decode_state(encode_state(state))


def _values_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, Mapping):
        if len(left) != len(right) or set(left.keys()) != set(right.keys()):
            return False
        return all(_values_equal(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(
            _values_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, float) and math.isnan(left) and math.isnan(right):
        return True
    return left == right


def states_equal(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """Compare states while preserving Python types (for example bool != int)."""
    return _values_equal(dict(left), dict(right))


def encode_state(state: Mapping[str, Any]) -> bytes:
    """Serialize workflow state as MessagePack."""
    try:
        value = _validate_state_mapping(state)
        _validate_msgpack_tree(value, "state")
        return _STATE_ENCODER.encode(value)
    except (msgspec.EncodeError, TypeError, ValueError) as error:
        raise ValueError(
            f"Workflow state is not msgpack-serializable: {error}"
        ) from error


def decode_state(data: bytes) -> dict[str, Any]:
    """Deserialize workflow state from MessagePack."""
    try:
        value = _STATE_DECODER.decode(data)
        return _validate_state_mapping(value)
    except (msgspec.DecodeError, TypeError, ValueError) as error:
        raise ValueError(f"Stored workflow state is corrupted: {error}") from error


def normalize_delta(result: Any) -> StoredDelta:
    """Normalize a module result into a storable delta."""
    if result is None:
        return StoredDelta(kind="none")
    if isinstance(result, Update):
        return StoredDelta(
            kind="update",
            sets=dict(result.sets),
            deletes=tuple(result.deletes),
        )
    if isinstance(result, Mapping):
        value = dict(result)
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Dictionary delta keys must be strings")
        return StoredDelta(kind="dict", value=value)
    raise TypeError(
        "Module must return None, Update, or a mapping delta, "
        f"got `{type(result).__name__}`"
    )


def encode_delta(delta: StoredDelta) -> bytes:
    """Serialize a normalized delta with MessagePack."""
    try:
        if delta.kind == "update":
            for path, value in delta.sets.items():
                _validate_msgpack_tree(value, f"delta[{path!r}]")
        elif delta.kind == "dict":
            _validate_msgpack_tree(delta.value, "delta")
        elif delta.kind == "state":
            _validate_msgpack_tree(delta.value, "state_override")
        elif delta.kind != "none":
            raise ValueError(f"Unknown stored delta kind: {delta.kind!r}")
        return _DELTA_ENCODER.encode(delta)
    except (msgspec.EncodeError, TypeError, ValueError) as error:
        raise ValueError(
            f"Module delta is not msgpack-serializable: {error}"
        ) from error


def decode_delta(data: bytes) -> StoredDelta:
    """Deserialize a normalized delta from MessagePack."""
    try:
        delta = _DELTA_DECODER.decode(data)
    except (msgspec.DecodeError, TypeError, ValueError) as error:
        raise ValueError(f"Stored module delta is corrupted: {error}") from error
    if delta.kind not in {"none", "update", "dict", "state"}:
        raise ValueError(f"Unknown stored delta kind: {delta.kind!r}")
    return delta


def apply_delta(state: Mapping[str, Any], delta: StoredDelta) -> dict[str, Any]:
    """Apply one normalized delta using replace semantics."""
    if delta.kind == "none":
        return dict(state)
    if delta.kind == "dict":
        result = dict(state)
        result.update(delta.value)
        return result
    if delta.kind == "update":
        return Update(sets=delta.sets, deletes=delta.deletes).apply(state)
    raise ValueError(f"Unknown stored delta kind: {delta.kind!r}")


def _normalize_conflict_path(
    path: str, state: Mapping[str, Any]
) -> tuple[tuple[str, ...], bool]:
    parts = validate_path(path)
    normalized: list[str] = []
    container: Any = state
    leaf_is_list_index = False
    for position, part in enumerate(parts):
        is_last = position == len(parts) - 1
        if isinstance(container, list):
            try:
                list_index = int(part)
            except ValueError:
                normalized.append(part)
                container = None
            else:
                normalized.append(str(list_index))
                if is_last:
                    leaf_is_list_index = True
                if 0 <= list_index < len(container):
                    container = container[list_index]
                else:
                    container = None
        else:
            normalized.append(part)
            if isinstance(container, Mapping):
                container = container.get(part)
            else:
                container = None
    return tuple(normalized), leaf_is_list_index


def _delta_operations(
    delta: StoredDelta, state: Mapping[str, Any]
) -> list[tuple[tuple[str, ...], bool]]:
    if delta.kind in {"none", "state"}:
        return []
    if delta.kind == "dict":
        # Dict deltas replace whole top-level keys; a key containing dots is
        # still one literal segment, not a nested state path.
        return [((str(key),), False) for key in delta.value]
    if delta.kind == "update":
        operations: list[tuple[tuple[str, ...], bool]] = []
        for path in delta.sets:
            normalized, _ = _normalize_conflict_path(path, state)
            operations.append((normalized, False))
        for path in delta.deletes:
            normalized, list_index = _normalize_conflict_path(path, state)
            operations.append((normalized, list_index))
        return operations
    raise ValueError(f"Unknown stored delta kind: {delta.kind!r}")


def _paths_overlap(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    size = min(len(left), len(right))
    return left[:size] == right[:size]


def _list_delete_shift_conflict(
    deleted_path: tuple[str, ...], other_path: tuple[str, ...]
) -> bool:
    parent = deleted_path[:-1]
    return len(other_path) > len(parent) and other_path[: len(parent)] == parent


def check_parallel_conflicts(
    named_deltas: list[tuple[str, StoredDelta]],
    state: Mapping[str, Any],
) -> None:
    """Reject deltas from parallel modules that touch conflicting paths."""
    per_module = [
        (module_name, _delta_operations(delta, state))
        for module_name, delta in named_deltas
    ]
    for left_index, (left_name, left_ops) in enumerate(per_module):
        for right_name, right_ops in per_module[left_index + 1 :]:
            for left_path, left_list_delete in left_ops:
                for right_path, right_list_delete in right_ops:
                    conflict = _paths_overlap(left_path, right_path)
                    if not conflict and left_list_delete:
                        conflict = _list_delete_shift_conflict(left_path, right_path)
                    if not conflict and right_list_delete:
                        conflict = _list_delete_shift_conflict(right_path, left_path)
                    if conflict:
                        raise ValueError(
                            "Parallel update conflict between "
                            f"`{left_name}` and `{right_name}` at "
                            f"`{'.'.join(left_path)}` / "
                            f"`{'.'.join(right_path)}`"
                        )
