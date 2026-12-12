"""Independent Python snapshots of task and inbox records."""

from copy import deepcopy
from dataclasses import asdict, is_dataclass
from typing import Any

import msgspec

_SCALARS = (str, int, float, bool, bytes, type(None))


class SnapshotStruct(msgspec.Struct):
    def to_dict(self) -> dict[str, Any]:
        """Detach nested values without JSON-coercing arbitrary tool results."""
        return {
            key: _snapshot(value) for key, value in msgspec.structs.asdict(self).items()
        }


def _snapshot(value: Any) -> Any:
    if type(value) in _SCALARS:
        return value
    if isinstance(value, SnapshotStruct):
        return value.to_dict()
    if type(value) is dict:
        return {_snapshot(key): _snapshot(item) for key, item in value.items()}
    if type(value) is list:
        return [_snapshot(item) for item in value]
    if type(value) is tuple:
        return tuple(_snapshot(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        # User-supplied dataclass results used to be expanded by asdict.
        return asdict(value)
    return deepcopy(value)
