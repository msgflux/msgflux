"""Delta updates for module workflows."""

from typing import Any, Mapping

import msgspec

__all__ = ["Update"]


def validate_path(path: str) -> tuple[str, ...]:
    """Validate and split a dot-separated state path."""
    if not isinstance(path, str):
        raise TypeError(f"`path` must be a str, got `{type(path).__name__}`")
    if not path:
        raise ValueError("`path` must be a non-empty string")
    parts = tuple(path.split("."))
    if any(not part for part in parts):
        raise ValueError(f"Invalid state path: {path!r}")
    return parts


def _list_index(token: str, size: int) -> int:
    try:
        index = int(token)
    except ValueError:
        raise ValueError(f"Invalid list index in state path: {token!r}") from None
    if index < 0 or index >= size:
        raise IndexError(f"List index out of range in state path: {token!r}")
    return index


def _copy_container(value: Any) -> Any:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, list):
        return list(value)
    return {}


def _child_copy(value: Any, *, create: bool) -> Any:
    if isinstance(value, (dict, list)):
        return _copy_container(value)
    return {} if create else None


def _descend_mapping(container: dict[str, Any], token: str, *, create: bool) -> Any:
    if token in container:
        child = _child_copy(container[token], create=create)
    elif create:
        child = {}
    else:
        return None
    if child is None:
        return None
    container[token] = child
    return child


def _descend_sequence(container: list[Any], token: str, *, create: bool) -> Any:
    try:
        index = _list_index(token, len(container))
    except (IndexError, ValueError):
        if create:
            raise
        return None
    child = _child_copy(container[index], create=create)
    if child is None:
        return None
    container[index] = child
    return child


def _descend(container: Any, token: str, *, create: bool) -> Any:
    if isinstance(container, dict):
        return _descend_mapping(container, token, create=create)
    if isinstance(container, list):
        return _descend_sequence(container, token, create=create)
    if create:
        raise TypeError("Cannot traverse a non-container state value")
    return None


def _set_path(root: dict[str, Any], parts: tuple[str, ...], value: Any) -> None:
    container: Any = root
    for token in parts[:-1]:
        container = _descend(container, token, create=True)

    leaf = parts[-1]
    if isinstance(container, dict):
        container[leaf] = value
    elif isinstance(container, list):
        container[_list_index(leaf, len(container))] = value
    else:
        raise TypeError("Cannot replace a value inside a non-container state value")


def _delete_path(root: dict[str, Any], parts: tuple[str, ...]) -> None:
    container: Any = root
    for token in parts[:-1]:
        container = _descend(container, token, create=False)
        if container is None:
            return

    leaf = parts[-1]
    if isinstance(container, dict):
        container.pop(leaf, None)
    elif isinstance(container, list):
        try:
            index = _list_index(leaf, len(container))
        except (IndexError, ValueError):
            return
        container.pop(index)


class Update(msgspec.Struct, frozen=True):
    """A delta applied to workflow state with replace semantics.

    ``Update`` contains explicit path operations instead of deep-merging
    mappings. ``set(path, value)`` replaces the value at ``path`` and preserves
    sibling keys; ``delete(path)`` removes the value at ``path``. Values are
    replaced as a whole, never recursively merged.

    Examples:
        >>> update = Update().set("outputs.result", "done")
        >>> update.apply({"outputs": {"other": 1}})
        {'outputs': {'other': 1, 'result': 'done'}}
        >>> Update().delete("outputs.other").apply({"outputs": {"other": 1}})
        {'outputs': {}}
    """

    sets: dict[str, Any] = msgspec.field(default_factory=dict)
    deletes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for path in self.sets:
            validate_path(path)
        for path in self.deletes:
            validate_path(path)

    def set(self, path: str, value: Any) -> "Update":
        """Return a new update that replaces the value at ``path``."""
        validate_path(path)
        sets = dict(self.sets)
        sets[path] = value
        deletes = tuple(item for item in self.deletes if item != path)
        return Update(sets=sets, deletes=deletes)

    def delete(self, path: str) -> "Update":
        """Return a new update that removes the value at ``path``."""
        validate_path(path)
        sets = {key: value for key, value in self.sets.items() if key != path}
        deletes = tuple(item for item in self.deletes if item != path)
        return Update(sets=sets, deletes=(*deletes, path))

    def apply(self, state: Mapping[str, Any]) -> dict[str, Any]:
        """Return a new state with this update applied without mutating input."""
        if not isinstance(state, Mapping):
            raise TypeError(f"`state` must be a mapping, got `{type(state).__name__}`")
        result = dict(state)
        for path in self.deletes:
            _delete_path(result, validate_path(path))
        for path, value in self.sets.items():
            _set_path(result, validate_path(path), value)
        return result

    def __len__(self) -> int:
        return len(self.sets) + len(self.deletes)

    def __bool__(self) -> bool:
        return bool(self.sets or self.deletes)
