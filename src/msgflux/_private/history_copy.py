"""Copy mutable history snapshots without changing Python object semantics."""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from sys import getsizeof
from typing import Any
from weakref import ReferenceType, WeakKeyDictionary, ref

import msgspec

try:
    from msgspec_ext.json_guard import copy_flat as _copy_flat
except ImportError:
    _copy_flat = None

try:
    from msgspec_ext.json_guard import copy_plain_tree as _copy_tree
except ImportError:
    _copy_tree = None

try:
    from msgspec_ext.json_guard import same_plain_tree as _same_tree
except ImportError:
    _same_tree = None

try:
    from msgspec_ext.json_guard import is_plain_tree as _plain_tree
except ImportError:
    _plain_tree = None

try:
    from msgspec_ext.json_guard import string_identity_mask as _identity_mask
except ImportError:
    _identity_mask = None

try:
    from msgspec_ext.json_guard import json_size_cache as _json_size_cache
except ImportError:
    _json_size_cache = None


_NATIVE_TARGETS = 64
IDWindow = tuple[str, str | None]

_HISTORY_BATCH = 128
_MAX_TEXT_DIGESTS = 16
_REQUEST_HISTORY = ContextVar("msgflux_request_history", default=None)


@contextmanager
def request_history(messages):
    """Detached model calls inherit a weak reference, never the conversation."""
    token = _REQUEST_HISTORY.set(ref(messages) if messages is not None else None)
    del messages
    try:
        yield
    finally:
        _REQUEST_HISTORY.reset(token)


def request_size_cache():
    """Arm the next projection only after sizing a large uncompressed body."""
    if _json_size_cache is None:
        return None
    current = _REQUEST_HISTORY.get()
    messages = current() if current is not None else None
    if messages is None:
        return None
    prefix = messages._prefix
    if not prefix.exclusive or prefix.reasoning_chatml_through != len(
        messages._owned_items
    ):
        return None
    prefix.sized_upload = True
    return prefix.size_cache


class HistoryText(msgspec.Struct, frozen=True, weakref=True, eq=False):
    """A cache key with no strong references to the timeline or its strings."""

    table: ReferenceType
    inline_size: int | None = None

    def resolve(self):
        table = self.table()
        return table.get(self) if table is not None else None


class StreamFormat(msgspec.Struct):
    """Publish the format boundary and number of turn starts together."""

    counts: tuple[int, int] = (0, 0)

    @property
    def through(self) -> int:
        return self.counts[0]


class HistoryPrefix(msgspec.Struct):
    """One resumable digest while all occurrences remain privately owned."""

    exclusive: bool = True
    saved: tuple[int, Any] | None = None
    # Identity of a single private SQLite read, never a reference to its items.
    restore_token: object | None = None
    restored_counts: tuple[int, int] | None = None
    text: WeakKeyDictionary | None = None
    text_digests: dict[int, tuple[str, bytes]] | None = None
    sized_upload: bool = False
    size_cache: Any = None
    upload: Any = None
    simple_through: int | None = 0
    reasoning_through: int | None = 0
    chatml_through: int | None = 0
    reasoning_chatml_through: int | None = 0
    # First tool or visibility marker needing individual ChatML conversion.
    plain_end: int | None = None
    # Checked length and latest effort, including the absence of any update.
    effort: tuple[int, str | None] = (0, None)
    # Checked length and latest operation index, never a provider view or item.
    compaction: tuple[int, int | None] = (0, None)
    # No task context needs rendering before this position.
    task_context_through: int = 0
    # Item count and encoded array bytes, including brackets.
    context_size: tuple[int, int] = (0, 2)
    last_item_index: int | None = None
    # No tool calls remain open after this private prefix.
    tools_closed_through: int = 0
    # Only restored occurrences have a checked, unique ID prefix.
    unique_ids_through: int = 0
    # Prefix shared by value with the finalizer's detached conflict snapshot.
    stream_count: int = 0
    # Identity of the saved fingerprint whose IDs SQLite accepted on append.
    stream_verified: tuple[int, Any] | None = None
    # The stream clone can consume its verified IDs once on the next batch.
    stream_ids: set[str] | IDWindow | None = None
    # Exact size of a private timeline checked for repeated mutable containers.
    tree_size: int | None = None
    # Appends change the length and hydration replaces this owner. In-place
    # annotations also need to invalidate an in-flight snapshot of equal size.
    edits: int = 0

    def projection_sizes(self):
        if (
            self.sized_upload
            and self.size_cache is None
            and _json_size_cache is not None
        ):
            self.size_cache = _json_size_cache()
        return self.size_cache

    def drop_sizes(self):
        self.sized_upload = False
        self.size_cache = None
        self.upload = None

    def invalidate_item(self, index: int) -> None:
        """Drop only proofs covering an edited occurrence."""
        self.edits += 1
        if index < self.tools_closed_through:
            self.tools_closed_through = 0
        self.text_digests = None
        # Metadata on an appended response cannot affect the projected prefix.
        if index < (self.chatml_through or 0) or index < (
            self.reasoning_chatml_through or 0
        ):
            self.drop_sizes()
        if index < self.unique_ids_through:
            self.unique_ids_through = 0
        if self.last_item_index is not None and index <= self.last_item_index:
            self.last_item_index = None
        self._invalidate_context(index)
        self.stream_verified = None
        self.restore_token = None
        self.restored_counts = None
        self.stream_ids = None
        if self.tree_size is not None and index < self.tree_size:
            self.tree_size = None
        if index < self.stream_count:
            self.stream_count = 0
        if self.saved is not None and index < self.saved[0]:
            self.saved = None

    def _invalidate_context(self, index: int) -> None:
        if index < self.effort[0]:
            self.effort = (0, None)
        if index < self.task_context_through:
            self.task_context_through = 0
        if index < self.context_size[0]:
            self.context_size = (0, 2)
        if index < self.compaction[0]:
            self.compaction = (0, None)

    def expose(self) -> None:
        # A reference can be retained across arbitrarily many checkpoints.
        self.exclusive = False
        self.tools_closed_through = 0
        self.unique_ids_through = 0
        self.last_item_index = None
        self.stream_verified = None
        self.restore_token = None
        self.restored_counts = None
        self.stream_ids = None
        self.saved = None
        self.stream_count = 0
        self.tree_size = None
        self.text = None
        self.text_digests = None
        self.drop_sizes()
        self.simple_through = None
        self.reasoning_through = None
        self.chatml_through = None
        self.reasoning_chatml_through = None
        self.effort = (0, None)
        self.compaction = (0, None)
        self.context_size = (0, 2)
        self.task_context_through = 0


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


def same_history_copy(source: Any, copied: Any) -> bool:
    """Prove a native copy kept every immutable leaf without hashing text again.

    Normalization can rewrite items. Plain equality also conflates bool and int,
    or differently signed zeroes. Reject opaque values without invoking hooks.
    """
    if _same_tree is not None:
        return _same_tree(source, copied)
    try:
        return _same_history_copy(source, copied)
    except RecursionError:
        return False


def _same_history_copy(source: Any, copied: Any) -> bool:
    kind = type(source)
    if kind is not type(copied):
        return False
    if kind is not list and kind is not dict:
        return source is copied and _history_scalar(source)
    if len(source) != len(copied):
        return False
    if kind is dict:
        for (key, a), (other_key, b) in zip(source.items(), copied.items()):
            if type(key) is not str or type(other_key) is not str or key != other_key:
                return False
            if a is b and type(a) is str:
                continue
            if not _same_history_copy(a, b):
                return False
        return True
    return all(_same_history_copy(a, b) for a, b in zip(source, copied))


def _is_history_tree(value: Any, seen: set[int] | None) -> bool:
    """Require exact containers and reject repeated mutable references.

    Unlike store JSON validation, a snapshot must preserve Python aliases,
    arbitrary integers, non-finite floats and bytes without conversion.
    """
    # Only the root can prove uniqueness across sibling subtrees.
    if seen is None:
        result = _plain_tree(value) if _plain_tree is not None else None
        if result is not None:
            return result
        seen = set()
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


def copy_history_tree(
    value: list | dict, *, timeline: HistoryPrefix | None = None
) -> list | dict | None:
    """Return a detached tree, or decline without invoking user copy hooks."""
    private = timeline is not None and timeline.exclusive and type(value) is list
    if private and timeline.tree_size == len(value):
        return msgspec.to_builtins(value, builtin_types=(bytes,))
    if _copy_tree is not None and (type(value) is list or type(value) is dict):
        copied = _copy_tree(value)
        if copied is not None:
            if private:
                timeline.tree_size = len(value)
            return copied
    try:
        size = len(value) if private else None
        if (private and timeline.tree_size == size) or _is_history_tree(value, None):
            copied = msgspec.to_builtins(value, builtin_types=(bytes,))
            if private and timeline.exclusive:
                timeline.tree_size = size
            return copied
    except RecursionError:
        pass
    return None


def copy_history_mapping(
    item: Mapping[str, Any], *, owner: HistoryPrefix | None = None
) -> dict[str, Any]:
    """Detach a flat item directly, preserving dict conversion for other mappings."""
    if type(item) is dict and _copy_flat is not None:
        flat = _copy_flat(item)
        if flat is not None:
            return flat
        # Keep the original shallow root before traversing aliases or cycles.
        return _copy_nested_history(item.copy(), owner=owner, timeline=None)
    return copy_history(dict(item), owner=owner)


def copy_history(
    value: Any,
    *,
    owner: HistoryPrefix | None = None,
    timeline: HistoryPrefix | None = None,
) -> Any:
    """Copy ordinary history containers in C without a serialization buffer."""
    if type(value) is not list and type(value) is not dict:
        return value if _history_scalar(value) else deepcopy(value)
    # Timeline copies still need the ownership proof maintained below.
    if timeline is None and _copy_flat is not None:
        flat = _copy_flat(value)
        if flat is not None:
            return flat
    return _copy_nested_history(value, owner=owner, timeline=timeline)


def _copy_nested_history(value, *, owner, timeline):
    copied = copy_history_tree(value, timeline=timeline)
    if copied is not None:
        return copied
    if owner is not None:
        # User-defined copy hooks can return containers the caller still owns.
        owner.expose()
    return deepcopy(value)


def _find_text(value, wanted, found):
    # Only descend into plain owned containers. Avoid user-defined hooks.
    if type(value) is dict:
        children = value.values()
    elif type(value) is list:
        children = value
    elif type(value) is str:
        children = (value,)
    else:
        return
    for child in children:
        if type(child) is str:
            if id(child) in wanted:
                found[id(child)] = child
        else:
            _find_text(child, wanted, found)


def _scan_text(items, wanted):
    found = {}
    targets = ()
    if (
        _identity_mask is not None
        and type(items) is list
        and len(wanted) <= _NATIVE_TARGETS
    ):
        targets = tuple(wanted.values())
    for start in range(0, len(items), _HISTORY_BATCH):
        batch = items[start : start + _HISTORY_BATCH]
        mask = _identity_mask(batch, targets) if targets else None
        if mask is None:
            for item in batch:
                _find_text(item, wanted, found)
                if len(found) == len(wanted):
                    return found
        else:
            for index, text in enumerate(targets):
                if mask & (1 << index):
                    found[id(text)] = text
            if len(found) == len(wanted):
                return found
        if len(batch) == _HISTORY_BATCH:
            yield
    return found


def remember_history_text(parts, *, inline_budget=0):
    """Keep one bounded tuple of strings already owned by the active timeline."""
    current = _REQUEST_HISTORY.get()
    messages = current() if current is not None else None
    if messages is None or not messages._prefix.exclusive:
        return None
    owner = messages._prefix
    wanted = {id(part): part for part in parts if type(part) is str}
    if not wanted:
        return None
    try:
        found = yield from _scan_text(messages._owned_items, wanted)
    except (RecursionError, RuntimeError):
        return None
    if not found or owner is not messages._prefix or not owner.exclusive:
        return None
    # IDs only index live objects. Verification always compares the objects.
    inline_size = None
    if inline_budget and len(found) == len(wanted):
        # Keep inline metadata only alongside fully owned strings. The table
        # remains weakly linked to both the conversation and cache entry.
        size = sum(getsizeof(part) for part in parts if type(part) is bytes)
        if size <= inline_budget:
            inline_size = size
    slots = (
        parts
        if inline_size is not None
        else tuple(found.get(id(part)) for part in parts)
    )
    # Neither side can prolong the other's lifetime. Exposure drops the table,
    # and cache eviction drops its weak key, releasing the tuple even at idle.
    table = WeakKeyDictionary()
    key = HistoryText(ref(table), inline_size)
    table[key] = slots
    owner.text = table
    return key


def history_text_digests(parts: list[str], compute) -> dict[int, bytes]:
    """Borrow immutable content only from the current private conversation."""
    current = _REQUEST_HISTORY.get()
    messages = current() if current is not None else None
    owner = messages._prefix if messages is not None else None
    entries = owner.text_digests if owner is not None and owner.exclusive else None
    results = {}
    pending = {}
    for text in parts:
        key = id(text)
        if key in results:
            continue
        entry = entries.get(key) if entries else None
        if entry is not None and entry[0] is text:
            results[key] = entry[1]
        else:
            results[key] = compute(text)
            pending[key] = text

    if pending and owner is not None and owner.exclusive:
        _remember_digests(messages, owner, pending, results)
    return results


def _remember_digests(messages, owner, pending, results):
    # Check membership once per request. System prompts and projected strings
    # that are not already owned by the timeline must not be retained.
    for item in messages._owned_items:
        if owner is not messages._prefix or not owner.exclusive:
            break
        if (
            owner.text_digests is not None
            and len(owner.text_digests) >= _MAX_TEXT_DIGESTS
        ):
            break
        if type(item) is not dict:
            continue
        text = item.get("content")
        key = id(text)
        if type(text) is str and pending.get(key) is text:
            if owner.text_digests is None:
                owner.text_digests = {}
            owner.text_digests[key] = (text, results[key])
            del pending[key]
            if not pending:
                break
