"""ChatMessages — container for chat history with serialization support."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import islice
from threading import RLock
from typing import TYPE_CHECKING, Any, Iterable, Iterator, List, Literal

from msgflux._private.chat_items import legacy_item_id, new_item_id
from msgflux._private.history_copy import (
    HistoryPrefix,
    IDWindow,
    StreamFormat,
    _history_scalar,
    copy_history,
    copy_history_mapping,
    copy_history_tree,
    same_history_copy,
)
from msgflux.core.examples import Example
from msgflux.data.types import Audio, File, Image, MediaType, Video
from msgflux.models._chatml_prefix import project_parts
from msgflux.models.reasoning import _can_stream_replay, _ignores_chat_reasoning
from msgflux.models.tool_transport import history_adapter, pending_tool_calls
from msgflux.runtime.context import (
    _CURRENT_NAMESPACE,
    _CURRENT_THREAD_ID,
    get_thread_context,
    thread_context,
)
from msgflux.runtime.context_scopes import pack_context_anchors, unpack_context_anchors
from msgflux.utils.msgspec import msgspec_dumps
from msgflux.utils.time import utc_now_isoformat

try:
    from msgspec_ext.json_guard import unique_strings as _unique_strings
except ImportError:
    _unique_strings = None

try:
    from msgspec_ext.json_guard import project_map_prefix as _project_map_prefix
except ImportError:
    _project_map_prefix = None

try:
    from msgspec_ext.json_guard import project_chatml as _project_chatml
except ImportError:
    _project_chatml = None

try:
    from msgspec_ext.json_guard import chatml_json_parts as _chatml_json_parts
except ImportError:
    _chatml_json_parts = None


def _native_project_chatml(records, cache, include_commentary, include_message_ids):
    if _project_chatml is None:
        return None
    try:
        if include_commentary or include_message_ids:
            return _project_chatml(
                records, cache, include_commentary, include_message_ids
            )
        return (
            _project_chatml(records)
            if cache is None
            else _project_chatml(records, cache)
        )
    except TypeError:
        # Older msgspec-ext releases only accept the original two arguments.
        return None


def _native_chatml_json_parts(
    records, minimum, cache, include_commentary, include_message_ids
):
    if _chatml_json_parts is None:
        return None
    try:
        if include_commentary or include_message_ids:
            return _chatml_json_parts(
                records, minimum, cache, include_commentary, include_message_ids
            )
        return (
            _chatml_json_parts(records, minimum)
            if cache is None
            else _chatml_json_parts(records, minimum, cache)
        )
    except TypeError:
        return None


if TYPE_CHECKING:
    from msgflux.models.reasoning import ReasoningCodec


_MIN_NATIVE_CHATML_ITEMS = 64
_MIN_NATIVE_RESPONSES_ITEMS = 8
# Rules select fields in wire order, exclude keys requiring Python handling,
# and require nonempty strings where Python would apply a default.
_RESPONSES_FIELDS = {
    "message": (("type", "role", "content"), (), ()),
    "turn": ((), (), ()),
    "reasoning": ((), ("provider_state",), ()),
    "function_call": (
        ("type", "call_id", "name", "arguments"),
        ("id", "status"),
        ("call_id", "arguments"),
    ),
    "function_call_output": (
        ("type", "call_id", "output"),
        ("id", "status"),
        (),
    ),
}
_RESPONSES_WITHOUT_UPDATES = {**_RESPONSES_FIELDS, "model_configuration": ((), (), ())}


_LEGACY_REASONING_FIELDS = frozenset(
    {"reasoning_content", "reasoning_text", "think", "content"}
)
_PASSTHROUGH_ITEMS = frozenset(
    {
        "turn",
        "message",
        "function_call",
        "function_call_output",
        "tool_search_call",
        "tool_search_output",
    }
)


def _ids_in_window(items, window: IDWindow) -> bool:
    lower, upper = window
    for item in items:
        key = item.get("item_id")
        if key is not None and (
            type(key) is not str or key <= lower or (upper is not None and key >= upper)
        ):
            return False
    return True


def _history_for_read(messages):
    """Borrow for synchronous, non-retaining reads by built-in code only."""
    return messages._owned_items if type(messages) is ChatMessages else messages


def _pending_tool_calls(messages):
    """Borrow pending rows only for synchronous, non-retaining internal reads."""
    if type(messages) is ChatMessages:
        with messages._runtime_lock:
            return pending_tool_calls(messages._owned_items, _prefix=messages._prefix)
    return pending_tool_calls(messages)


class ChatMessages:
    """Provider-neutral interaction timeline with serialization support.

    The class behaves like a mutable list of normalized chat items while also
    carrying thread identity and state serialization helpers used by durable
    agents. Turn lifecycle records live in the timeline; they are not mirrored
    in a separate state structure.
    """

    def __init__(
        self,
        items: Iterable[Mapping[str, Any]] | None = None,
        *,
        thread_id: str | None = None,
        namespace: str | None = None,
    ):
        self._prefix = HistoryPrefix()
        self._owned_items: List[dict[str, Any]] = []
        self._runtime_lock = RLock()
        self._stream_owner: str | None = None
        self._stream_baseline: dict | None = None
        self._shared_count = 0
        self.metadata: dict[str, Any] = {}
        self.thread_id: str | None = (
            thread_id if thread_id is not None else _CURRENT_THREAD_ID.get()
        )
        self.namespace: str | None = (
            namespace if namespace is not None else _CURRENT_NAMESPACE.get()
        )
        if items is not None:
            self.extend(items)

    @property
    def _items(self) -> List[dict[str, Any]]:
        """Mutable access, including legacy internal callers and scope changes."""
        with self._runtime_lock:
            self._detach_stream_baseline()
            self._prefix.expose()
            return self._owned_items

    @_items.setter
    def _items(self, items: List[dict[str, Any]]) -> None:
        with self._runtime_lock:
            self._detach_stream_baseline()
            self._prefix.expose()
            self._owned_items = items

    def __len__(self) -> int:
        return len(self._owned_items)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._items)

    def __getitem__(self, index):
        # The appended suffix is already private. Detaching the prefix later
        # keeps any suffix references a hook retained at settlement valid.
        if self._shared_count and type(index) is int:
            with self._runtime_lock:
                position = index if index >= 0 else len(self._owned_items) + index
                if (
                    self._shared_count <= position < len(self._owned_items)
                    and self._stream_baseline is None
                ):
                    self._prefix.expose()
                    return self._owned_items[index]
        return self._items[index]

    def __setitem__(self, index, item: Mapping[str, Any]) -> None:
        if not isinstance(item, Mapping):
            raise TypeError(f"`item` must be Mapping, given `{type(item)}`")
        normalized_items = self._normalize_item(item)
        if not normalized_items:
            raise ValueError("`item` generated an empty normalized representation")
        existing_ids = self._item_id_set(exclude_index=index)
        self._assign_item_ids(normalized_items, existing_ids=existing_ids)
        if len(normalized_items) == 1:
            self._items[index] = normalized_items[0]
        else:
            self._items[index : index + 1] = normalized_items

    def __bool__(self) -> bool:
        return bool(self._owned_items)

    def __repr__(self) -> str:
        preview = self._owned_items[-3:]
        return (
            "ChatMessages("
            f"size={len(self._owned_items)}, "
            f"turns={self._turn_count()}, "
            f"thread_id={self.thread_id!r}, "
            f"namespace={self.namespace!r}, "
            f"preview={preview})"
        )

    def append(self, item: Mapping[str, Any]) -> None:
        if not isinstance(item, Mapping):
            raise TypeError(f"`item` must be Mapping, given `{type(item)}`")
        normalized = self._normalize_item(item)
        self._assign_item_ids(normalized)
        self._extend_normalized(normalized)

    def _extend_normalized(self, normalized: list[dict[str, Any]]) -> None:
        owner = self._prefix
        size = len(self._owned_items)
        self._owned_items.extend(normalized)
        if owner.sized_upload and any(
            self._is_compaction_operation(item) for item in normalized
        ):
            owner.drop_sizes()
        # copy_history detached the input or exposed the owner on fallback.
        # Native tool output normalization never shares a mutable value between
        # fields, so appending it preserves a verified private tree.
        if (
            owner.tree_size == size
            and owner.exclusive
            and type(self) is ChatMessages
            and len(normalized) == 1
            and getattr(self._normalize_item, "__func__", None)
            is ChatMessages._native_normalize
            and getattr(self._normalize_detached_item, "__func__", None)
            is ChatMessages._native_detached
            and getattr(self._assign_item_ids, "__func__", None)
            is ChatMessages._native_assign_ids
            and normalized[0].get("type") == "function_call_output"
        ):
            owner.tree_size = size + 1

    def insert(self, index: int, item: Mapping[str, Any]) -> None:
        if not isinstance(item, Mapping):
            raise TypeError(f"`item` must be Mapping, given `{type(item)}`")
        normalized_items = self._normalize_item(item)
        self._assign_item_ids(normalized_items)
        self._items[index:index] = normalized_items

    def insert_before_active_turn(self, item: Mapping[str, Any]) -> None:
        if not isinstance(item, Mapping):
            raise TypeError(f"`item` must be Mapping, given `{type(item)}`")
        active_turn = self.get_active_turn()
        if active_turn is None:
            self.append(item)
            return

        normalized_items = self._normalize_item(item)
        self._assign_item_ids(normalized_items)
        start_item_index = active_turn.get("start_item_index")
        if not isinstance(start_item_index, int):
            self.append(item)
            return

        self._items[start_item_index:start_item_index] = normalized_items

    def extend(self, items: Iterable[Mapping[str, Any]]) -> None:
        if isinstance(items, ChatMessages):
            items = items._owned_items
        # Only plain sequences use the single-snapshot fast path. Arbitrary
        # iterators may mutate the timeline or existing item ids between items;
        # rescanning per item there preserves baseline collision and partial
        # failure semantics without eagerly consuming the iterator.
        batch_ids = type(items) in (list, tuple)
        owner = self._prefix
        stream_ids = owner.stream_ids if batch_ids else None
        owner.stream_ids = None
        # The interval excludes old IDs. Track only this batch until a
        # supplied ID leaves the interval or normalization changes the prefix.
        if isinstance(stream_ids, tuple):
            window = stream_ids
            used_ids = set()
        else:
            window = None
            used_ids = stream_ids
        saved = owner.saved
        for item in items:
            if not isinstance(item, Mapping):
                raise TypeError(f"`item` must be Mapping, given `{type(item)}`")
            normalized = self._normalize_item(item)
            # Normalization may expose or replace the timeline between items.
            # Abandon the borrowed ID set before relying on stale membership.
            if stream_ids is not None and (
                self._prefix is not owner
                or not owner.exclusive
                or saved is None
                or owner.saved is not saved
                or len(used_ids) + (saved[0] if window else 0) != len(self)
                or (window and not _ids_in_window(normalized, window))
            ):
                used_ids = stream_ids = window = None
            assigned = self._assign_item_ids(normalized, existing_ids=used_ids)
            self._extend_normalized(normalized)
            if batch_ids:
                used_ids = assigned

    def _item_id_set(self, *, exclude_index: int | None = None) -> set[str]:
        """Collect the occurrence ids currently in the timeline in one pass."""
        item_ids: set[str] = set()
        for item_index, item in enumerate(self._owned_items):
            if item_index == exclude_index:
                continue
            item_id = item.get("item_id")
            if isinstance(item_id, str):
                item_ids.add(item_id)
        return item_ids

    def _assign_item_ids(
        self,
        items: list[dict[str, Any]],
        *,
        existing_ids: set[str] | None = None,
    ) -> set[str] | None:
        # Only caller-supplied IDs need collision checks. Generated IDs have
        # always come straight from the process counter. A later explicit ID
        # must also see generated IDs from this same normalization.
        used_ids = existing_ids
        for index, item in enumerate(items):
            item_id = item.get("item_id")
            if isinstance(item_id, str) and item_id:
                if used_ids is None:
                    used_ids = self._item_id_set()
                    if index:
                        used_ids.update(earlier["item_id"] for earlier in items[:index])
                if item_id not in used_ids:
                    used_ids.add(item_id)
                    continue
            item["item_id"] = new_item_id()
            if used_ids is not None:
                used_ids.add(item["item_id"])
        return used_ids

    def copy(self) -> ChatMessages:
        copied = ChatMessages(
            self._owned_items,
            thread_id=self.thread_id,
            namespace=self.namespace,
        )
        copied.metadata = copy_history(self.metadata)
        return copied

    _copy_implementation = copy

    def _share_checkpoint_items(self) -> list | None:
        """Protect the private prefix until either side needs mutable access."""
        with self._runtime_lock:
            owner = self._prefix
            count = owner.tree_size
            if (
                not owner.exclusive
                or not count
                or count > len(self._owned_items)
                or self._stream_owner is not None
                or self._stream_baseline is not None
            ):
                return None
            suffix = copy_history_tree(self._owned_items[count:])
            if suffix is None:
                return None
            items = self._owned_items[:count]
            items.extend(suffix)
            self._shared_count = max(self._shared_count, count)
            owner.tree_size = len(items)
            return items

    def _copy_for_stream(
        self,
        *,
        stream_window: tuple[tuple[int, Any], IDWindow, StreamFormat] | None = None,
    ) -> ChatMessages:
        """Clone a proven timeline in bulk, preserving copy() normalization."""
        saved = self._prefix.saved
        if (
            type(self) is ChatMessages
            and getattr(self.copy, "__func__", None)
            is ChatMessages._copy_implementation
            and self._prefix.exclusive
            and saved is not None
            and saved[0] == len(self)
        ):
            with self._runtime_lock:
                # A borrowed stream handoff has a private baseline.
                # Neither side can expose these records before detaching them.
                shared_ids = None
                if (
                    self._stream_baseline is not None
                    and self._prefix.saved is saved
                    and self._prefix.tree_size == len(self) == saved[0]
                ):
                    window = proof = None
                    if stream_window is not None and stream_window[0] is saved:
                        _, window, proof = stream_window
                    shared_ids = self._validated_stream_ids(
                        self._owned_items, sharing=True, window=window, proof=proof
                    )
                closed = self._prefix.tools_closed_through
                context_size = self._prefix.context_size
                if shared_ids is not None:
                    items = self._owned_items.copy()
                    self._shared_count = len(items)
                else:
                    items = copy_history_tree(self._owned_items, timeline=self._prefix)
            if items is not None and (
                shared_ids is not None or self._validated_stream_ids(items) is not None
            ):
                copied = ChatMessages(
                    thread_id=self.thread_id, namespace=self.namespace
                )
                copied._owned_items = items
                copied.metadata = copy_history(self.metadata)
                copied._prefix.saved = saved
                copied._prefix.tools_closed_through = closed
                if context_size[0] <= len(items):
                    copied._prefix.context_size = context_size
                if shared_ids is not None:
                    copied._prefix.stream_ids = shared_ids
                    copied._shared_count = copied._prefix.tree_size = len(items)
                return copied
        # A custom copy or legacy normalization may still preserve the
        # entire timeline. Verify it before transferring a live digest.
        copied = self.copy()
        if (
            type(self) is ChatMessages
            and type(copied) is ChatMessages
            and saved is not None
            and self._prefix.saved is saved
            and self._prefix.exclusive
            and saved[0] == len(self)
            and copied._prefix.exclusive
            and same_history_copy(self._owned_items, copied._owned_items)
        ):
            copied._prefix.saved = saved
        return copied

    def _validated_stream_ids(
        self,
        items: list,
        *,
        sharing: bool = False,
        window: IDWindow | None = None,
        proof: StreamFormat | None = None,
    ) -> set[str] | IDWindow | None:
        # copy() repairs IDs and normalizes legacy representations. Only
        # transfer a fingerprint if neither operation would change a byte.
        native_reasoning = (
            getattr(self._normalize_detached_item, "__func__", None)
            is ChatMessages._native_detached
            and getattr(self._extract_reasoning_content, "__func__", None)
            is ChatMessages._stream_extractor
        )
        seen = set() if window is None else None
        # Only a matched private SQLite snapshot can skip normalization.
        # A custom reasoning extractor must see even the oldest records.
        if not native_reasoning or not sharing or window is None:
            proof = None
        start, turns = proof.counts if proof is not None else (0, 0)
        for index in range(start, len(items)):
            item = items[index]
            if type(item) is not dict:
                return None
            if seen is not None:
                uid = item.get("item_id")
                if type(uid) is not str or not uid or uid in seen:
                    return None
                seen.add(uid)
            kind = item.get("type")
            turns += (
                proof is not None and kind == "turn" and self._native_turn_start(item)
            )
            # Native normalization keeps this text and role verbatim. No need
            # to compare the already detached provider state recursively.
            if kind in _PASSTHROUGH_ITEMS or (
                kind == "reasoning"
                and native_reasoning
                and "role" in item
                and type(item.get("text")) is str
                and item["text"]
                and _LEGACY_REASONING_FIELDS.isdisjoint(item)
            ):
                continue
            # Normalization below mutates its input. Only run it on a copy.
            if sharing or kind not in ("reasoning", "model_configuration"):
                return None
            normalized = self._normalize_detached_item(item)
            if len(normalized) != 1 or not same_history_copy(
                self._owned_items[index], normalized[0]
            ):
                return None
        if proof is not None:
            proof.counts = (len(items), turns)
        return window if seen is None else seen

    def __deepcopy__(self, memo: dict[int, Any]) -> ChatMessages:
        copied = self.copy()
        memo[id(self)] = copied
        return copied

    def _ensure_stream_available(self) -> None:
        with self._runtime_lock:
            if self._stream_owner is not None:
                raise RuntimeError(
                    "ChatMessages is owned by an unfinished Agent stream "
                    f"(`{self._stream_owner}`). Finish or abort that stream before "
                    "starting another run with the same history."
                )

    def _detach_stream_baseline(self, index: int = 0) -> None:
        """Preserve the original values before handing out mutable references."""
        # Called under _runtime_lock, shared with stream publication.
        baseline = self._stream_baseline
        if self._shared_count:
            # A later stream can borrow a longer baseline than the prefix
            # still shared with a retained hook from the previous stream.
            count = self._shared_count
            if baseline is not None:
                count = max(count, len(baseline["items"]))
            if index < count:
                # Only lend the exact verified prefix. A partial slice must
                # never replace the proof for a longer private timeline.
                owner = self._prefix
                self._owned_items[:count] = copy_history(
                    self._owned_items[:count],
                    timeline=owner if owner.tree_size == count else None,
                )
                self._shared_count = 0
                self._stream_baseline = None
        elif baseline is not None:
            baseline["items"] = copy_history(baseline["items"])
            self._stream_baseline = None

    def _claim_stream(self, run_id: str) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("A streaming ChatMessages owner requires a run id")
        with self._runtime_lock:
            self._ensure_stream_available()
            self._stream_owner = run_id

    def _release_stream(self, run_id: str) -> None:
        with self._runtime_lock:
            if self._stream_owner == run_id:
                self._stream_owner = None
                self._stream_baseline = None

    thread_context = staticmethod(thread_context)
    get_thread_context = staticmethod(get_thread_context)

    def configure_thread(
        self,
        *,
        thread_id: str | None = None,
        namespace: str | None = None,
    ) -> None:
        resolved_thread_id = (
            thread_id
            if thread_id is not None
            else (
                self.thread_id
                if self.thread_id is not None
                else _CURRENT_THREAD_ID.get()
            )
        )
        self.thread_id = resolved_thread_id
        if namespace is not None:
            self.namespace = namespace
        elif self.namespace is None:
            self.namespace = _CURRENT_NAMESPACE.get()

    def begin_turn(
        self,
        *,
        thread_id: str | None = None,
        namespace: str | None = None,
        turn_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str:
        if self.get_active_turn() is not None:
            self.end_turn(event="interrupt")

        self.configure_thread(thread_id=thread_id, namespace=namespace)

        turn_index = self._turn_count()
        turn_identifier = (
            turn_id
            if isinstance(turn_id, str) and turn_id
            else f"turn_{turn_index + 1}"
        )
        turn_event = {
            "type": "turn",
            "event": "start",
            "turn_id": turn_identifier,
            "index": turn_index,
            "thread_id": self.thread_id,
            "namespace": self.namespace,
            "timestamp": utc_now_isoformat(),
        }
        if metadata:
            turn_event["metadata"] = self._safe_copy(dict(metadata))
        self.append(turn_event)

        return turn_identifier

    def end_turn(
        self,
        *,
        event: Literal["pause", "complete", "fail", "interrupt"] = "complete",
        metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any] | None:
        active_turn = self.get_active_turn()
        if active_turn is None:
            return None
        if event not in {"pause", "complete", "fail", "interrupt"}:
            raise ValueError(f"Unsupported turn event `{event}`")

        turn_event = {
            "type": "turn",
            "event": event,
            "turn_id": active_turn["turn_id"],
            "index": active_turn["index"],
            "thread_id": self.thread_id,
            "namespace": active_turn.get("namespace"),
            "timestamp": utc_now_isoformat(),
        }
        if metadata:
            turn_event["metadata"] = self._safe_copy(dict(metadata))
        self.append(turn_event)
        return self._latest_turn()

    def resume_turn(
        self,
        turn_id: str,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        turn = self._latest_turn()
        if turn is not None and turn.get("status") == "in_progress":
            raise RuntimeError("Cannot resume a turn while another turn is active")
        if turn is None or turn["turn_id"] != turn_id:
            turn = next(
                (item for item in reversed(self.turns) if item["turn_id"] == turn_id),
                None,
            )
        if turn is None:
            raise ValueError(f"Unknown turn_id `{turn_id}`")
        if turn.get("status") not in {"paused", "failed"}:
            raise ValueError(
                f"Turn `{turn_id}` cannot resume from status `{turn.get('status')}`"
            )
        item = {
            "type": "turn",
            "event": "resume",
            "turn_id": turn_id,
            "index": turn["index"],
            "thread_id": self.thread_id,
            "namespace": turn.get("namespace"),
            "timestamp": utc_now_isoformat(),
        }
        if metadata:
            item["metadata"] = self._safe_copy(dict(metadata))
        self.append(item)

    @property
    def turns(self) -> List[dict[str, Any]]:
        return self._derive_turns()

    @staticmethod
    def _is_turn_start(item: Mapping[str, Any]) -> bool:
        return (
            item.get("type") == "turn"
            and item.get("event") == "start"
            and isinstance(item.get("turn_id"), str)
        )

    _native_turn_start = _is_turn_start

    def _turn_count(self) -> int:
        counts = self._prefix.restored_counts
        if (
            counts is None
            or not self._prefix.exclusive
            or self._is_turn_start is not ChatMessages._native_turn_start
        ):
            return sum(1 for item in self._owned_items if self._is_turn_start(item))
        start, turns = counts
        # Include the records appended since the last shared stream.
        for index in range(start, len(self._owned_items)):
            if self._is_turn_start(self._owned_items[index]):
                turns += 1
        return turns

    def _last_turn_start(self) -> int | None:
        for index in range(len(self._owned_items) - 1, -1, -1):
            if self._is_turn_start(self._owned_items[index]):
                return index
        return None

    def _latest_turn(self) -> Mapping[str, Any] | None:
        # The timeline is mutable. Locate the last start on each read and
        # replay only its suffix. Legacy starts need the full ordinal count.
        index = self._last_turn_start()
        if index is None:
            return None
        if "index" not in self._owned_items[index]:
            return self._derive_turns()[-1]
        return self._derive_turns(start=index)[0]

    def get_active_turn(self) -> Mapping[str, Any] | None:
        turn = self._latest_turn()
        if turn is not None and turn.get("status") == "in_progress":
            return turn
        return None

    def get_active_turn_size(self) -> int:
        active_turn = self.get_active_turn()
        if active_turn is None:
            return 0
        start_item_index = active_turn.get("start_item_index")
        if not isinstance(start_item_index, int):
            return 0
        return len(self._owned_items) - start_item_index

    def latest_completed_turn_boundary(self) -> Mapping[str, Any] | None:
        """Return the latest completed turn that can safely end a compacted prefix."""
        for turn in reversed(self.turns):
            if turn.get("status") != "completed":
                continue
            end_item_index = turn.get("end_item_index")
            if not isinstance(end_item_index, int):
                continue
            boundary = self._owned_items[end_item_index]
            item_id = boundary.get("item_id")
            if isinstance(item_id, str) and item_id:
                return {
                    "item_id": item_id,
                    "item_index": end_item_index,
                    "turn_id": turn.get("turn_id"),
                }
        return None

    def latest_compaction(self) -> Mapping[str, Any] | None:
        """Return the newest append-only compaction operation, if present."""
        operation = self._latest_compaction()
        return copy_history(operation) if operation is not None else None

    def _latest_compaction(self):
        items = self._owned_items
        prefix = self._prefix
        check = self._is_compaction_operation
        if (
            type(self) is not ChatMessages
            or not prefix.exclusive
            or check is not ChatMessages._native_compaction
        ):
            return next((item for item in reversed(items) if check(item)), None)

        # Appends can supersede an earlier operation. Always choose the
        # provider view separately, even when the position hasn't changed.
        stop = len(items)
        start, latest = prefix.compaction
        if start != stop:
            for index in range(stop - 1, start - 1, -1):
                if check(items[index]):
                    latest = index
                    break
            prefix.compaction = (stop, latest)
        return items[latest] if latest is not None else None

    def through_item(self, item_id: str) -> ChatMessages:
        """Copy the canonical timeline through one inclusive item boundary."""
        index = self._item_index(item_id)
        copied = ChatMessages(
            self._owned_items[: index + 1],
            thread_id=self.thread_id,
            namespace=self.namespace,
        )
        copied.metadata = copy_history(self.metadata)
        return copied

    def add_compaction(
        self,
        *,
        compacted_through_item_id: str,
        views: Iterable[Mapping[str, Any]],
        reason: str = "threshold",
        metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        """Append a complete context-view operation without rewriting history."""
        if (
            not isinstance(compacted_through_item_id, str)
            or not compacted_through_item_id
        ):
            raise ValueError("`compacted_through_item_id` must be a non-empty string")
        boundary_index = self._item_index(compacted_through_item_id)
        boundary = self._owned_items[boundary_index]
        if boundary.get("type") != "turn" or boundary.get("event") != "complete":
            raise ValueError("Compaction must end at a completed turn boundary")

        normalized_views = []
        for view in views:
            if not isinstance(view, Mapping):
                raise TypeError("Compaction views must be mappings")
            view_format = view.get("format")
            items = view.get("items")
            if view_format not in {"messages", "provider"}:
                raise ValueError(
                    "Compaction view format must be `messages` or `provider`"
                )
            if not isinstance(items, list):
                raise TypeError("Compaction view `items` must be a list")
            if view_format == "provider" and (
                not isinstance(view.get("provider"), str)
                or not isinstance(view.get("api_mode"), str)
            ):
                raise ValueError(
                    "Provider compaction views require `provider` and `api_mode`"
                )
            normalized_views.append(self._safe_copy(dict(view)))
        if not normalized_views:
            raise ValueError("Compaction requires at least one complete view")

        previous = self.latest_compaction()
        operation = {
            "type": "compaction",
            "reason": reason,
            "compacted_through_item_id": compacted_through_item_id,
            "views": normalized_views,
            "metadata": self._safe_copy(dict(metadata or {})),
            "timestamp": utc_now_isoformat(),
        }
        if previous is not None and isinstance(previous.get("item_id"), str):
            operation["parent_compaction_id"] = previous["item_id"]
        self.append(operation)
        return copy_history(self._owned_items[-1])

    def materialize_context(
        self,
        *,
        provider: str | None = None,
        api_mode: str | None = None,
    ) -> ChatMessages:
        """Build the effective model context from the newest compatible view."""
        items = self._materialized_items(provider=provider, api_mode=api_mode)
        materialized = ChatMessages(
            thread_id=self.thread_id,
            namespace=self.namespace,
        )
        # A materialized provider view may contain wire items whose identifiers
        # are meaningful to the provider. Do not normalize or replace them here.
        # _materialized_items already detaches both the selected view and suffix.
        materialized._items = (
            items if type(self) is ChatMessages else self._safe_copy(items)
        )
        materialized.metadata = copy_history(self.metadata)
        return materialized

    _native_materialize_context = materialize_context

    def _context_view(self, provider, api_mode):
        """Locate the newest complete view and first subsequent occurrence."""
        operation = self._latest_compaction()
        if operation is None:
            return None, 0
        selected = self._select_compaction_view(
            operation, provider=provider, api_mode=api_mode
        )
        boundary_id = operation.get("compacted_through_item_id")
        if not isinstance(boundary_id, str):
            raise ValueError("Compaction operation has no valid boundary")
        return selected["items"], self._item_index(boundary_id) + 1

    _native_context_view = _context_view

    def _materialized_items(
        self,
        *,
        provider: str | None,
        api_mode: str | None,
    ) -> List[dict[str, Any]]:
        view, start = self._context_view(provider, api_mode)
        items = self._owned_items
        suffix = [
            self._safe_copy(item)
            for item in (items[start:] if start else items)
            if not self._is_compaction_operation(item)
        ]
        if view is None:
            return suffix
        return [*self._safe_copy(view), *suffix]

    _materializer = _materialized_items

    @staticmethod
    def _simple_occurrence(item, *, allow_commentary=False):
        """Only immutable values may flow from a borrowed item into a request."""
        if type(item) is not dict or type(item.get("type")) is not str:
            return False
        kind = item["type"]
        if kind == "turn":
            return True
        if kind == "model_configuration":
            # ChatML skips configuration. Responses only borrows this string.
            return type(item.get("reasoning_effort")) is str
        if item.get("provider_state") is not None:
            return False
        if kind == "message":
            return (
                type(item.get("role")) is str
                and item["role"] in {"user", "assistant", "system", "developer"}
                and type(item.get("content")) is str
                and item.get("phase") is None
                and (
                    item.get("visibility") is None
                    or (
                        allow_commentary
                        and type(item["visibility"]) is str
                        and item["visibility"] == "commentary"
                    )
                )
            )
        if kind not in {"function_call", "function_call_output"}:
            return False
        for key, value in item.items():
            if type(value) is not str and value is not None and key != "metadata":
                return False
        return True

    def _simple_projection(self, *, allow_reasoning=False, allow_commentary=False):
        # Any non-append mutation invalidates the owner's exclusive prefix.
        # Once a complex occurrence appears, keep using the general encoder.
        prefix = self._prefix
        # Native thinking replay cannot borrow ChatML tool commentary.
        if allow_reasoning:
            field = (
                "reasoning_chatml_through" if allow_commentary else "reasoning_through"
            )
        else:
            field = "chatml_through" if allow_commentary else "simple_through"
        start = getattr(prefix, field)
        if start is None:
            return None
        items = self._owned_items
        stop = len(items)
        # Recent compactions rule out the simple path before we inspect
        # the historical messages they replace. Output order is unchanged.
        validate = self._simple_occurrence
        plain_end = prefix.plain_end
        for index in range(stop - 1, start - 1, -1):
            item = items[index]
            if allow_reasoning:
                kind = item.get("type")
                if kind == "reasoning" and item.get("role") == "assistant":
                    continue
                if type(kind) is str and kind == "turn" and type(item) is dict:
                    continue
            valid = (
                validate(item, allow_commentary=True)
                if allow_commentary
                else validate(item)
            )
            if not valid:
                if allow_commentary:
                    prefix.drop_sizes()
                setattr(prefix, field, None)
                return None
            if (plain_end is None or index < plain_end) and (
                item["type"] in {"function_call", "function_call_output"}
                or "visibility" in item
            ):
                plain_end = index
        prefix.plain_end = plain_end
        setattr(prefix, field, stop)
        return islice(items, stop)

    def _can_borrow_projection(self, reasoning_codec):
        return (
            type(self) is ChatMessages
            and self._prefix.exclusive
            and _can_stream_replay(reasoning_codec)
            and getattr(self._materialized_items, "__func__", None)
            is ChatMessages._materializer
        )

    def _upload_chatml_parts(self, reasoning_codec, project, minimum):
        """Only reuse the validated projection of a large private upload."""
        if (
            not self._prefix.sized_upload
            or len(self._owned_items) < _MIN_NATIVE_CHATML_ITEMS
            or not self._can_borrow_projection(reasoning_codec)
            or not _ignores_chat_reasoning(reasoning_codec)
            or self._simple_projection(allow_reasoning=True, allow_commentary=True)
            is None
        ):
            return None

        return project_parts(self._owned_items, self._prefix, project, minimum)

    def _native_observer_chatml_parts(self, minimum):
        """Project a plain history into JSON parts with observer fields."""
        if (
            type(self) is not ChatMessages
            or _chatml_json_parts is None
            or type(self._owned_items) is not list
            or len(self._owned_items) < _MIN_NATIVE_CHATML_ITEMS
            or getattr(self.to_chatml, "__func__", None) is not ChatMessages.to_chatml
            or self._simple_projection(allow_reasoning=False, allow_commentary=True)
            is None
        ):
            return None
        cache = self._prefix.projection_sizes()
        parts = _native_chatml_json_parts(self._owned_items, minimum, cache, True, True)
        if parts is None:
            self._prefix.drop_sizes()
        return parts

    def _projection_items(
        self,
        provider,
        api_mode,
        reasoning_codec,
        *,
        chatml=False,
        allow_commentary=False,
    ):
        """Select a conversion path before exposing any private item."""
        if not self._can_borrow_projection(reasoning_codec):
            # Preserve snapshot and copy-hook ordering for mutable borrowers,
            # opaque values and overrides.
            return False, self._materialized_items(provider=provider, api_mode=api_mode)

        # Standalone ChatML and Responses have different replay contracts.
        skip_reasoning = (
            chatml and provider is not None and _ignores_chat_reasoning(reasoning_codec)
        )
        simple = self._simple_projection(
            allow_reasoning=skip_reasoning,
            allow_commentary=skip_reasoning or allow_commentary,
        )
        if simple is None and not chatml:
            # Responses also accepts unphased commentary as plain text.
            # Detach reasoning at replay instead of copying every tool item.
            simple = self._simple_projection(
                allow_reasoning=True, allow_commentary=True
            )
        if simple is not None:
            return True, simple
        return False, self._project_context(
            provider, api_mode, skip_reasoning=skip_reasoning
        )

    def _project_context(self, provider, api_mode, *, skip_reasoning=False):
        view, start = self._context_view(provider, api_mode)
        items = self._owned_items
        stop = len(items)
        if view is not None:
            # Preserve opaque wire items and aliases within a selected view.
            yield from self._safe_copy(view)
        for index in range(start, stop):
            item = items[index]
            kind = item.get("type")
            if kind == "turn" or (
                view is not None and self._is_compaction_operation(item)
            ):
                continue
            if skip_reasoning and kind == "reasoning":
                continue
            if kind == "message" and self._can_project_text(item):
                yield item
            else:
                yield self._safe_copy(item)

    @staticmethod
    def _can_project_text(item):
        # Both encoders build fresh output containers for these parts and
        # separately detach matching provider state. Only strings escape.
        if type(item.get("role")) is not str or (
            "phase" in item and type(item["phase"]) is not str
        ):
            return False
        content = item.get("content")
        return type(content) is str or (
            type(content) is list
            and all(
                type(part) is dict
                and part.get("type") in ("text", "input_text", "output_text")
                and type(part.get("text")) is str
                for part in content
            )
        )

    @staticmethod
    def _is_compaction_operation(item: Mapping[str, Any]) -> bool:
        return item.get("type") == "compaction" and isinstance(item.get("views"), list)

    _native_compaction = _is_compaction_operation

    def _select_compaction_view(
        self,
        operation: Mapping[str, Any],
        *,
        provider: str | None,
        api_mode: str | None,
    ) -> Mapping[str, Any]:
        views = operation.get("views") or []
        if provider is not None and api_mode is not None:
            for view in views:
                if (
                    isinstance(view, Mapping)
                    and view.get("format") == "provider"
                    and view.get("provider") == provider
                    and view.get("api_mode") == api_mode
                ):
                    return view
        for view in views:
            if isinstance(view, Mapping) and view.get("format") == "messages":
                return view
        target = f"{provider or 'unknown'}/{api_mode or 'unknown'}"
        raise ValueError(
            "The newest compaction has no portable view or provider view "
            f"compatible with `{target}`. Compact again before switching models."
        )

    def _item_index(self, item_id: str) -> int:
        # Compaction repeatedly resolves the same boundary across appends.
        # Keep just its position and check the requested ID on every hit.
        prefix = self._prefix
        items = self._owned_items
        private = (
            type(self) is ChatMessages and prefix.exclusive and type(item_id) is str
        )
        cached = prefix.last_item_index
        if private and cached is not None and items[cached].get("item_id") == item_id:
            return cached
        # Boundaries usually sit near the end of a restored snapshot. Only
        # search backwards where uniqueness was proved during hydration.
        verified = prefix.unique_ids_through if private else 0
        for index in range(verified - 1, -1, -1):
            if items[index].get("item_id") == item_id:
                prefix.last_item_index = index
                return index
        for index in range(verified, len(items)):
            if items[index].get("item_id") == item_id:
                if private:
                    prefix.last_item_index = index
                return index
        raise ValueError(f"Unknown ChatMessages item_id `{item_id}`")

    def fork(self, *, upto_turn: int | None = None) -> ChatMessages:
        if upto_turn is None:
            return self.copy()

        if not isinstance(upto_turn, int):
            raise TypeError(
                f"`upto_turn` must be int or None, given `{type(upto_turn)}`"
            )

        if upto_turn < 0:
            forked = ChatMessages(
                thread_id=self.thread_id,
                namespace=self.namespace,
            )
            forked.metadata = copy_history(self.metadata)
            return forked

        turns = self.turns
        if upto_turn >= len(turns):
            return self.copy()

        selected_turn = turns[upto_turn]
        end_item_index = selected_turn.get("end_item_index")
        if not isinstance(end_item_index, int):
            end_item_index = len(self._owned_items) - 1

        forked = ChatMessages(
            self._owned_items[: end_item_index + 1],
            thread_id=self.thread_id,
            namespace=self.namespace,
        )
        forked.metadata = copy_history(self.metadata)
        return forked

    def to_examples(self) -> List[Example]:
        """Split completed turns into provider-neutral input/output trajectories."""
        examples: List[Example] = []

        for turn in self.turns:
            if turn.get("status") != "completed":
                continue
            start = int(turn["start_item_index"]) + 1
            end = int(turn["end_item_index"])
            trajectory = self._owned_items[start:end]
            example_trajectory = [
                {
                    key: self._safe_copy(value)
                    for key, value in item.items()
                    if key not in {"item_id", "metadata"}
                }
                for item in trajectory
                if not self._is_compaction_operation(item)
            ]
            split = next(
                (
                    index
                    for index, item in enumerate(example_trajectory)
                    if self._is_assistant_trajectory_item(item)
                ),
                len(example_trajectory),
            )
            examples.append(
                Example(
                    inputs={"trajectory": example_trajectory[:split]},
                    labels={"trajectory": example_trajectory[split:]},
                    topic=turn.get("namespace"),
                )
            )

        return examples

    @classmethod
    def from_chatml(cls, messages: Iterable[Mapping[str, Any]]) -> ChatMessages:
        return cls(messages)

    def add_chatml(self, messages: Iterable[Mapping[str, Any]]) -> None:
        self.extend(messages)

    def add_response_items(self, items: Iterable[Mapping[str, Any]]) -> None:
        self.extend(items)

    def add_message(self, role: str, content: Any) -> None:
        if not isinstance(role, str):
            raise TypeError(f"`role` must be str, given `{type(role)}`")
        self.append({"role": role, "content": content})

    def add_user(self, content: Any) -> None:
        self.add_message("user", content)

    def add_user_multimodal(
        self,
        *,
        text: str | None = None,
        media: Mapping[str, Any] | None = None,
        image_block_kwargs: Mapping[str, Any] | None = None,
        video_block_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if media is None:
            self.add_user("" if text is None else text)
            return

        content = self.build_multimodal_content(
            text=text,
            media=media,
            image_block_kwargs=image_block_kwargs,
            video_block_kwargs=video_block_kwargs,
        )
        if content:
            self.add_user(content)

    async def aadd_user_multimodal(
        self,
        *,
        text: str | None = None,
        media: Mapping[str, Any] | None = None,
        image_block_kwargs: Mapping[str, Any] | None = None,
        video_block_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        if media is None:
            self.add_user("" if text is None else text)
            return

        content = await self.abuild_multimodal_content(
            text=text,
            media=media,
            image_block_kwargs=image_block_kwargs,
            video_block_kwargs=video_block_kwargs,
        )
        if content:
            self.add_user(content)

    @classmethod
    def build_multimodal_content(
        cls,
        *,
        text: str | None = None,
        media: Mapping[str, Any] | None = None,
        image_block_kwargs: Mapping[str, Any] | None = None,
        video_block_kwargs: Mapping[str, Any] | None = None,
    ) -> List[dict[str, Any]]:
        if media is not None and not isinstance(media, Mapping):
            raise TypeError(f"`media` must be Mapping or None, given `{type(media)}`")

        image_kwargs = dict(image_block_kwargs or {})
        video_kwargs = dict(video_block_kwargs or {})
        content: List[dict[str, Any]] = []

        media_mapping = media or {}
        for media_type in ("image", "audio", "video", "file"):
            media_sources = cls._iter_media_sources(media_mapping.get(media_type))
            for media_source in media_sources:
                formatted_input = cls._build_media_input_sync(
                    media_type,
                    media_source,
                    image_kwargs,
                    video_kwargs,
                )
                if formatted_input:
                    content.append(formatted_input)

        if text not in (None, ""):
            content.append({"type": "text", "text": text})

        return content

    @classmethod
    async def abuild_multimodal_content(
        cls,
        *,
        text: str | None = None,
        media: Mapping[str, Any] | None = None,
        image_block_kwargs: Mapping[str, Any] | None = None,
        video_block_kwargs: Mapping[str, Any] | None = None,
    ) -> List[dict[str, Any]]:
        if media is not None and not isinstance(media, Mapping):
            raise TypeError(f"`media` must be Mapping or None, given `{type(media)}`")

        image_kwargs = dict(image_block_kwargs or {})
        video_kwargs = dict(video_block_kwargs or {})
        content: List[dict[str, Any]] = []

        media_mapping = media or {}
        for media_type in ("image", "audio", "video", "file"):
            media_sources = cls._iter_media_sources(media_mapping.get(media_type))
            for media_source in media_sources:
                formatted_input = await cls._build_media_input_async(
                    media_type,
                    media_source,
                    image_kwargs,
                    video_kwargs,
                )
                if formatted_input:
                    content.append(formatted_input)

        if text not in (None, ""):
            content.append({"type": "text", "text": text})

        return content

    def add_system(self, content: Any) -> None:
        self.add_message("system", content)

    def add_assistant(self, content: Any) -> None:
        self.add_message("assistant", content)

    def add_tool(self, call_id: str, content: Any) -> None:
        self.append({"role": "tool", "tool_call_id": call_id, "content": content})

    def close_interrupted_tool_calls(
        self,
        *,
        reason: str | None = None,
    ) -> int:
        with self._runtime_lock:
            prefix = self._prefix if type(self) is ChatMessages else None
            pending_calls = pending_tool_calls(self._owned_items, _prefix=prefix)
            if not pending_calls:
                return 0
            if self._shared_count and any(
                item.get("type") != "function_call" for item in pending_calls.values()
            ):
                # Native adapters may retain their input. Resolve again after
                # detaching so they never receive rows from a shared snapshot.
                self._detach_stream_baseline()
                pending_calls = pending_tool_calls(self._owned_items, _prefix=prefix)
        for call_id, item in pending_calls.items():
            adapter = history_adapter(item)
            if adapter is not None:
                with self._runtime_lock:
                    self._detach_stream_baseline()
                    self._prefix.expose()
                self.append(
                    adapter.interrupted(
                        item,
                        reason or "Tool call interrupted; effects may be unconfirmed.",
                    )
                )
                continue
            self.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": self._interrupted_tool_call_output(reason),
                    "status": "interrupted",
                }
            )
        return len(pending_calls)

    @staticmethod
    def _interrupted_tool_call_output(reason: str | None = None) -> dict[str, str]:
        output = {
            "status": "interrupted",
            "reason": "user_requested_stop",
            "message": "Tool call interrupted by user interrupt request.",
        }
        if reason:
            output["details"] = reason
        return output

    def add_reasoning(
        self,
        text: str | None = None,
        *,
        summary: str | None = None,
        provider_state: Any = None,
        provider: str | None = None,
        role: str = "assistant",
    ) -> None:
        """Append normalized reasoning and optional opaque provider state."""
        item: dict[str, Any] = {"type": "reasoning", "role": role}
        if text is not None:
            item["text"] = str(text)
        if summary is not None:
            item["summary"] = str(summary)
        if provider_state is not None:
            item["provider_state"] = {
                "provider": provider,
                "data": self._safe_copy(provider_state),
            }
        if len(item) == 2:
            return
        self.append(item)

    def add_assistant_response(
        self, content: Any, reasoning_content: str | None = None
    ) -> None:
        if reasoning_content:
            self.add_reasoning(reasoning_content, role="assistant")
        if content is not None:
            self.add_assistant(content)

    def update_metadata(self, metadata: Mapping[str, Any]) -> None:
        if not isinstance(metadata, Mapping):
            raise TypeError(f"`metadata` must be Mapping, given `{type(metadata)}`")
        self.metadata.update(self._safe_copy(dict(metadata)))

    def get_loaded_tools(self, catalog_id: str) -> set[str]:
        """Return deferred tools loaded for this thread and catalog."""
        catalogs = self.metadata.get("tool_catalogs")
        if not isinstance(catalogs, Mapping):
            return set()
        state = catalogs.get(catalog_id)
        if not isinstance(state, Mapping):
            return set()
        loaded = state.get("loaded_tools")
        if not isinstance(loaded, list):
            return set()
        return {name for name in loaded if isinstance(name, str) and name}

    def load_tools(self, catalog_id: str, tool_names: Iterable[str]) -> list[str]:
        """Mark deferred tools as loaded in this thread's durable state."""
        names = {name for name in tool_names if isinstance(name, str) and name}
        if not names:
            return []
        catalogs = self.metadata.setdefault("tool_catalogs", {})
        if not isinstance(catalogs, dict):
            raise TypeError("`metadata['tool_catalogs']` must be a mapping")
        state = catalogs.setdefault(catalog_id, {})
        if not isinstance(state, dict):
            raise TypeError(f"Tool catalog state for `{catalog_id}` must be a mapping")
        loaded = self.get_loaded_tools(catalog_id)
        loaded.update(names)
        state["loaded_tools"] = sorted(loaded)
        return sorted(names)

    def to_items(self) -> List[dict[str, Any]]:
        return copy_history(self._owned_items)

    def to_chatml(  # noqa: C901
        self,
        *,
        provider: str | None = None,
        api_mode: str = "chat_completions",
        reasoning_codec: ReasoningCodec | None = None,
        include_commentary: bool = False,
        include_message_ids: bool = False,
        _observer_items: Iterable[Mapping[str, Any]] | None = None,
    ) -> List[dict[str, Any]]:
        pending_reasoning: list[Mapping[str, Any]] = []
        pending_tool_commentary = False
        simple, items = (
            self._projection_items(
                provider,
                api_mode,
                reasoning_codec,
                chatml=True,
                allow_commentary=(
                    include_commentary and provider is None and reasoning_codec is None
                ),
            )
            if _observer_items is None
            else (False, _observer_items)
        )
        if (
            simple
            and _observer_items is None
            and api_mode == "chat_completions"
            and type(self._owned_items) is list
            and len(self._owned_items) >= _MIN_NATIVE_CHATML_ITEMS
        ):
            cache = self._prefix.projection_sizes()
            projected = _native_project_chatml(
                self._owned_items,
                cache,
                include_commentary,
                include_message_ids,
            )
            if projected is not None:
                return projected
            self._prefix.drop_sizes()
        if simple and not include_message_ids:
            # Consume the validated prefix from the same bounded iterator.
            # The regular loop handles commentary and tool grouping from here.
            end = self._prefix.plain_end
            messages = [
                {"role": item["role"], "content": item["content"]}
                for item in (items if end is None else islice(items, end))
                if item["type"] == "message"
            ]
            if end is None:
                return messages
        else:
            messages = []
        for stored_item in items:
            item = stored_item
            if simple:
                item_type = item["type"]
                if item_type == "message":
                    if not include_message_ids and (
                        not include_commentary or "visibility" not in item
                    ):
                        # Validated messages have plain text and no provider state.
                        # Keep tool grouping even when phase labels are omitted.
                        pending_tool_commentary = item.get("visibility") == "commentary"
                        messages.append(
                            {"role": item["role"], "content": item["content"]}
                        )
                        continue
                elif item_type in {"turn", "reasoning", "model_configuration"}:
                    continue
            else:
                item_type = item.get("type")
                if item_type in {"turn", "model_configuration"}:
                    continue
                adapter = history_adapter(item)
                if adapter is not None:
                    item = adapter.project_history(item)
                    item_type = item["type"]
                if item_type == "reasoning":
                    pending_reasoning.append(item)
                    continue
            if item_type == "function_call":
                call_id = item.get("call_id") or item.get("id")
                name = item.get("name")
                arguments = item.get("arguments")
                converted_tool_call = (
                    {}
                    if simple
                    else self._provider_state_mapping(item, provider, api_mode) or {}
                )
                converted_tool_call["id"] = call_id
                converted_tool_call["type"] = "function"
                converted_tool_call["function"] = {
                    "name": name,
                    "arguments": arguments if arguments else "{}",
                }
                preceding = None
                if (
                    api_mode == "chat_completions"
                    and pending_tool_commentary
                    and messages
                    and messages[-1].get("role") == "assistant"
                ):
                    preceding = messages.pop()
                pending_tool_commentary = False
                previous_calls = (
                    messages[-1].get("tool_calls")
                    if messages and messages[-1].get("role") == "assistant"
                    else None
                )
                if (
                    type(previous_calls) is list
                    and not pending_reasoning
                    and preceding is None
                ):
                    # Only the first tool needs an assistant message and list.
                    previous_calls.append(converted_tool_call)
                    continue
                converted_call = {
                    "role": "assistant",
                    "tool_calls": [converted_tool_call],
                }
                if pending_reasoning:
                    self._apply_reasoning_items_to_chatml(
                        converted_call,
                        pending_reasoning,
                        provider,
                        api_mode,
                        reasoning_codec,
                    )
                    pending_reasoning = []
                if preceding is not None:
                    converted_call["content"] = preceding["content"]
                    for key, value in preceding.items():
                        if key not in {"role", "content"}:
                            converted_call[key] = value
                if (
                    isinstance(previous_calls, list)
                    and "reasoning_details" not in converted_call
                    and "reasoning_content" not in converted_call
                ):
                    previous_calls.extend(converted_call["tool_calls"])
                else:
                    messages.append(converted_call)
                continue
            if item_type == "function_call_output":
                if pending_reasoning:
                    converted_reasoning = self._reasoning_items_to_chatml(
                        pending_reasoning,
                        provider=provider,
                        api_mode=api_mode,
                        reasoning_codec=reasoning_codec,
                    )
                    if converted_reasoning is not None:
                        messages.append(converted_reasoning)
                    pending_reasoning = []
                content = item.get("output")
                if not isinstance(content, str):
                    content = msgspec_dumps(content)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": item.get("call_id"),
                        "content": content,
                    }
                )
                continue
            if item_type == "message":
                converted = self._response_message_to_chatml(
                    item,
                    provider=provider,
                    api_mode=api_mode,
                )
                if converted is not None:
                    if pending_reasoning and converted.get("role") == "assistant":
                        self._apply_reasoning_items_to_chatml(
                            converted,
                            pending_reasoning,
                            provider,
                            api_mode,
                            reasoning_codec,
                        )
                        pending_reasoning = []
                    elif pending_reasoning:
                        converted_reasoning = self._reasoning_items_to_chatml(
                            pending_reasoning,
                            provider=provider,
                            api_mode=api_mode,
                            reasoning_codec=reasoning_codec,
                        )
                        if converted_reasoning is not None:
                            messages.append(converted_reasoning)
                        pending_reasoning = []
                    pending_tool_commentary = (
                        item.get("visibility") == "commentary"
                        and api_mode == "chat_completions"
                    )
                    if (
                        include_commentary
                        and converted.get("role") == "assistant"
                        and (
                            item.get("phase") == "commentary"
                            or item.get("visibility") == "commentary"
                        )
                    ):
                        converted["phase"] = "commentary"
                    if include_message_ids and converted.get("role") == "assistant":
                        if message_id := stored_item.get("item_id"):
                            converted["message_id"] = message_id
                    messages.append(converted)
                continue

            role = item.get("role")
            if role in {"user", "assistant", "system", "developer", "tool"}:
                converted = copy_history(item)
                if pending_reasoning and role == "assistant":
                    self._apply_reasoning_items_to_chatml(
                        converted,
                        pending_reasoning,
                        provider,
                        api_mode,
                        reasoning_codec,
                    )
                    pending_reasoning = []
                elif pending_reasoning:
                    converted_reasoning = self._reasoning_items_to_chatml(
                        pending_reasoning,
                        provider=provider,
                        api_mode=api_mode,
                        reasoning_codec=reasoning_codec,
                    )
                    if converted_reasoning is not None:
                        messages.append(converted_reasoning)
                    pending_reasoning = []
                messages.append(converted)
                continue
        if pending_reasoning:
            converted_reasoning = self._reasoning_items_to_chatml(
                pending_reasoning,
                provider=provider,
                api_mode=api_mode,
                reasoning_codec=reasoning_codec,
            )
            if converted_reasoning is not None:
                messages.append(converted_reasoning)
        return messages

    _chatml_projector = to_chatml

    def to_responses_input(  # noqa: C901
        self,
        *,
        provider: str = "openai",
        api_mode: str = "responses",
        reasoning_codec: ReasoningCodec | None = None,
        native_tools: bool = True,
        reasoning_updates: bool = False,
    ) -> List[dict[str, Any]]:
        result: List[dict[str, Any]] = []
        simple, items = self._projection_items(provider, api_mode, reasoning_codec)
        if (
            simple
            and reasoning_codec is not None
            and _project_map_prefix is not None
            and type(self._owned_items) is list
            and len(self._owned_items) >= _MIN_NATIVE_RESPONSES_ITEMS
        ):
            rules = (
                _RESPONSES_FIELDS if reasoning_updates else _RESPONSES_WITHOUT_UPDATES
            )
            consumed, result = _project_map_prefix(self._owned_items, "type", rules)
            if consumed == len(self._owned_items):
                return result
            # Resume on the original bounded iterator. The prefix may have
            # consumed turns and reasoning without producing output rows.
            items = islice(items, consumed, None)
        for stored_item in items:
            item = stored_item
            if simple and item["type"] == "message":
                result.append(
                    {
                        "type": "message",
                        "role": item["role"],
                        "content": item["content"],
                    }
                )
                continue
            adapter = None if simple else history_adapter(item)
            if adapter is not None:
                if (
                    native_tools
                    and provider == adapter.provider
                    and api_mode == adapter.api_mode
                ):
                    result.append(
                        {
                            key: copy_history(value)
                            for key, value in item.items()
                            if key not in {"item_id", "metadata"}
                        }
                    )
                    continue
                item = adapter.project_history(item)
            item_type = item.get("type")
            if item_type == "turn":
                continue
            if item_type == "model_configuration":
                has_prior_response = any(
                    prior.get("role") == "assistant"
                    or prior.get("type") in {"function_call", "reasoning"}
                    for prior in result
                )
                if reasoning_updates and has_prior_response:
                    update = {
                        "type": "configuration_update",
                        "reasoning": {"effort": item["reasoning_effort"]},
                    }
                    if result and result[-1].get("type") == "configuration_update":
                        result[-1] = update
                    else:
                        result.append(update)
                continue
            if item_type == "reasoning":
                # Verified built-in Responses codecs only replay provider state.
                # Standalone conversion still needs the text or summary.
                if (
                    simple
                    and reasoning_codec is not None
                    and item.get("provider_state") is None
                ):
                    continue
                converted_reasoning = self._reasoning_item_to_responses(
                    self._safe_copy(item) if simple else item,
                    provider=provider,
                    api_mode=api_mode,
                    reasoning_codec=reasoning_codec,
                )
                if converted_reasoning is not None:
                    result.append(converted_reasoning)
                continue

            if item_type in {"tool_search_call", "tool_search_output"}:
                state = self._provider_state_mapping(item, provider, api_mode)
                if state is not None:
                    result.append(state)
                continue

            if item_type == "function_call":
                response_item = (
                    self._provider_state_mapping(
                        item,
                        provider,
                        api_mode,
                    )
                    or {}
                )
                response_item.update(
                    {
                        "type": "function_call",
                        "call_id": item.get("call_id") or item.get("id"),
                        "name": item.get("name"),
                        "arguments": item.get("arguments") or "{}",
                    }
                )
                if item.get("id") is not None:
                    response_item["id"] = item.get("id")
                if item.get("status") is not None:
                    response_item["status"] = item.get("status")
                result.append(response_item)
                continue

            if item_type == "function_call_output":
                response_item = {
                    "type": "function_call_output",
                    "call_id": item.get("call_id"),
                    "output": self._normalize_tool_output(item.get("output")),
                }
                if item.get("id") is not None:
                    response_item["id"] = item.get("id")
                status = item.get("status")
                if status == "interrupted":
                    status = "incomplete"
                if status is not None:
                    response_item["status"] = status
                result.append(response_item)
                continue

            if item_type == "message":
                role = item.get("role")
                if role in {"user", "assistant", "system", "developer"}:
                    native_state = self._provider_state_mapping(
                        item, provider, api_mode
                    )
                    if native_state is None:
                        native_state = {}
                        content = self._normalize_message_content_for_responses(
                            item.get("content")
                        )
                    else:
                        content = copy_history(item.get("content"))
                    native_state["type"] = "message"
                    native_state["role"] = role
                    native_state["content"] = content
                    if item.get("phase") is not None:
                        native_state["phase"] = item.get("phase")
                    result.append(native_state)
                else:
                    result.append(copy_history(item))
                continue

            role = item.get("role")
            if role == "assistant" and item.get("tool_calls"):
                tool_calls = item.get("tool_calls", [])
                for call in tool_calls:
                    if not isinstance(call, Mapping):
                        continue
                    function = call.get("function", {})
                    if not isinstance(function, Mapping):
                        continue
                    result.append(
                        {
                            "type": "function_call",
                            "call_id": call.get("id"),
                            "name": function.get("name"),
                            "arguments": function.get("arguments") or "{}",
                        }
                    )
                content = item.get("content")
                if content not in (None, "", []):
                    result.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": self._normalize_message_content_for_responses(
                                content
                            ),
                        }
                    )
                continue

            if role in {"user", "assistant", "system", "developer"}:
                result.append(self._chatml_message_to_response(item))
                continue

            if role == "tool":
                call_id = item.get("tool_call_id")
                output = self._normalize_tool_output(item.get("content"))
                result.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": output,
                    }
                )
                continue

            if item_type:
                converted = copy_history(item)
                converted.pop("item_id", None)
                converted.pop("metadata", None)
                result.append(converted)
                continue

            result.append(self._chatml_message_to_response(item))

        return result

    def _last_turn_id(self) -> str | None:
        """Return the id of the latest started turn without deriving all turns."""
        index = self._last_turn_start()
        return self._owned_items[index]["turn_id"] if index is not None else None

    def _to_state(self) -> Mapping[str, Any]:
        if (
            type(self) is ChatMessages
            and self._safe_copy is ChatMessages._safe_copy_implementation
        ):
            items = self._safe_copy(self._owned_items, timeline=self._prefix)
        else:
            items = self._safe_copy(self._owned_items)
        return self._state_with_items(items)

    _snapshot_implementation = _to_state

    def _state_with_items(self, items):
        """Detach control metadata while leaving item ownership to the caller."""
        metadata = self._safe_copy(self.metadata)
        pack_context_anchors(items, metadata)
        return {
            "items": items,
            "metadata": metadata,
            "thread_id": self.thread_id,
            "namespace": self.namespace,
        }

    _state_builder = _state_with_items

    def _replace_from(self, source: ChatMessages) -> None:
        """Publish a staged conversation without copying its snapshot twice."""
        if (
            type(source) is ChatMessages
            and type(self) is ChatMessages
            and getattr(source._to_state, "__func__", None) is ChatMessages._to_state
        ):
            # _to_state already detached the mutable items and metadata.
            self._hydrate_state(source._to_state(), take_ownership=True)
        else:
            self._hydrate_state(source._to_state())

    def _hydrate_state(
        self,
        state: Mapping[str, Any],
        *,
        take_ownership: bool = False,
        _verified_ids: bool = False,
    ) -> None:
        """Restore a timeline, copying borrowed state by default.

        Only a freshly decoded, exclusively owned snapshot can be transferred.
        Assigning legacy IDs below can mutate its items even during hydration.
        """
        if not isinstance(state, Mapping):
            return

        items = state.get("items")
        restored_items = items
        if isinstance(items, list) and not take_ownership:
            restored_items = self._safe_copy(items)
        metadata = state.get("metadata")
        if take_ownership and type(metadata) is dict:
            restored_metadata = metadata
        elif isinstance(metadata, Mapping):
            restored_metadata = self._safe_copy(dict(metadata))
        else:
            restored_metadata = {}
        unpack_context_anchors(restored_items, restored_metadata)

        persisted_thread_id = state.get("thread_id")
        if isinstance(persisted_thread_id, str) and persisted_thread_id:
            self.thread_id = persisted_thread_id

        persisted_namespace = state.get("namespace")
        if isinstance(persisted_namespace, str) and persisted_namespace:
            self.namespace = persisted_namespace

        if isinstance(items, list):
            native_ids = (
                getattr(self._restore_item_ids, "__func__", None)
                is ChatMessages._native_restore_ids
            )
            unique = _verified_ids and take_ownership and native_ids
            if not unique:
                unique = self._restore_item_ids(restored_items) is True and native_ids
            # A transferred store snapshot has no live borrowers. A custom
            # copy operation, in contrast, may have preserved caller aliases.
            exclusive = take_ownership and type(restored_items) is list
            self._prefix = HistoryPrefix(
                exclusive=exclusive,
                unique_ids_through=len(restored_items) if exclusive and unique else 0,
            )
            self._shared_count = 0
            self._owned_items = restored_items
        self.metadata = restored_metadata

    _hydrate_implementation = _hydrate_state

    def _restore_item_ids(self, items: list[dict[str, Any]]) -> bool:
        """Repair legacy IDs and report whether all IDs are plain and unique."""
        if _unique_strings is not None and _unique_strings(items, "item_id"):
            return True
        seen_ids: set[str] = set()
        plain = True
        for index, item in enumerate(items):
            if type(item) is not dict:
                plain = False
                if not isinstance(item, dict):
                    continue
            item_id = item.get("item_id")
            if not isinstance(item_id, str) or not item_id:
                item_id = legacy_item_id(
                    namespace=self.namespace,
                    thread_id=self.thread_id,
                    index=index,
                    item=item,
                )
                item["item_id"] = item_id
            if item_id in seen_ids:
                raise ValueError(f"Duplicate ChatMessages item_id `{item_id}`.")
            seen_ids.add(item_id)
            if type(item_id) is not str:
                plain = False
        return plain

    _native_restore_ids = _restore_item_ids

    def _chatml_message_to_response(self, message: Mapping[str, Any]) -> dict[str, Any]:
        role = message.get("role")
        content = message.get("content")

        tool_calls = message.get("tool_calls")
        if role == "assistant" and tool_calls:
            converted_calls = []
            for call in tool_calls:
                if not isinstance(call, Mapping):
                    continue
                function = call.get("function", {})
                if not isinstance(function, Mapping):
                    continue
                converted_calls.append(
                    {
                        "type": "function_call",
                        "call_id": call.get("id"),
                        "name": function.get("name"),
                        "arguments": function.get("arguments") or "{}",
                    }
                )
            if len(converted_calls) == 1:
                return converted_calls[0]
            return {
                "type": "message",
                "role": "assistant",
                "content": self._normalize_message_content_for_responses(content),
            }

        return {
            "type": "message",
            "role": role,
            "content": self._normalize_message_content_for_responses(content),
        }

    def _normalize_message_content_for_responses(self, content: Any):  # noqa: C901
        if content is None:
            return ""

        if isinstance(content, str):
            return content

        if isinstance(content, Mapping):
            content = [content]

        if not isinstance(content, list):
            return str(content)

        normalized = []
        for part in content:
            if not isinstance(part, Mapping):
                normalized.append({"type": "input_text", "text": str(part)})
                continue

            part_type = part.get("type")
            if part_type == "text":
                normalized.append({"type": "input_text", "text": part.get("text", "")})
                continue
            if part_type == "output_text":
                normalized.append({"type": "input_text", "text": part.get("text", "")})
                continue

            if part_type == "image_url":
                image_url = part.get("image_url", {})
                if isinstance(image_url, Mapping):
                    converted: dict[str, Any] = {
                        "type": "input_image",
                        "image_url": image_url.get("url"),
                    }
                    if image_url.get("detail") is not None:
                        converted["detail"] = image_url.get("detail")
                    normalized.append(converted)
                continue

            if part_type == "file":
                file_item = part.get("file", {})
                if isinstance(file_item, Mapping):
                    converted = {"type": "input_file"}
                    for key in ("file_id", "file_url", "file_data", "filename"):
                        if file_item.get(key) is not None:
                            converted[key] = file_item.get(key)
                    normalized.append(converted)
                continue

            if part_type == "audio_url":
                converted_audio = self._audio_url_to_input_audio(part)
                if converted_audio is not None:
                    normalized.append(converted_audio)
                else:
                    normalized.append(copy_history(dict(part)))
                continue

            if part_type in {"input_text", "input_image", "input_file", "input_audio"}:
                normalized.append(copy_history(dict(part)))
                continue

            normalized.append(copy_history(dict(part)))

        return normalized

    def _normalize_tool_output(self, output: Any):  # noqa: C901
        if output is None:
            return ""

        if isinstance(output, str):
            return output

        if isinstance(output, Mapping):
            output_type = output.get("type")
            if output_type in {
                "input_text",
                "input_image",
                "input_file",
                "input_audio",
            }:
                return [copy_history(dict(output))]
            if output_type == "text":
                return [{"type": "input_text", "text": output.get("text", "")}]
            if output_type == "image_url":
                image_url = output.get("image_url", {})
                if isinstance(image_url, Mapping):
                    item: dict[str, Any] = {
                        "type": "input_image",
                        "image_url": image_url.get("url"),
                    }
                    if image_url.get("detail") is not None:
                        item["detail"] = image_url.get("detail")
                    return [item]
            if output_type == "file":
                file_item = output.get("file", {})
                if isinstance(file_item, Mapping):
                    item = {"type": "input_file"}
                    for key in ("file_id", "file_url", "file_data", "filename"):
                        if file_item.get(key) is not None:
                            item[key] = file_item.get(key)
                    return [item]
            if output_type == "audio_url":
                converted_audio = self._audio_url_to_input_audio(output)
                if converted_audio is not None:
                    return [converted_audio]
            return msgspec_dumps(output)

        if isinstance(output, list):
            converted_list: list[Any] = []
            for part in output:
                if isinstance(part, Mapping):
                    part_type = part.get("type")
                    if part_type in {
                        "input_text",
                        "input_image",
                        "input_file",
                        "input_audio",
                    }:
                        converted_list.append(copy_history(dict(part)))
                        continue
                    if part_type == "text":
                        converted_list.append(
                            {
                                "type": "input_text",
                                "text": part.get("text", ""),
                            }
                        )
                        continue
                    if part_type == "image_url":
                        image_url = part.get("image_url", {})
                        if isinstance(image_url, Mapping):
                            item = {
                                "type": "input_image",
                                "image_url": image_url.get("url"),
                            }
                            if image_url.get("detail") is not None:
                                item["detail"] = image_url.get("detail")
                            converted_list.append(item)
                            continue
                    if part_type == "file":
                        file_item = part.get("file", {})
                        if isinstance(file_item, Mapping):
                            item = {"type": "input_file"}
                            for key in ("file_id", "file_url", "file_data", "filename"):
                                if file_item.get(key) is not None:
                                    item[key] = file_item.get(key)
                            converted_list.append(item)
                            continue
                    if part_type == "audio_url":
                        converted_audio = self._audio_url_to_input_audio(part)
                        if converted_audio is not None:
                            converted_list.append(converted_audio)
                            continue
                converted_list.append({"type": "input_text", "text": str(part)})
            return converted_list

        return str(output)

    def _response_part_to_chatml(
        self, part: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        part_type = part.get("type")
        if part_type in {"text", "image_url", "video_url", "file", "audio_url"}:
            return copy_history(dict(part))
        if part_type in ("output_text", "input_text"):
            return {"type": "text", "text": part.get("text", "")}
        if part_type == "input_image":
            image_item: dict[str, Any] = {"url": part.get("image_url")}
            if part.get("detail") is not None:
                image_item["detail"] = part.get("detail")
            return {"type": "image_url", "image_url": image_item}
        if part_type == "input_file":
            file_item = {
                key: part.get(key)
                for key in ("file_id", "file_url", "file_data", "filename")
                if part.get(key) is not None
            }
            return {"type": "file", "file": file_item}
        if part_type == "input_audio":
            input_audio = part.get("input_audio")
            if isinstance(input_audio, Mapping):
                return {"type": "input_audio", "input_audio": dict(input_audio)}
        return None

    def _response_message_to_chatml(
        self,
        message: Mapping[str, Any],
        *,
        provider: str | None = None,
        api_mode: str = "chat_completions",
    ) -> dict[str, Any] | None:
        role = message.get("role")
        content = message.get("content", [])
        if role not in {"user", "assistant", "system", "developer"}:
            return None

        if isinstance(content, str):
            converted = {"role": role, "content": content}
            return self._merge_provider_state(converted, message, provider, api_mode)

        if not isinstance(content, list):
            converted = {"role": role, "content": str(content)}
            return self._merge_provider_state(converted, message, provider, api_mode)

        chat_content: list[dict[str, Any]] = []
        for part in content:
            if not isinstance(part, Mapping):
                continue
            converted = self._response_part_to_chatml(part)
            if converted is not None:
                chat_content.append(converted)

        if len(chat_content) == 1 and chat_content[0].get("type") == "text":
            converted = {"role": role, "content": chat_content[0].get("text")}
            return self._merge_provider_state(converted, message, provider, api_mode)
        if not chat_content:
            converted = {"role": role, "content": ""}
            return self._merge_provider_state(converted, message, provider, api_mode)
        converted = {"role": role, "content": chat_content}
        return self._merge_provider_state(converted, message, provider, api_mode)

    def _normalize_item(self, item: Mapping[str, Any]) -> List[dict[str, Any]]:
        normalized = copy_history_mapping(item, owner=self._prefix)
        return self._normalize_detached_item(normalized)

    def _normalize_detached_item(  # noqa: C901
        self, normalized: dict[str, Any]
    ) -> List[dict[str, Any]]:
        item_type = normalized.get("type")

        if item_type == "model_configuration":
            effort = normalized.get("reasoning_effort")
            if not isinstance(effort, str) or not effort.strip():
                raise TypeError("`reasoning_effort` must be a non-empty string")
            normalized["reasoning_effort"] = effort.strip()
            return [normalized]

        if item_type == "reasoning":
            text = self._extract_reasoning_content(normalized)
            summary = normalized.get("summary")
            provider_state = normalized.get("provider_state")
            if text is None and summary is None and provider_state is None:
                return []
            for field in _LEGACY_REASONING_FIELDS:
                normalized.pop(field, None)
            normalized["role"] = normalized.get("role", "assistant")
            if text is not None:
                normalized["text"] = text
            return [normalized]

        if item_type in _PASSTHROUGH_ITEMS:
            return [normalized]

        role = normalized.get("role")
        if role == "assistant":
            item_attrs = {
                key: normalized[key] for key in ("metadata",) if key in normalized
            }
            reasoning_content = self._extract_reasoning_content(normalized)
            tool_calls = normalized.pop("tool_calls", None)
            if reasoning_content:
                for field in ("reasoning_content", "reasoning_text", "think"):
                    normalized.pop(field, None)
            result: list[dict[str, Any]] = []
            if reasoning_content:
                result.append(
                    {
                        "type": "reasoning",
                        "role": "assistant",
                        "text": reasoning_content,
                        **item_attrs,
                    }
                )
            content = normalized.pop("content", None)
            normalized.pop("role", None)
            if content not in (None, "", []):
                result.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": content,
                        **normalized,
                    }
                )
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    if not isinstance(call, Mapping):
                        continue
                    function = call.get("function")
                    if not isinstance(function, Mapping):
                        continue
                    result.append(
                        {
                            "type": "function_call",
                            "call_id": call.get("id"),
                            "name": function.get("name"),
                            "arguments": function.get("arguments") or "{}",
                            **item_attrs,
                        }
                    )
            return result or [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "" if content is None else content,
                    **normalized,
                }
            ]

        if role == "tool":
            return [
                {
                    "type": "function_call_output",
                    "call_id": normalized.get("tool_call_id"),
                    "output": normalized.get("content"),
                    **{
                        key: normalized[key]
                        for key in ("metadata",)
                        if key in normalized
                    },
                }
            ]

        if role in {"user", "system", "developer"}:
            normalized.pop("role", None)
            content = normalized.pop("content", None)
            return [
                {
                    "type": "message",
                    "role": role,
                    "content": content,
                    **normalized,
                }
            ]

        return [normalized]

    _native_normalize = _normalize_item
    _native_detached = _normalize_detached_item
    _native_assign_ids = _assign_item_ids

    def _extract_reasoning_content(self, item: Mapping[str, Any]) -> str | None:
        for field in ("text", "reasoning_content", "reasoning_text", "think"):
            value = item.get(field)
            if isinstance(value, str) and value:
                return value

        if item.get("type") == "reasoning":
            content = item.get("content")
            if isinstance(content, str) and content:
                return content
            if isinstance(content, list):
                chunks: List[str] = []
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    text = part.get("text")
                    if isinstance(text, str) and text:
                        chunks.append(text)
                if chunks:
                    return "".join(chunks)

        return None

    _stream_extractor = _extract_reasoning_content

    def _derive_turns(self, *, start: int = 0) -> List[dict[str, Any]]:
        turns: list[dict[str, Any]] = []
        by_id: dict[str, dict[str, Any]] = {}
        detached = (
            type(self) is ChatMessages
            and self._safe_copy is ChatMessages._safe_copy_implementation
        )
        status_by_event = {
            "pause": "paused",
            "complete": "completed",
            "fail": "failed",
            "interrupt": "interrupted",
        }
        for item_index in range(start, len(self._owned_items)):
            item = self._owned_items[item_index]
            if item.get("type") != "turn":
                continue
            turn_id = item.get("turn_id")
            event = item.get("event")
            if not isinstance(turn_id, str) or not isinstance(event, str):
                continue
            if event != "start" and turn_id not in by_id:
                continue
            copied = copy_history_tree(item) if detached else None
            if copied is None:
                detached = False
                copied = self._safe_copy(item)
            if event == "start":
                turn = {
                    "turn_id": turn_id,
                    "index": item.get("index", len(turns)),
                    "thread_id": item.get("thread_id", self.thread_id),
                    "namespace": item.get("namespace", self.namespace),
                    "started_at": item.get("timestamp"),
                    "ended_at": None,
                    "status": "in_progress",
                    "start_item_index": item_index,
                    "end_item_index": None,
                    "events": [copied],
                }
                turns.append(turn)
                by_id[turn_id] = turn
                continue
            turn = by_id[turn_id]
            turn["events"].append(copied)
            if event == "resume":
                turn["status"] = "in_progress"
                turn["ended_at"] = None
                turn["end_item_index"] = None
            elif event in status_by_event:
                turn["status"] = status_by_event[event]
                turn["ended_at"] = item.get("timestamp")
                turn["end_item_index"] = item_index
        # Only the event lists and turn dictionaries were built here. Legacy
        # records may also have mutable timestamps, indices or scope fields.
        if detached and all(
            _history_scalar(value)
            for turn in turns
            for key, value in turn.items()
            if key != "events"
        ):
            return turns
        return copy_history(turns)

    @staticmethod
    def _is_assistant_trajectory_item(item: Mapping[str, Any]) -> bool:
        return item.get("role") == "assistant" or item.get("type") in {
            "reasoning",
            "function_call",
        }

    def _reasoning_items_to_chatml(
        self,
        items: Iterable[Mapping[str, Any]],
        *,
        provider: str | None = None,
        api_mode: str = "chat_completions",
        reasoning_codec: ReasoningCodec | None = None,
    ) -> dict[str, Any] | None:
        reasoning_items = list(items)
        if not reasoning_items:
            return None
        role = reasoning_items[-1].get("role", "assistant")
        message: dict[str, Any] = {"role": role}
        self._apply_reasoning_items_to_chatml(
            message,
            reasoning_items,
            provider,
            api_mode,
            reasoning_codec,
        )
        return message if len(message) > 1 else None

    def _apply_reasoning_items_to_chatml(
        self,
        message: dict[str, Any],
        items: Iterable[Mapping[str, Any]],
        provider: str | None,
        api_mode: str,
        reasoning_codec: ReasoningCodec | None,
    ) -> None:
        items = list(items)
        if reasoning_codec is not None and provider is not None:
            message.update(
                reasoning_codec.encode_chat_message(
                    items,
                    provider=provider,
                    api_mode=api_mode,
                )
            )
            return

        reasoning_chunks: list[str] = []
        for item in items:
            reasoning_content = self._extract_reasoning_content(item)
            if reasoning_content is None and isinstance(item.get("summary"), str):
                reasoning_content = item["summary"]
            if reasoning_content is not None:
                reasoning_chunks.append(reasoning_content)
        if reasoning_chunks:
            message["reasoning_content"] = "".join(reasoning_chunks)

    def _provider_state_mapping(
        self,
        item: Mapping[str, Any],
        provider: str | None,
        api_mode: str | None = None,
    ) -> dict[str, Any] | None:
        provider_state = item.get("provider_state")
        if (
            provider is None
            or provider_state is None
            or not isinstance(provider_state, Mapping)
            or provider_state.get("provider") != provider
            or (
                provider_state.get("api_mode") is not None
                and provider_state.get("api_mode") != api_mode
            )
        ):
            return None
        data = provider_state.get("data")
        if not isinstance(data, Mapping):
            return None
        return self._safe_copy(dict(data))

    def _merge_provider_state(
        self,
        converted: dict[str, Any],
        item: Mapping[str, Any],
        provider: str | None,
        api_mode: str | None = None,
    ) -> dict[str, Any]:
        if provider is None or (type(item) is dict and "provider_state" not in item):
            return converted
        merged = self._provider_state_mapping(item, provider, api_mode) or {}
        merged.update(converted)
        return merged

    def _reasoning_item_to_responses(
        self,
        item: Mapping[str, Any],
        *,
        provider: str,
        api_mode: str,
        reasoning_codec: ReasoningCodec | None,
    ) -> dict[str, Any] | None:
        if reasoning_codec is not None:
            return reasoning_codec.encode_responses_item(
                item,
                provider=provider,
                api_mode=api_mode,
            )

        # Backwards-compatible standalone conversion. Model providers always
        # supply a codec and therefore use their explicit replay contract.
        reasoning_content = self._extract_reasoning_content(item)
        provider_state = item.get("provider_state")
        if isinstance(provider_state, Mapping):
            if provider_state.get("provider") == provider and provider_state.get(
                "api_mode"
            ) in {None, api_mode}:
                data = provider_state.get("data")
                if isinstance(data, Mapping):
                    response_item = self._safe_copy(dict(data))
                    if "summary" not in response_item:
                        summary = item.get("summary")
                        if isinstance(summary, str) and summary:
                            response_item["summary"] = [
                                {"type": "summary_text", "text": summary}
                            ]
                    return response_item
        if reasoning_content is None:
            summary = item.get("summary")
            reasoning_content = summary if isinstance(summary, str) else None
        if reasoning_content is None:
            return None
        role = item.get("role", "assistant")
        return {
            "type": "message",
            "role": role,
            "content": self._normalize_message_content_for_responses(reasoning_content),
        }

    @staticmethod
    def _iter_media_sources(media_sources: Any) -> List[Any]:
        if media_sources is None:
            return []
        if isinstance(media_sources, list):
            return media_sources
        return [media_sources]

    @classmethod
    def _build_media_input_sync(
        cls,
        media_type: str,
        media_source: Any,
        image_block_kwargs: Mapping[str, Any],
        video_block_kwargs: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if isinstance(media_source, Mapping):
            return copy_history(dict(media_source))

        if isinstance(media_source, MediaType):
            return media_source()

        if not isinstance(media_source, str):
            return None

        if media_type == "image":
            return Image(media_source, **image_block_kwargs)()
        if media_type == "audio":
            return Audio(media_source)()
        if media_type == "video":
            is_url = media_source.startswith("http")
            return Video(media_source, force_encode=not is_url, **video_block_kwargs)()
        if media_type == "file":
            return File(media_source)()
        return None

    @classmethod
    async def _build_media_input_async(
        cls,
        media_type: str,
        media_source: Any,
        image_block_kwargs: Mapping[str, Any],
        video_block_kwargs: Mapping[str, Any],
    ) -> dict[str, Any] | None:
        if isinstance(media_source, Mapping):
            return copy_history(dict(media_source))

        if isinstance(media_source, MediaType):
            return await media_source.acall()

        if not isinstance(media_source, str):
            return None

        if media_type == "image":
            return await Image(media_source, **image_block_kwargs).acall()
        if media_type == "audio":
            return await Audio(media_source).acall()
        if media_type == "video":
            is_url = media_source.startswith("http")
            return await Video(
                media_source, force_encode=not is_url, **video_block_kwargs
            ).acall()
        if media_type == "file":
            return await File(media_source).acall()
        return None

    def _audio_url_to_input_audio(
        self, audio_part: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        audio_url = audio_part.get("audio_url")
        if not isinstance(audio_url, Mapping):
            return None

        url = audio_url.get("url")
        if not isinstance(url, str):
            return None

        marker = ";base64,"
        if not url.startswith("data:audio/") or marker not in url:
            return None

        header, audio_data = url.split(marker, 1)
        audio_format = "mp3"
        header_tokens = header.split("/")
        if len(header_tokens) > 1 and header_tokens[1]:
            audio_format = header_tokens[1]
            if ";" in audio_format:
                audio_format = audio_format.split(";", 1)[0]

        return {
            "type": "input_audio",
            "input_audio": {"data": audio_data, "format": audio_format},
        }

    @staticmethod
    def _safe_copy(value: Any, *, timeline: HistoryPrefix | None = None) -> Any:
        try:
            if timeline is None:
                return copy_history(value)
            return copy_history(value, timeline=timeline)
        except Exception:
            return str(value)

    _safe_copy_implementation = _safe_copy
