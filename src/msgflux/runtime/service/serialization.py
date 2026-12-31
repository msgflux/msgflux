"""Convert runtime presentation state to portable service records."""

from collections.abc import Mapping
from typing import Any

import msgspec

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores.history import HistoryPage
from msgflux.runtime.event_hub import ThreadSnapshot
from msgflux.runtime.events import ExecutionEvent
from msgflux.runtime.service.records import EventRecord, SnapshotRecord

try:
    from msgspec_ext.json_guard import eligible as _native_eligible
except ImportError:
    _native_eligible = None

try:
    from msgspec_ext.json_guard import json_size_step as _json_size_step
    from msgspec_ext.json_guard import json_utf8_blocks as _json_utf8_blocks
except ImportError:
    _json_size_step = None
    _json_utf8_blocks = None

_SNAPSHOT_MINIMUM = 512
_SNAPSHOT_BLOCK_BYTES = 64 * 1024


def _snapshot_parts(snapshot: ThreadSnapshot):
    """Return exact snapshot JSON parts, or None for the portable fallback."""
    history = snapshot.messages
    if (
        _json_utf8_blocks is None
        or _json_size_step is None
        or type(history) is not ChatMessages
    ):
        return None
    messages = history._native_observer_chatml_parts(_SNAPSHOT_MINIMUM)
    if messages is None:
        return None
    prefix = (
        b'{"thread_id":'
        + msgspec.json.encode(snapshot.thread_id)
        + b',"namespace":'
        + msgspec.json.encode(snapshot.namespace)
        + b',"messages":'
    )
    suffix = (
        b',"active_runs":'
        + encode_json(_portable(snapshot.active_runs, enc_hook=_encode_snapshot_value))
        + b',"running_tools":'
        + encode_json(
            _portable(snapshot.running_tools, enc_hook=_encode_snapshot_value)
        )
        + b',"background_tasks":'
        + encode_json(
            _portable(snapshot.background_tasks, enc_hook=_encode_snapshot_value)
        )
        + b',"approvals":'
        + encode_json(_portable(snapshot.approvals, enc_hook=_encode_snapshot_value))
        + b',"version":1}'
    )
    return (prefix, *messages, suffix)


def _parts_size(parts) -> int | None:
    index = offset = total = 0
    count = len(parts)
    while index < count:
        step = _json_size_step(parts, index, offset, 1 << 60)
        if step is None:
            return None
        next_index, next_offset, length = step
        if next_index == index and next_offset == offset and not length:
            return None
        index, offset = next_index, next_offset
        total += length
    return total


def snapshot_block_iter(snapshot: ThreadSnapshot, block_size=_SNAPSHOT_BLOCK_BYTES):
    """Yield snapshot SSE payload blocks without building one full JSON bytes."""
    parts = _snapshot_parts(snapshot)
    if parts is None or _parts_size(parts) is None:
        return None
    return _json_utf8_blocks(parts, block_size)


try:
    from msgspec_ext.json_guard import unique_strings as _unique_strings
except ImportError:
    _unique_strings = None


def _encode_custom(value: Any) -> Any:
    if isinstance(value, ChatMessages):
        return value.to_chatml()
    raise TypeError(f"Unsupported service wire type: {type(value).__name__}")


def _encode_snapshot_value(value: Any) -> Any:
    if isinstance(value, (ChatMessages, HistoryPage)):
        page = value if isinstance(value, HistoryPage) else None
        messages = ChatMessages() if page is not None else value
        return messages.to_chatml(
            include_commentary=True,
            include_message_ids=True,
            _observer_items=page.items if page is not None else None,
        )
    return _encode_custom(value)


def encode_json(value: Any) -> bytes:
    """Encode a service value as JSON, including supported runtime types."""
    return msgspec.json.encode(value, enc_hook=_encode_custom)


def _portable(value: Any, *, enc_hook=_encode_custom) -> Any:
    return msgspec.json.decode(msgspec.json.encode(value, enc_hook=enc_hook))


def _plain_payload(value: Any) -> bool:
    # Empty exclusion range allows strings of any length.
    return _native_eligible is not None and _native_eligible(value, 1, 0)


def snapshot_record(snapshot: ThreadSnapshot) -> SnapshotRecord:
    """Project an in-process thread snapshot into its portable record."""
    history = snapshot.messages
    cursor = history.at_item_id if isinstance(history, HistoryPage) else None
    if isinstance(history, HistoryPage) or (
        _native_eligible is not None and isinstance(history, ChatMessages)
    ):
        history = _encode_snapshot_value(history)
    messages = (
        msgspec.to_builtins(history)
        if _plain_payload(history)
        else _portable(history, enc_hook=_encode_snapshot_value)
    )
    return SnapshotRecord(
        thread_id=snapshot.thread_id,
        namespace=snapshot.namespace,
        messages=tuple(messages) if messages is not None else None,
        active_runs=tuple(_portable(snapshot.active_runs)),
        running_tools=tuple(_portable(snapshot.running_tools)),
        background_tasks=tuple(_portable(snapshot.background_tasks)),
        approvals=tuple(_portable(snapshot.approvals)),
        at_item_id=cursor if cursor is not None else msgspec.UNSET,
    )


def encode_snapshot(snapshot: ThreadSnapshot) -> bytes:
    """Encode a snapshot without materializing an intermediate JSON copy.

    The schema still supplies the wire version and validates the portable
    record. Plain observer histories project directly into JSON blocks; all
    other snapshots retain the portable msgspec conversion path.
    """
    parts = _snapshot_parts(snapshot)
    if parts is not None:
        size = _parts_size(parts)
        if size is not None:
            blocks = _json_utf8_blocks(parts, size)
            try:
                return next(blocks)
            except (StopIteration, UnicodeEncodeError):
                pass
    history = snapshot.messages
    if isinstance(history, HistoryPage):
        snapshot = msgspec.structs.replace(
            snapshot, messages=_encode_snapshot_value(history)
        )
    values = msgspec.to_builtins(
        snapshot, str_keys=True, enc_hook=_encode_snapshot_value
    )
    if isinstance(history, HistoryPage) and history.at_item_id is not None:
        values["at_item_id"] = history.at_item_id
    record = msgspec.convert(values, type=SnapshotRecord)
    return encode_json(record)


def event_record(event: ExecutionEvent) -> EventRecord:
    """Project an in-process execution event into its portable record."""
    return _event_record(event, _portable(event.data))


def _encode_event(event: ExecutionEvent) -> bytes:
    """Borrow plain event data only for the duration of synchronous encoding."""
    data = event.data
    return encode_json(
        _event_record(event, data if _plain_payload(data) else _portable(data))
    )


def _event_record(event: ExecutionEvent, data: Any) -> EventRecord:
    return EventRecord(
        type=event.type,
        timestamp=event.timestamp,
        data=data,
        run_id=event.run_id,
        source_path=event.source_path,
    )


__all__ = [
    "encode_json",
    "encode_snapshot",
    "event_record",
    "snapshot_block_iter",
    "snapshot_record",
]


_UNHANDLED_ANSWER = object()
_SECTION_END = object()
_MISSING = object()
_TEXT_PART_TYPES = {"text", "image_url", "video_url", "file", "audio_url"}


def _valid_checkpoint_items(items: list) -> bool:
    """Require the same stable item identities the hydration path validates."""
    if _unique_strings is not None and _unique_strings(items, "item_id"):
        return True
    seen = set()
    for item in items:
        if not isinstance(item, Mapping):
            return False
        item_id = item.get("item_id")
        if not isinstance(item_id, str) or not item_id or item_id in seen:
            return False
        seen.add(item_id)
    return True


def _message_content_answer(content) -> str | None | object:  # noqa: C901
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    converted = []
    for part in content:
        if not isinstance(part, Mapping):
            continue
        part_type = part.get("type")
        if part_type in _TEXT_PART_TYPES:
            converted.append((part_type, part.get("text", _MISSING)))
        elif part_type in {"output_text", "input_text"}:
            converted.append(("text", part.get("text", "")))
        elif part_type in {"input_image", "input_file"}:
            converted.append(("other", None))
        elif part_type == "input_audio" and isinstance(
            part.get("input_audio"), Mapping
        ):
            converted.append(("other", None))
    if len(converted) == 1 and converted[0][0] == "text":
        text = converted[0][1]
        # The projector can yield a None/non-string content here; the answer
        # scan skips that assistant record rather than returning it.
        return text if isinstance(text, str) else None
    if not converted:
        return ""
    pieces = []
    for part_type, value in converted:
        if part_type != "text":
            continue
        normalized = "" if value is _MISSING else value
        if not isinstance(normalized, str):
            return _UNHANDLED_ANSWER
        pieces.append(normalized)
    text = "".join(pieces)
    return text if text else None


def _plain_message_answer(item) -> str | None | object:
    """Read a normalized message tail without projecting the whole history."""
    role = item.get("role")
    if role == "user":
        return _SECTION_END
    if role == "assistant":
        return _message_content_answer(item.get("content", []))
    return None


def _scan_checkpoint_answer(items: list) -> str | None | object:
    """Fast tail scan for ordinary message checkpoints; signal fallback otherwise."""
    if not _valid_checkpoint_items(items):
        return _UNHANDLED_ANSWER
    for item in reversed(items):
        item_type = item.get("type")
        if item_type in {"turn", "model_configuration"}:
            continue
        if item_type == "message":
            answer = _plain_message_answer(item)
            if answer is _SECTION_END:
                return None
            if answer is not None:
                return answer
            continue
        if item_type == "function_call_output":
            continue
        return _UNHANDLED_ANSWER
    return None


def _projected_checkpoint_answer(checkpoint: dict) -> str | None:
    messages = ChatMessages()
    messages._hydrate_state(checkpoint["messages"])
    for message in reversed(messages.to_chatml()):
        if message.get("role") == "user":
            break
        if (
            message.get("role") != "assistant"
            or message.get("tool_calls")
            or message.get("phase") == "commentary"
        ):
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
                and part.get("type") in {"text", "output_text"}
            )
            if text:
                return text
    return None


def _silent_turn(checkpoint: dict) -> bool:
    state = checkpoint.get("messages")
    items = state.get("items") if isinstance(state, dict) else None
    if not isinstance(items, list) or not items:
        return False
    last = items[-1]
    if not isinstance(last, Mapping) or last.get("type") != "turn":
        return False
    metadata = last.get("metadata")
    return isinstance(metadata, Mapping) and metadata.get("silent") is True


def checkpoint_answer(checkpoint: dict) -> str | None:
    """Extract final assistant text, if present, from a completed checkpoint."""
    if _silent_turn(checkpoint):
        return None
    response_text = checkpoint.get("response_text")
    if isinstance(response_text, str):
        return response_text
    state = checkpoint.get("messages")
    if isinstance(state, dict):
        items = state.get("items")
        if isinstance(items, list):
            answer = _scan_checkpoint_answer(items)
            if answer is not _UNHANDLED_ANSWER:
                return answer
    return _projected_checkpoint_answer(checkpoint)
