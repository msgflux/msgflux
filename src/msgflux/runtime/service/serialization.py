"""Convert runtime presentation state to portable service records."""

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
    record. Container conversion preserves JSON representations while sharing
    immutable strings instead of decoding a second full history into memory.
    """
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


__all__ = ["encode_json", "encode_snapshot", "event_record", "snapshot_record"]


def checkpoint_answer(checkpoint: dict) -> str | None:
    """Extract final assistant text, if present, from a completed checkpoint."""
    response_text = checkpoint.get("response_text")
    if isinstance(response_text, str):
        return response_text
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
