"""Read-only pages of the durable conversation timeline."""

from itertools import islice
from typing import Any, Callable, Iterable, Mapping

import msgspec

from msgflux._private.chat_items import legacy_item_id


def _supports_chatml(reader):
    """Opt native readers into projection without changing third-party calls."""
    reader._supports_chatml = True
    return reader


def _projection_options(reader, enabled):
    if enabled and getattr(reader, "_supports_chatml", False) is True:
        return {"_chatml": True}
    return {}


class HistoryPage(msgspec.Struct, frozen=True):
    items: tuple[Mapping[str, Any], ...]
    at_item_id: str | None = None


def validate_history_window(limit, at_item_id=None):
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    if at_item_id is not None and (
        not isinstance(at_item_id, str) or not at_item_id or limit is None
    ):
        raise ValueError("at_item_id must be a nonempty item ID used with limit")


def history_before(items, at_item_id):
    """Position a newest-first iterator immediately after the cursor."""
    items = iter(items)
    if at_item_id is not None:
        for item in items:
            if item.get("item_id") == at_item_id:
                break
        else:
            raise ValueError("at_item_id no longer exists in this thread's history")
    return items


# Bound raw buffers and switch to single reads near the page boundary.
_MIN_HISTORY_BATCH = 8
_MAX_HISTORY_BATCH = 32


def _starts_turn(item):
    return item.get("role") == "user" and item.get("type") in {None, "message"}


def _take_batch(items, remaining, skip_turns):
    batch = list(islice(items, min(remaining, _MAX_HISTORY_BATCH)))
    if not batch:
        return None
    if skip_turns:
        # An all-marker batch is empty, not the end of the timeline.
        return [entry for entry in batch if entry.get("turn") is not True]
    return batch


def recent_history(
    items: Iterable[Mapping[str, Any]],
    limit: int,
    *,
    skip_turns: bool = False,
    restore: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    restore_batch: Callable[[list[Mapping[str, Any]]], Iterable[Mapping[str, Any]]]
    | None = None,
) -> HistoryPage:
    """Consume newest-first items, keeping whole user-initiated turns."""
    page = []
    turns = 0
    boundary = None
    if restore_batch is not None:
        items = iter(items)
        while limit - turns >= _MIN_HISTORY_BATCH:
            # One occurrence can start at most one turn. Even if every
            # occurrence is a user message, all these rows belong to the page.
            batch = _take_batch(items, limit - turns, skip_turns)
            if batch is None:
                return HistoryPage(tuple(reversed(page)))
            for item in restore_batch(batch):
                if _starts_turn(item):
                    turns += 1
                    boundary = item["item_id"]
                page.append(item)
    for entry in items:
        if turns == limit:
            return HistoryPage(tuple(reversed(page)), boundary)
        # One older entry proves there is another page. Only materialize
        # payloads after that check, so the next page can stay on disk.
        # Hidden markers still prove that a page exists beyond this cursor.
        if skip_turns and entry.get("turn") is True:
            continue
        item = restore(entry) if restore is not None else entry
        if _starts_turn(item):
            turns += 1
            boundary = item["item_id"]
        page.append(item)
    return HistoryPage(tuple(reversed(page)))


def restored_history_items(state, namespace, thread_id):
    messages = (state or {}).get("messages") or {}
    items = messages.get("items") or ()
    for index in range(len(items) - 1, -1, -1):
        item = items[index]
        if not isinstance(item, Mapping):
            continue
        item_id = item.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            item = {
                **item,
                "item_id": legacy_item_id(
                    namespace=namespace, thread_id=thread_id, index=index, item=item
                ),
            }
        yield item
