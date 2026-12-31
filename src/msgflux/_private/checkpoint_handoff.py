"""One-shot reuse of the immutable rows validated before prompt admission."""

from __future__ import annotations

import sys
from contextvars import ContextVar

import msgspec

_HANDOFF_BYTES = 512 * 1024
# Reserve a tuple, its list slot and spare list capacity per occurrence.
_ENTRY_OVERHEAD = 96


class HistoryHandoff(msgspec.Struct):
    """At most one pending history per service, never one per idle session."""

    rows: list[tuple[str | bytes, str, bool]] = msgspec.field(default_factory=list)
    remaining: int = _HANDOFF_BYTES
    stamp: tuple | None = None

    def __repr__(self) -> str:
        return f"HistoryHandoff(rows={len(self.rows)})"

    @staticmethod
    def could_fit(count: int) -> bool:
        # Reserve a payload (JSON text or binary) and an occurrence ID.
        minimum = min(sys.getsizeof(""), sys.getsizeof(b""))
        return count * (minimum + sys.getsizeof("") + _ENTRY_OVERHEAD) < _HANDOFF_BYTES

    def add(
        self, text: str | bytes, item_id: str | None, *, validated: bool = False
    ) -> None:
        if not self.remaining:
            return
        cost = sys.getsizeof(text) + sys.getsizeof(item_id) + _ENTRY_OVERHEAD
        if cost >= self.remaining or not isinstance(item_id, str) or not item_id:
            self.clear()
            return
        self.remaining -= cost
        self.rows.append((text, item_id, validated))

    def clear(self) -> None:
        # Detach the list. A child task may have already taken it for decoding.
        self.rows = []
        self.stamp = None
        self.remaining = 0


current_handoff: ContextVar[HistoryHandoff | None] = ContextVar(
    "msgflux_checkpoint_handoff", default=None
)
