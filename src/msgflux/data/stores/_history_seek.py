"""Short-lived positions for paging through an unchanged checkpoint."""

from time import monotonic

import msgspec

from msgflux.data.stores._manifest import MANIFEST_FORMAT, _walk_pages
from msgflux.data.stores.history import HistoryPage, history_before, recent_history

_MAX_POSITIONS = 32
_POSITION_TTL_SECONDS = 60
_MAX_CURSOR_CHARS = 128


class HistoryPositions(msgspec.Struct):
    """Track cursor positions and the last two validated segments per store."""

    _positions: dict[tuple, tuple[float, str, int]] = msgspec.field(
        default_factory=dict
    )
    _segments: dict[str, tuple[bytes, dict]] = msgspec.field(default_factory=dict)

    def _start(self, stamp, cursor, manifest):
        now = monotonic()
        # Insertion order is expiration order, including refreshed positions.
        while self._positions:
            key = next(iter(self._positions))
            if self._positions[key][0] > now:
                break
            del self._positions[key]
        if cursor is None:
            return manifest
        position = self._positions.get((stamp, cursor))
        if position is None:
            return manifest
        _, ref, count = position
        return {"format": MANIFEST_FORMAT, "head": ref, "count": count}

    def _remember(self, stamp, cursor, position):
        if cursor is None or len(cursor) > _MAX_CURSOR_CHARS:
            return
        key = (stamp, cursor)
        self._positions.pop(key, None)
        if len(self._positions) >= _MAX_POSITIONS:
            del self._positions[next(iter(self._positions))]
        self._positions[key] = (monotonic() + _POSITION_TTL_SECONDS, *position)

    def read(
        self,
        stamp,
        manifest,
        read_page,
        restore,
        limit,
        at_item_id,
        *,
        restore_batch=None,
        skip_turns=False,
        reuse_segments=False,
    ) -> HistoryPage:
        """Resume at a validated segment, then recheck its contents and cursor."""
        start = self._start(stamp, at_item_id, manifest)
        if start is manifest or not reuse_segments:
            self._segments.clear()
        cache = self._segments if reuse_segments else None
        current = boundary = None

        def entries():
            nonlocal current
            count = start.get("count")
            for ref, segment in _walk_pages(start, read_page, cache=cache):
                batch = segment["entries"]
                current = (ref, count)
                yield from reversed(batch)
                count -= len(batch)

        def restore_item(entry):
            nonlocal boundary
            # The lookahead that detects another turn can cross a segment
            # boundary. Save the last restored item's position before that.
            boundary = current
            return restore(entry)

        def restore_group(batch):
            nonlocal boundary
            # The cursor can only be reached at the last entry of a group.
            boundary = current
            return restore_batch(batch)

        older = history_before(entries(), at_item_id)
        requested = current
        page = recent_history(
            older,
            limit,
            restore=restore_item,
            skip_turns=skip_turns,
            restore_batch=restore_group if restore_batch is not None else None,
        )
        self._remember(stamp, at_item_id, requested)
        self._remember(stamp, page.at_item_id, boundary)
        if page.at_item_id is None:
            self._segments.clear()
        return page
