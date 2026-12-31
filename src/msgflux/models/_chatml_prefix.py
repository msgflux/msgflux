"""Bounded reuse of immutable ChatML fragments on private async histories."""

import asyncio
from collections import OrderedDict
from contextvars import Context
from sys import getsizeof
from threading import RLock
from time import monotonic
from weakref import WeakSet, ref

import msgspec

_TTL_SECONDS = 300
_BUDGET = 4 * 1024 * 1024
_MAX_ENTRY = 512 * 1024
_ENTRY_OVERHEAD = 1024


class _Snapshot(msgspec.Struct, weakref=True, eq=False):
    count: int
    parts: tuple[bytes | str, ...]
    head_bytes: int

    def __repr__(self):
        return f"ChatMLPrefix(count={self.count})"


class _Cache:
    """The timeline owns the strings. The global LRU owns only weak keys."""

    def __init__(self, budget=_BUDGET, ttl=_TTL_SECONDS):
        self.budget = budget
        self.ttl = ttl
        self.used = 0
        self.entries = OrderedDict()
        self.lock = RLock()
        self.scheduled = WeakSet()

    def _discard(self, key):
        with self.lock:
            entry = self.entries.pop(key, None)
            if entry is not None:
                self.used -= entry[1]
                snapshot = key()
                if snapshot is not None:
                    snapshot.parts = ()

    def _expire(self, now):
        while self.entries:
            key = next(iter(self.entries))
            if self.entries[key][0] > now:
                break
            self._discard(key)

    def _schedule(self, loop):
        # One wakeup per active loop, without pinning its request context.
        if self.entries and loop not in self.scheduled:
            deadline, _ = next(iter(self.entries.values()))
            loop.call_later(deadline - monotonic(), self._sweep, context=Context())
            self.scheduled.add(loop)

    def _sweep(self):
        loop = asyncio.get_running_loop()
        with self.lock:
            self.scheduled.discard(loop)
            self._expire(monotonic())
            self._schedule(loop)

    def get(self, snapshot, loop):
        with self.lock:
            now = monotonic()
            self._expire(now)
            if snapshot is None or not snapshot.parts:
                return None
            key = ref(snapshot)
            entry = self.entries.get(key)
            if entry is None:
                return None
            self.entries[key] = (now + self.ttl, entry[1])
            self.entries.move_to_end(key)
            self._schedule(loop)
            return snapshot.parts

    def put(self, owner, count, parts, loop, *, start=0, head_bytes=0):
        # The exact long strings already belong to the live timeline. Charge
        # their tuple slots plus the new JSON syntax and inline bytes.
        # Splicing replaces the final syntax block. Everything before it
        # retains exactly the same weight, even if the old entry is evicted.
        limit = min(_MAX_ENTRY, self.budget)
        overhead = _ENTRY_OVERHEAD + getsizeof(parts) + getsizeof(parts[-1])
        if overhead + head_bytes > limit:
            return
        for i in range(start, len(parts) - 1):
            if type(parts[i]) is bytes:
                head_bytes += getsizeof(parts[i])
                if overhead + head_bytes > limit:
                    return
        weight = overhead + head_bytes
        snapshot = _Snapshot(count, parts, head_bytes)
        key = ref(snapshot, self._discard)
        with self.lock:
            now = monotonic()
            self._expire(now)
            if owner.upload is not None:
                self._discard(ref(owner.upload))
            while self.used + weight > self.budget:
                self._discard(next(iter(self.entries)))
            self.entries[key] = (now + self.ttl, weight)
            self.used += weight
            owner.upload = snapshot
            self._schedule(loop)


_cache = _Cache()


def project_parts(items, owner, project, minimum):
    sizes = owner.projection_sizes()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return project(items, minimum, sizes)

    snapshot = owner.upload
    prefix = _cache.get(snapshot, loop)
    count = len(items)
    start = head_bytes = 0
    if prefix and snapshot.count == count:
        return prefix
    if prefix and snapshot.count < count:
        tail = project(items[snapshot.count :], minimum, sizes)
        if tail is None:
            return None
        if tail == (b"[]",):
            return prefix
        # Only the outer brackets change. Never concatenate shared strings.
        start = len(prefix) - 1
        head_bytes = snapshot.head_bytes
        seam = prefix[-1][:-1] + b"," + tail[0][1:]
        parts = (*prefix[:-1], seam, *tail[1:])
    else:
        parts = project(items, minimum, sizes)
    if (
        parts is None
        or not count
        or count != len(items)
        or not owner.exclusive
        or not owner.sized_upload
    ):
        return parts
    # An assistant commentary or open call group can merge with later calls.
    last = items[count - 1]
    if last["type"] == "function_call_output" or (
        last["type"] == "message" and last.get("role") == "user"
    ):
        _cache.put(owner, count, parts, loop, start=start, head_bytes=head_bytes)
    return parts
