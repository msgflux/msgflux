"""Bounded, thread-scoped reuse of compressed JSON prefixes."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from contextvars import Context
from threading import Lock, Timer
from time import monotonic
from typing import Any

import msgspec

from msgflux._private.http_compression import new_compressor
from msgflux.models._http_json import JSONBody
from msgflux.runtime.context import get_execution_scope

_TTL_SECONDS = 300
_BUDGET = 16 * 1024 * 1024
_MAX_PREFIX = 5 * 1024 * 1024
_MAX_SUFFIX = 32 * 1024
# Allow for zlib's default window, hash tables and pending buffer.
_GZIP_STATE = 320 * 1024
_ENTRY_OVERHEAD = 1024


class Prefix(msgspec.Struct, frozen=True, repr_omit_defaults=True):
    digest: bytes
    length: int
    blocks: tuple[bytes, ...]
    state: Any
    weight: int

    def __repr__(self):
        return f"Prefix(length={self.length}, weight={self.weight})"


class PrefixCache:
    def __init__(self, budget=_BUDGET, ttl=_TTL_SECONDS):
        self.budget = budget
        self.ttl = ttl
        self.reset()

    def reset(self):
        self.used = 0
        self.entries = OrderedDict()
        self.lock = Lock()
        self.timer = None

    def _remove(self, key):
        _, value = self.entries.pop(key)
        self.used -= value.weight

    def _expire(self, now):
        while self.entries:
            key = next(iter(self.entries))
            if self.entries[key][0] > now:
                break
            self._remove(key)

    def _schedule(self):
        if self.entries and self.timer is None:
            deadline, _ = next(iter(self.entries.values()))
            self.timer = Timer(max(0, deadline - monotonic()), self._sweep)
            self.timer.daemon = True
            # Do not inherit the caller's execution scope on free-threaded builds.
            try:
                Context().run(self.timer.start)
            except RuntimeError:
                # Resource limits or interpreter shutdown must not prevent upload.
                self.timer = None
                self.entries.clear()
                self.used = 0

    def _sweep(self):
        with self.lock:
            self.timer = None
            self._expire(monotonic())
            self._schedule()

    def get(self, key):
        with self.lock:
            self._expire(monotonic())
            item = self.entries.get(key)
            return item[1] if item else None

    def put(self, key, value):
        if value.weight > self.budget:
            return
        with self.lock:
            now = monotonic()
            self._expire(now)
            if key in self.entries:
                self._remove(key)
            while self.used + value.weight > self.budget:
                self._remove(next(iter(self.entries)))
            self.entries[key] = (now + self.ttl, value)
            self.used += value.weight
            self._schedule()


_cache = PrefixCache()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_cache.reset)


def prefix_key(transport, encoding):
    scope = get_execution_scope()
    if not scope.thread_id:
        return None
    identity = (scope.namespace, scope.thread_id, scope.principal, scope.account_name)
    return transport, encoding, hashlib.sha256(msgspec.json.encode(identity)).digest()


def _resume(source, prefix):
    remaining = prefix.length
    digest = hashlib.sha256()
    suffix = bytearray()
    for block in source:
        take = 0
        if remaining:
            take = min(len(block), remaining)
            digest.update(block[:take])
            remaining -= take
            if not remaining and digest.digest() != prefix.digest:
                return None
        if len(suffix) + len(block) - take > _MAX_SUFFIX:
            return None
        suffix.extend(block[take:])
        yield
    if remaining:
        return None
    if prefix.state is not None:
        codec = prefix.state.copy()
        tail = codec.compress(suffix) + codec.flush()
    else:
        # RFC 8878 §3.1.1.2. A final raw block preserves a single frame
        # without cloning zstd state or concatenating independent frames.
        tail = ((len(suffix) << 3) | 1).to_bytes(3, "little") + suffix
    return prefix, len(suffix), tail


def prepare_prefix(source, key, encoding):
    prefix = _cache.get(key)
    if prefix is not None:
        result = yield from _resume(source, prefix)
        if result is not None:
            return result

    return (yield from _build(source, encoding))


def _build(source, encoding):
    # The builder ends with inline JSON bytes after the last shared string.
    suffix = source.parts[-1]
    if not isinstance(suffix, bytes) or len(suffix) > _MAX_SUFFIX:
        return None
    codec = new_compressor(encoding)
    digest = hashlib.sha256()
    blocks = []
    length = size = 0
    for block in JSONBody(source.parts[:-1]):
        digest.update(block)
        length += len(block)
        out = codec.compress(block)
        if out:
            size += len(out)
            if size > _MAX_PREFIX:
                return None
            blocks.append(out)
        yield
    if not length:
        return None
    state = None
    if encoding == "gzip":
        state = codec.copy()
    else:
        blocks.append(codec.flush(codec.FLUSH_BLOCK))
        # Only extend an ordinary streaming frame with no content size,
        # checksum or dictionary and a window large enough for the raw tail.
        header = blocks[0]
        if (
            len(header) < 6
            or header[4] != 0
            or 1 << (10 + (header[5] >> 3)) < _MAX_SUFFIX
        ):
            return None
    weight = sum(len(block) + 48 for block in blocks) + _ENTRY_OVERHEAD
    if state is not None:
        weight += _GZIP_STATE
    if weight > _MAX_PREFIX:
        return None
    prefix = Prefix(digest.digest(), length, tuple(blocks), state, weight)
    return prefix, len(suffix), codec.compress(suffix) + codec.flush()


def remember(key, prefix):
    _cache.put(key, prefix)
