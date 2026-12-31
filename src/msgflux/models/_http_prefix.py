"""Bounded, thread-scoped reuse of compressed JSON prefixes."""

from __future__ import annotations

import hashlib
import os
import zlib
from collections import OrderedDict
from contextvars import Context
from functools import cache
from importlib import import_module
from itertools import islice
from struct import pack
from sys import getsizeof
from threading import Lock, Timer
from time import monotonic
from typing import Any

import msgspec

from msgflux._private.history_copy import HistoryText, remember_history_text
from msgflux._private.http_compression import new_compressor
from msgflux.models._http_json import _BLOCK_BYTES, JSONBody
from msgflux.runtime.context import get_execution_scope

try:
    from msgspec_ext.json_guard import ascii_buffer as _ascii_buffer
except ImportError:
    _ascii_buffer = None

_TTL_SECONDS = 300
_BUDGET = 16 * 1024 * 1024
_MAX_PREFIX = 5 * 1024 * 1024
_MAX_TEXT_TABLE = 256 * 1024
_MAX_INLINE_BYTES = 32 * 1024
_MAX_INLINE_PARTS = 256
_MAX_SUFFIX = 32 * 1024
# Allow for zlib's default window, hash tables and pending buffer.
_GZIP_STATE = 320 * 1024
_ENTRY_OVERHEAD = 1024
_HASH_CHARS = _BLOCK_BYTES // 4  # UTF-8 can require four bytes per character.


@cache
def _gzip_accelerator():
    try:
        return import_module("isal.isal_zlib")
    except ImportError:
        return None


class _GzipBoundary(msgspec.Struct, frozen=True):
    crc: int

    def finish(self, length, suffix):
        # Z_SYNC_FLUSH leaves a byte-aligned, nonfinal DEFLATE block. A fresh
        # raw compressor can finish the same member without prior references.
        codec = zlib.compressobj(1, wbits=-zlib.MAX_WBITS, memLevel=5)
        trailer = pack(
            "<II", zlib.crc32(suffix, self.crc), (length + len(suffix)) & 0xFFFFFFFF
        )
        return codec.compress(suffix) + codec.flush() + trailer


class Prefix(msgspec.Struct, frozen=True, repr_omit_defaults=True):
    digest: bytes | None
    length: int
    blocks: tuple[bytes, ...]
    state: Any
    weight: int
    part_count: int
    text: HistoryText | None = None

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


def _fingerprint_values(parts, owned):
    for index, part in enumerate(parts):
        # None is a distinct MessagePack token. A different object, even if
        # equal in value, must be encoded and will cause a conservative miss.
        if owned is not None and owned[index] is part:
            yield None
            continue
        text = type(part) is str
        if len(part) <= _HASH_CHARS and (not text or part.isascii()):
            yield part
            continue
        # An integer marker cannot be confused with a MessagePack str/bin.
        # Its sign tags the type and its length fixes the number of chunks.
        yield len(part) if text else ~len(part)
        raw = part
        if text:
            raw = _ascii_buffer(part) if _ascii_buffer is not None else None
        if raw is not None:
            view = memoryview(raw)
            for start in range(0, len(view), _HASH_CHARS):
                yield view[start : start + _HASH_CHARS]
            continue
        for start in range(0, len(part), _HASH_CHARS):
            # Avoid populating the original string's persistent UTF-8 cache.
            yield part[start : start + _HASH_CHARS].encode()


def _fingerprint(parts, owned=None):
    """Hash a type- and boundary-preserving snapshot without re-escaping JSON."""
    digest = hashlib.sha256()
    processed = 0
    abort = get_execution_scope().abort_signal
    for value in _fingerprint_values(parts, owned):
        if type(value) is memoryview and len(value) <= 0xFFFF:
            payload = value
            # Preserve msgspec's bin8/bin16 framing without copying the payload.
            size = len(value)
            header = (
                b"\xc4" + bytes([size])
                if size < 256
                else b"\xc5" + size.to_bytes(2, "big")
            )
            digest.update(header)
            processed += len(header)
        else:
            payload = msgspec.msgpack.encode(value)
        digest.update(payload)
        processed += len(payload)
        del payload
        if processed >= _BLOCK_BYTES:
            processed = 0
            yield
            if abort is not None:
                abort.raise_if_aborted()
    if abort is not None:
        abort.raise_if_aborted()
    return digest.digest()


def _check_abort():
    abort = get_execution_scope().abort_signal
    if abort is not None:
        abort.raise_if_aborted()


def _matches_owned(parts, owned):
    # Bounded at construction. Never compare large text by value.
    for index, previous in enumerate(owned):
        current = parts[index]
        if current is not previous and (
            type(previous) is not bytes
            or type(current) is not bytes
            or current != previous
        ):
            return False
    return True


def _resume(source, prefix):
    if len(source.parts) < prefix.part_count:
        return None
    # Reject oversized appends before scanning the previous history.
    # A valid suffix fits in one block (_MAX_SUFFIX < _BLOCK_BYTES).
    suffix = b""
    for block in JSONBody(source.parts[prefix.part_count :]):
        if suffix or len(block) > _MAX_SUFFIX:
            return None
        suffix = block
        yield
    owned = prefix.text.resolve() if prefix.text is not None else None
    if prefix.text is not None and owned is None:
        return None
    if prefix.digest is None:
        _check_abort()
        if owned is None or not _matches_owned(source.parts, owned):
            return None
    else:
        digest = yield from _fingerprint(islice(source.parts, prefix.part_count), owned)
        if digest != prefix.digest:
            return None
    if isinstance(prefix.state, _GzipBoundary):
        tail = prefix.state.finish(prefix.length, suffix)
    elif prefix.state is not None:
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


def _text_slots(parts, weight):
    # The reference tuple has the same size as the snapshot's part tuple.
    cost = getsizeof(parts)
    if cost <= _MAX_TEXT_TABLE and weight + cost <= _MAX_PREFIX:
        budget = 0
        if len(parts) <= _MAX_INLINE_PARTS:
            # Avoid spending extra space when the cache is already full.
            # put() enforces the hard limit under lock even for racing builds.
            available = min(_MAX_PREFIX, _cache.budget - _cache.used)
            budget = max(0, min(_MAX_INLINE_BYTES, available - weight - cost))
        text = yield from remember_history_text(parts, inline_budget=budget)
        if text is not None:
            slots = text.resolve()
            if slots is not None:
                return text, slots, weight + cost + (text.inline_size or 0)
    return None, None, weight


def _snapshot(parts, weight):
    text, owned, weight = yield from _text_slots(parts, weight)
    digest = None
    if text is None or text.inline_size is None:
        digest = yield from _fingerprint(parts, owned)
    else:
        _check_abort()
    return text, digest, weight


def _finish_prefix(codec, blocks, encoding, accelerator, crc):
    if accelerator:
        blocks.append(codec.flush(accelerator.Z_SYNC_FLUSH))
        return _GzipBoundary(crc), 0
    if encoding == "gzip":
        # Finish pending symbols once, keeping the dictionary and any partial
        # byte in the copied state for the suffix of this same gzip member.
        blocks.append(codec.flush(zlib.Z_BLOCK))
        return codec.copy(), _GZIP_STATE
    # Each input block has already been flushed before yielding.
    # Only extend an ordinary streaming frame with no content size,
    # checksum or dictionary and a window large enough for the raw tail.
    header = blocks[0]
    if len(header) < 6 or header[4] != 0 or 1 << (10 + (header[5] >> 3)) < _MAX_SUFFIX:
        return None
    return None, 0


def _build(source, encoding):
    # The builder ends with inline JSON bytes after the last shared string.
    suffix = source.parts[-1]
    if not isinstance(suffix, bytes) or len(suffix) > _MAX_SUFFIX:
        return None
    accelerator = _gzip_accelerator() if encoding == "gzip" else None
    codec = (
        accelerator.compressobj(2, wbits=zlib.MAX_WBITS + 16)
        if accelerator
        else new_compressor(encoding)
    )
    crc = 0
    parts = source.parts[:-1]
    blocks = []
    length = size = 0
    # Keep zstd from buffering two input blocks and compressing both in a
    # single event-loop step. FLUSH_BLOCK preserves the shared dictionary.
    mode = (codec.FLUSH_BLOCK,) if encoding == "zstd" else ()
    for block in JSONBody(parts):
        length += len(block)
        out = codec.compress(block, *mode)
        if accelerator:
            crc = accelerator.crc32(block, crc)
        del block  # Release the input before yielding to the event loop.
        if out:
            size += len(out)
            if size > _MAX_PREFIX:
                return None
            blocks.append(out)
        yield
    if not length:
        return None
    result = _finish_prefix(codec, blocks, encoding, accelerator, crc)
    if result is None:
        return None
    state, state_size = result
    weight = sum(len(block) + 48 for block in blocks) + _ENTRY_OVERHEAD + state_size
    if weight > _MAX_PREFIX:
        return None
    text, digest, weight = yield from _snapshot(parts, weight)
    prefix = Prefix(digest, length, tuple(blocks), state, weight, len(parts), text)
    tail = (
        state.finish(length, suffix)
        if accelerator
        else codec.compress(suffix) + codec.flush()
    )
    return prefix, len(suffix), tail


def remember(key, prefix):
    _cache.put(key, prefix)
