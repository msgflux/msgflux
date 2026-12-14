"""Replayable, length-delimited HTTP bodies for text-heavy model requests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable, Iterator
from typing import Any

import msgspec

from msgflux.runtime.context import get_execution_context

_BLOCK_BYTES = 64 * 1024
_SIZE_CHECK_INTERVAL = 1024 * 1024
_SLICE_CHARS = _BLOCK_BYTES // 6  # A control character can expand to six bytes.
_INLINE_CHARS = 512
_MAX_DEPTH = 64
_MIN_TEXT_CHARS = 256 * 1024


def _part_text_length(parts: list, limit: int) -> int:
    total = 0
    for part in parts:
        if type(part) is dict:
            text = part.get("text")
            if type(text) is str and len(text) >= _INLINE_CHARS:
                total += len(text)
                if total >= limit:
                    break
    return total


def _large_history(payload: Any) -> bool:
    if type(payload) is not dict:
        return False
    history = payload.get("input", payload.get("messages"))
    if type(history) is not list or not history:
        return False
    # Recent prompts can be tiny even when an earlier tool produced most
    # of the request. Count only text the builder can share without copying.
    remaining = _MIN_TEXT_CHARS
    for item in reversed(history):
        if type(item) is not dict:
            continue
        content = item.get("content")
        if content is None:
            content = item.get("output")
        if type(content) is str:
            if len(content) >= _INLINE_CHARS:
                remaining -= len(content)
        elif type(content) is list:
            remaining -= _part_text_length(content, remaining)
        if remaining <= 0:
            return True
    return False


def _quote(text: str) -> bytes:
    # Avoid populating the original non-ASCII str's persistent UTF-8 cache.
    if not text.isascii():
        return json.encoder.encode_basestring(text).encode()
    return msgspec.json.encode(text)


def _quoted_parts(text: str) -> Iterator[bytes]:
    if len(text) <= _SLICE_CHARS:
        yield _quote(text)
        return
    # A single tool result can exceed the size of the rest of the request.
    # Split by code point before escaping, keeping only the outer quotes.
    yield b'"'
    for start in range(0, len(text), _SLICE_CHARS):
        yield msgspec.json.encode(text[start : start + _SLICE_CHARS])[1:-1]
    yield b'"'


class _UnsupportedError(Exception):
    pass


class _Builder:
    def __init__(self) -> None:
        self.parts: list[bytes | str] = []
        self.buffer = bytearray()

    def flush(self) -> None:
        self.parts.append(bytes(self.buffer))
        self.buffer.clear()

    def _string(self, value: str) -> None:
        if len(value) < _INLINE_CHARS:
            self.buffer.extend(_quote(value))
            return
        self.flush()
        self.parts.append(value)

    def _object(self, value: dict, depth: int) -> None:
        buf = self.buffer
        buf.extend(b"{")
        for i, (key, child) in enumerate(value.items()):
            if type(key) is not str:
                raise _UnsupportedError
            if i:
                buf.extend(b",")
            self._string(key)
            buf.extend(b":")
            self.append(child, depth + 1)
        buf.extend(b"}")

    def append(self, value: Any, depth: int = 0) -> None:
        if depth > _MAX_DEPTH:
            raise _UnsupportedError
        kind = type(value)
        buf = self.buffer
        if kind is dict:
            self._object(value, depth)
        elif kind is list:
            buf.extend(b"[")
            for i, child in enumerate(value):
                if i:
                    buf.extend(b",")
                self.append(child, depth + 1)
            buf.extend(b"]")
        elif kind is str:
            self._string(value)
        elif kind is bool or value is None:
            buf.extend(msgspec.json.encode(value))
        elif kind is float or kind is int:
            # Keep HTTPX's exact exponent spelling and rejection of NaN.
            buf.extend(json.dumps(value, allow_nan=False).encode())
        else:
            raise _UnsupportedError
        if len(buf) >= _BLOCK_BYTES:
            self.flush()


class JSONBody(msgspec.Struct, frozen=True):
    parts: tuple[bytes | str, ...]

    def __repr__(self) -> str:
        return f"JSONBody(parts={len(self.parts)})"

    def _encoded(self) -> Iterator[bytes]:
        for part in self.parts:
            if type(part) is bytes:
                yield part
            else:
                yield from _quoted_parts(part)

    @property
    def size(self) -> int:
        return sum(map(len, self._encoded()))

    async def asize(self) -> int:
        # Only yield after capturing every mutable container. Concurrent
        # steering can now run without changing the body or Content-Length.
        abort = get_execution_context().get("abort_signal")
        size = 0
        checkpoint = _SIZE_CHECK_INTERVAL
        for block in self._encoded():
            size += len(block)
            if size >= checkpoint:
                await asyncio.sleep(0)
                if abort is not None:
                    abort.raise_if_aborted()
                checkpoint = size + _SIZE_CHECK_INTERVAL
        return size

    def __iter__(self) -> Iterator[bytes]:
        buf = bytearray()
        abort = get_execution_context().get("abort_signal")
        for block in self._encoded():
            buf.extend(block)
            while len(buf) >= _BLOCK_BYTES:
                if abort is not None:
                    abort.raise_if_aborted()
                yield bytes(memoryview(buf)[:_BLOCK_BYTES])
                del buf[:_BLOCK_BYTES]
        if buf:
            if abort is not None:
                abort.raise_if_aborted()
            yield bytes(buf)


class AsyncJSONBody(msgspec.Struct, frozen=True):
    body: Iterable[bytes]

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for block in self.body:
            await asyncio.sleep(0)
            yield block


def prepare_json(payload: Any) -> JSONBody | None:
    """Snapshot structure and short scalars, sharing only immutable long strings."""
    if not _large_history(payload):
        return None
    builder = _Builder()
    try:
        builder.append(payload)
    except (_UnsupportedError, ValueError, RecursionError):
        return None
    builder.flush()
    return JSONBody(tuple(builder.parts))
