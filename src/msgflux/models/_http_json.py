"""Replayable, length-delimited HTTP bodies for text-heavy model requests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Iterable, Iterator
from itertools import islice
from typing import Any

import msgspec

from msgflux._private.history_copy import request_size_cache
from msgflux.runtime.context import _get_abort_signal

try:
    from msgspec_ext.json_guard import eligible as _native_eligible
except ImportError:
    _native_eligible = None

try:
    from msgspec_ext.json_guard import json_size_step as _json_size_step
except ImportError:
    _json_size_step = None

try:
    from msgspec_ext.json_guard import json_string_size as _json_string_size
except ImportError:
    _json_string_size = None

try:
    from msgspec_ext.json_guard import escape_ascii as _escape_ascii
except ImportError:
    _escape_ascii = None

try:
    from msgspec_ext.json_guard import json_utf8_blocks as _json_blocks

    _UTF8_BLOCKS = True
except ImportError:
    _UTF8_BLOCKS = False
    try:
        from msgspec_ext.json_guard import json_ascii_blocks as _json_blocks
    except ImportError:
        _json_blocks = None

try:
    from msgspec_ext.json_guard import json_text_parts as _json_text_parts
except ImportError:
    _json_text_parts = None

try:
    from msgspec_ext.json_guard import chatml_json_parts as _chatml_json_parts
except ImportError:
    _chatml_json_parts = None

_BLOCK_BYTES = 64 * 1024
_SIZE_CHECK_INTERVAL = 256 * 1024
_SLICE_CHARS = _BLOCK_BYTES // 6  # A control character can expand to six bytes.
_INLINE_CHARS = 512
_MAX_DEPTH = 64
_MIN_TEXT_CHARS = 256 * 1024
_MAX_INLINE_FIELDS = 8
_MAX_DIRECT_PARTS = 2048  # Bound the native preflight scan per page.
_ROLES = ("user", "assistant", "system", "developer")
# Only protocol literals are shared. Never cache caller-provided values.
_CHAT_HEADS = {
    role: b'{"role":' + msgspec.json.encode(role) + b',"content":' for role in _ROLES
}
_RESPONSE_HEADS = {
    role: b'{"type":"message",' + head[1:] for role, head in _CHAT_HEADS.items()
}
_TEXT_HEADS = {
    kind: b'{"type":' + msgspec.json.encode(kind) + b',"text":'
    for kind in ("text", "input_text", "output_text")
}
_MAX_LITERAL = max(map(len, (*_ROLES, *_TEXT_HEADS)))


def _shared_length(value: Any) -> int:
    return len(value) if type(value) is str and len(value) >= _INLINE_CHARS else 0


def _tool_result_length(content: Any, limit: int) -> int:
    if type(content) is not list:
        return _shared_length(content)
    # Only inspect the immediate text parts of a tool result.
    total = 0
    for child in content:
        if type(child) is dict:
            total += _shared_length(child.get("text"))
            if total >= limit:
                break
    return total


def _part_text_length(parts: list, limit: int) -> int:
    total = 0
    for part in parts:
        if type(part) is not dict:
            continue
        total += _shared_length(part.get("text"))
        kind = part.get("type")
        if type(kind) is str:
            if kind == "tool_result":
                total += _tool_result_length(part.get("content"), limit - total)
            elif kind == "thinking":
                total += _shared_length(part.get("thinking"))
                total += _shared_length(part.get("signature"))
            elif kind == "redacted_thinking":
                total += _shared_length(part.get("data"))
        if total >= limit:
            break
    return total


class ChatMLUpload(msgspec.Struct, frozen=True):
    """A detached ChatML list, valid only inside the built-in HTTP path."""

    parts: tuple[bytes | str, ...]
    system: str | None

    def __repr__(self):
        return f"ChatMLUpload(parts={len(self.parts)})"

    def materialize(self):
        # Headers or unsupported envelope fields can still require HTTPX JSON.
        rows = msgspec.json.decode(b"".join(JSONBody(self.parts)._encoded()))
        if self.system is not None:
            rows.insert(0, {"role": "system", "content": self.system})
        return rows


def prepare_chatml_upload(messages, codec, system):
    if _chatml_json_parts is None or (system is not None and type(system) is not str):
        return None
    parts = messages._upload_chatml_parts(codec, _chatml_json_parts, _INLINE_CHARS)
    return ChatMLUpload(parts, system) if parts is not None else None


def _history_builder(payload: Any) -> _Builder | None:
    if type(payload) is not dict:
        return None
    if type(payload.get("messages")) is ChatMLUpload:
        return _Builder(payload["messages"])
    history = payload.get("input", payload.get("messages"))
    if type(history) is not list or not history:
        return None
    # Recent prompts can be tiny even when an earlier tool produced most
    # of the request. Count only text the builder can share without copying.
    builder = _Builder
    remaining = _MIN_TEXT_CHARS
    for item in reversed(history):
        if type(item) is not dict:
            continue
        content = item.get("content")
        if content is None:
            content = item.get("output")
            if content is not None and "input" in payload:
                builder = _ResponsesBuilder
        if type(content) is list:
            remaining -= _part_text_length(content, remaining)
        else:
            remaining -= _shared_length(content)
        if remaining <= 0:
            return builder(history)
    return None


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
    native = _escape_ascii if text.isascii() else None
    for start in range(0, len(text), _SLICE_CHARS):
        if native is not None:
            yield native(text, start, min(start + _SLICE_CHARS, len(text)))
        else:
            yield msgspec.json.encode(text[start : start + _SLICE_CHARS])[1:-1]
    yield b'"'


class _UnsupportedError(Exception):
    pass


def _encode_tools_list(value: list) -> bytes | None:
    # Tool schemas are a large, ordinary JSON subtree on every model request.
    # The stdlib encoder matches the builder's float spelling exactly; keep the
    # structural fallback for unsupported values, deep trees or invalid text.
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
    except (TypeError, ValueError, RecursionError):
        return None


def _message_head(value):
    """Match exact key order without hashing arbitrary long request strings."""
    if len(value) == 2:
        first, last = value
        if type(first) is not str or type(last) is not str:
            return None
        if first == "role" and last == "content":
            heads = _CHAT_HEADS
        elif first == "type" and last == "text":
            heads = _TEXT_HEADS
        else:
            return None
    elif len(value) == 3:
        kind, first, last = value
        if (
            type(kind) is not str
            or type(first) is not str
            or type(last) is not str
            or kind != "type"
            or first != "role"
            or last != "content"
            or type(value[kind]) is not str
            or value[kind] != "message"
        ):
            return None
        heads = _RESPONSE_HEADS
    else:
        return None
    tag = value[first]
    if type(tag) is str and len(tag) <= _MAX_LITERAL:
        return heads.get(tag)
    return None


def _inline_object(value):
    # Keep long strings shareable and avoid populating persistent UTF-8
    # caches on Unicode text. All other shapes use the recursive builder.
    if len(value) > _MAX_INLINE_FIELDS:
        return False
    for key, child in value.items():
        if (
            type(key) is not str
            or type(child) is not str
            or len(key) >= _INLINE_CHARS
            or len(child) >= _INLINE_CHARS
            or not key.isascii()
            or not child.isascii()
        ):
            return False
    return True


class _Builder:
    def __init__(self, history: list | ChatMLUpload) -> None:
        self.history = history
        self.parts: list[bytes | str] = []
        self.buffer = bytearray()
        self.encoder = msgspec.json.Encoder()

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
        if depth < _MAX_DEPTH:
            head = _message_head(value)
            if head is not None:
                buf.extend(head)
                self.append(value["text" if "text" in value else "content"], depth + 1)
                buf.extend(b"}")
                return
            if _inline_object(value):
                self.encoder.encode_into(value, buf, -1)
                return
        buf.extend(b"{")
        for i, (key, child) in enumerate(value.items()):
            if type(key) is not str:
                raise _UnsupportedError
            if i:
                buf.extend(b",")
            self._string(key)
            buf.extend(b":")
            if (
                depth == 0
                and key == "tools"
                and type(child) is list
                and _MAX_DEPTH >= 64
                and _native_eligible is not None
                and _native_eligible([child], 1, 0)
            ):
                encoded = _encode_tools_list(child)
                if encoded is not None:
                    if len(encoded) >= _BLOCK_BYTES:
                        self.flush()
                        self.parts.append(encoded)
                    else:
                        buf.extend(encoded)
                    continue
            self.append(child, depth + 1)
        buf.extend(b"}")

    def _history_parts(self, parts, system=None):
        # Keep the outer syntax in the request envelope for prefix replay.
        if system is not None:
            self.buffer.extend(b"[")
            self.append({"role": "system", "content": system}, 2)
            if parts != (b"[]",):
                self.buffer.extend(b",")
            self.buffer.extend(parts[0][1:])
        else:
            self.buffer.extend(parts[0])
        if len(parts) > 1:
            self.flush()
            self.parts.extend(islice(parts, 1, len(parts) - 1))
            self.buffer.extend(parts[-1])

    def _list(self, value: list, depth: int) -> None:
        buf = self.buffer
        if depth == 1 and value is self.history and _json_text_parts is not None:
            parts = _json_text_parts(value, _INLINE_CHARS, _MAX_DEPTH - depth)
            if parts is not None:
                self._history_parts(parts)
                return
        buf.extend(b"[")
        for i, child in enumerate(value):
            if i:
                buf.extend(b",")
            self.append(child, depth + 1)
        buf.extend(b"]")

    def append(self, value: Any, depth: int = 0) -> None:
        if depth > _MAX_DEPTH:
            raise _UnsupportedError
        kind = type(value)
        buf = self.buffer
        if kind is dict:
            self._object(value, depth)
        elif kind is list:
            self._list(value, depth)
        elif kind is ChatMLUpload and depth == 1 and value is self.history:
            self._history_parts(value.parts, value.system)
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


class _ResponsesBuilder(_Builder):
    def _object(self, value: dict, depth: int) -> None:
        # Only share protocol literals for exact wire layouts. The regular
        # encoder still owns escaping, long strings and nested tool outputs.
        if depth == 2 and len(value) in (3, 4):
            keys = tuple(value)
            if (
                type(keys[0]) is str
                and type(keys[1]) is str
                and type(keys[2]) is str
                and (len(keys) == 3 or type(keys[3]) is str)
                and keys[0] == "type"
                and keys[1] == "call_id"
                and type(value["type"]) is str
            ):
                buf = self.buffer
                if (
                    keys == ("type", "call_id", "output")
                    and value["type"] == "function_call_output"
                ):
                    buf.extend(b'{"type":"function_call_output","call_id":')
                    self.append(value["call_id"], depth + 1)
                    buf.extend(b',"output":')
                    self.append(value["output"], depth + 1)
                    buf.extend(b"}")
                    return
                if (
                    keys == ("type", "call_id", "name", "arguments")
                    and value["type"] == "function_call"
                ):
                    buf.extend(b'{"type":"function_call","call_id":')
                    self.append(value["call_id"], depth + 1)
                    buf.extend(b',"name":')
                    self.append(value["name"], depth + 1)
                    buf.extend(b',"arguments":')
                    self.append(value["arguments"], depth + 1)
                    buf.extend(b"}")
                    return
        super()._object(value, depth)


def _paged_utf8_blocks(parts: tuple[bytes | str, ...]) -> Iterator[bytes]:
    """Bound native validation without changing the wire block boundaries."""
    start = 0
    pending = b""
    while start < len(parts):
        # A short final block is already encoded. Pass it as literal bytes
        # so the next iterator fills it before emitting another full block.
        stop = start + _MAX_DIRECT_PARTS - bool(pending)
        page = parts[start:stop]
        if pending:
            page = (pending, *page)
            pending = b""
        for block in _json_blocks(page, _BLOCK_BYTES):
            if len(block) == _BLOCK_BYTES:
                yield block
            else:
                pending = block
            del block
        del page
        start = stop
    if pending:
        yield pending


def _direct_blocks(parts: tuple[bytes | str, ...]) -> Iterator[bytes] | None:
    if (
        len(parts) == 1
        and type(parts[0]) is bytes
        and 0 < len(parts[0]) <= _BLOCK_BYTES
    ):
        return iter(parts)
    if _json_blocks is None:
        return None
    if len(parts) > _MAX_DIRECT_PARTS:
        return _paged_utf8_blocks(parts) if _UTF8_BLOCKS else None
    if _UTF8_BLOCKS:
        return _json_blocks(parts, _BLOCK_BYTES)
    return _legacy_ascii_blocks(parts)


def _legacy_ascii_blocks(parts: tuple[bytes | str, ...]) -> Iterator[bytes] | None:
    # Keep the replayable path for Unicode-heavy bodies. Only pre-encode a
    # bounded amount of incidental Unicode alongside large ASCII strings.
    remaining = _SLICE_CHARS
    mixed = False
    large = False
    has_text = False
    for part in parts:
        if type(part) is not str:
            continue
        has_text = True
        if part.isascii():
            large = large or len(part) >= _BLOCK_BYTES
        else:
            remaining -= len(part)
            if remaining < 0:
                return None
            mixed = True
    # Compressed replay contains only immutable bytes. Reblock these directly.
    if has_text and not large:
        return None
    if mixed:
        parts = tuple(
            _quote(p) if type(p) is str and not p.isascii() else p for p in parts
        )
    return _json_blocks(parts, _BLOCK_BYTES)


def _measure_step(parts, index, offset):
    # Keep the table out of the generator frame across cooperative yields.
    cache = request_size_cache()
    if cache is None:
        return _json_size_step(parts, index, offset, _SIZE_CHECK_INTERVAL)
    return _json_size_step(parts, index, offset, _SIZE_CHECK_INTERVAL, cache)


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

    def _sizes(self) -> Iterator[int]:
        if _json_string_size is None:
            yield from map(len, self._encoded())
            return
        index = offset = 0
        if _json_size_step is not None:
            while index < len(self.parts):
                step = _measure_step(self.parts, index, offset)
                if step is None:
                    # Resume at the last valid cursor for normal Unicode errors.
                    break
                index, offset, count = step
                yield count
            else:
                return
        for part in islice(self.parts, index, None):
            if type(part) is bytes:
                yield len(part)
                continue
            # Bound each native scan by the same worst-case expansion as
            # upload chunks, preserving cancellation points on large bodies.
            if not offset:
                yield 2  # Opening and closing quotes.
            for start in range(offset, len(part), _SLICE_CHARS):
                stop = min(start + _SLICE_CHARS, len(part))
                count = _json_string_size(part, start, stop)
                if count is None:
                    # Let the normal encoder report invalid Unicode.
                    count = len(_quote(part[start:stop])) - 2
                yield count
            offset = 0

    @property
    def size(self) -> int:
        return sum(self._sizes())

    async def asize(self) -> int:
        # Only yield after capturing every mutable container. Concurrent
        # steering can now run without changing the body or Content-Length.
        abort = _get_abort_signal()
        size = 0
        checkpoint = _SIZE_CHECK_INTERVAL
        for length in self._sizes():
            size += length
            if size >= checkpoint:
                await asyncio.sleep(0)
                if abort is not None:
                    abort.raise_if_aborted()
                checkpoint = size + _SIZE_CHECK_INTERVAL
        return size

    def __iter__(self) -> Iterator[bytes]:
        abort = _get_abort_signal()
        blocks = _direct_blocks(self.parts)
        if blocks is not None:
            if abort is None:
                yield from blocks
            else:
                for block in blocks:
                    abort.raise_if_aborted()
                    yield block
                    del block  # Release before the iterator allocates its next block.
            return

        buf = bytearray()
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
    builder = _history_builder(payload)
    if builder is None:
        return None
    try:
        builder.append(payload)
    except (_UnsupportedError, ValueError, RecursionError):
        return None
    builder.flush()
    return JSONBody(tuple(builder.parts))
