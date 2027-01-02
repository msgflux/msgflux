"""Length-delimited compressed model uploads with bounded replay storage."""

from __future__ import annotations

from collections.abc import Iterator
from os import getenv

import msgspec

from msgflux._private.http_compression import block_compressor, zstd_module
from msgflux.models.transport.http_json import JSONBody
from msgflux.models.transport.http_prefix import (
    Prefix,
    prefix_key,
    prepare_prefix,
    remember,
)

_ENDPOINTS = {
    ("anthropic", "https://api.anthropic.com/v1/messages"): "gzip",
    ("openai", "https://api.openai.com/v1/responses"): "zstd",
}
_REPLAY_BYTES = 1024 * 1024
_OPENAI_MAX_BYTES = 128 * 1024 * 1024
_OPENAI_MAX_RATIO = 100


def _disabled(setting):
    return getenv(setting, "1").strip().lower() in {"0", "false", "no", "off"}


def request_encoding(provider, method, url, headers):
    """Only compress direct native endpoints after credential URL resolution."""
    encoding = _ENDPOINTS.get((provider, url))
    if not encoding or method != "POST":
        return None
    if _disabled("MSGFLUX_REQUEST_COMPRESSION"):
        return None
    for name, value in headers.items():
        if (
            name.lower() == "content-type"
            and value.partition(";")[0].strip().lower() != "application/json"
        ):
            return None
    if encoding == "zstd":
        try:
            zstd_module()
        except ImportError:
            return None
    return encoding


class CompressedUpload(msgspec.Struct, repr_omit_defaults=True):
    """Measure one frame, caching small results and replaying larger ones."""

    source: JSONBody
    encoding: str
    scope: object | None = None
    key: tuple | None = None
    prefix: Prefix | None = None
    raw_size: int = 0
    size: int = 0
    cached: list[bytes] | None = msgspec.field(default_factory=list)

    def __repr__(self) -> str:
        return f"CompressedUpload(encoding={self.encoding!r}, size={self.size})"

    def _blocks(self):
        compress = block_compressor(self.encoding)
        for block in self.source:
            result = len(block), compress(block, True)
            del block  # Avoid retaining a raw block across the caller's await.
            yield result
            del result
        yield 0, compress(b"", False)

    def measure(self) -> Iterator[None]:
        if self.scope is not None and not _disabled("MSGFLUX_REQUEST_PREFIX_CACHE"):
            self.key = prefix_key(self.scope, self.encoding)
            if self.key is not None:
                prepared = yield from prepare_prefix(
                    self.source, self.key, self.encoding
                )
                if prepared is not None:
                    self.prefix, tail_length, tail = prepared
                    self.raw_size = self.prefix.length + tail_length
                    self.cached = [*self.prefix.blocks, tail]
                    self.size = sum(map(len, self.cached))
                    return
        # Give the async caller a cancellation point after each input block.
        for raw_size, block in self._blocks():
            self.raw_size += raw_size
            self.size += len(block)
            if self.size > _REPLAY_BYTES:
                self.cached = None
            elif self.cached is not None:
                self.cached.append(block)
            yield None

    def finish(self, headers):
        if self.size >= self.raw_size or (
            self.encoding == "zstd"
            and (
                self.raw_size > _OPENAI_MAX_BYTES
                or self.raw_size > self.size * _OPENAI_MAX_RATIO
            )
        ):
            headers["Content-Length"] = str(self.raw_size)
            return self.source
        if self.prefix is not None:
            remember(self.key, self.prefix)
        headers["Content-Encoding"] = self.encoding
        headers["Content-Length"] = str(self.size)
        if self.cached is not None:
            return JSONBody(tuple(self.cached))
        return self

    def __iter__(self) -> Iterator[bytes]:
        for _, block in self._blocks():
            if block:
                yield block
