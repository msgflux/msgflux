"""Negotiate compression and flush each SSE write within a single stream."""

import sys
import zlib
from importlib import import_module

_MINIMUM_SIZE = 500
_COMPRESSION_LEVEL = 1


def _zstd_module():
    try:
        return import_module(
            "compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd"
        )
    except ImportError as exc:
        raise ImportError(
            "HTTP compression requires zstd support; install msgflux[service]."
        ) from exc


def _select_encoding(value: str) -> tuple[str | None, bool]:
    """Select an offered encoding or identity, respecting explicit exclusions."""
    if not value.strip():
        return None, True
    qualities: dict[str, float] = {}
    for item in value.split(","):
        coding, _, parameters = item.partition(";")
        coding = coding.strip().lower()
        if not coding:
            continue
        quality = 1.0
        for parameter in parameters.split(";"):
            key, separator, raw = parameter.partition("=")
            if separator and key.strip().lower() == "q":
                try:
                    quality = float(raw.strip())
                except ValueError:
                    quality = 0.0
        qualities[coding] = quality if 0 <= quality <= 1 else 0.0
    wildcard = qualities.get("*", 0.0)
    offered = [(coding, qualities.get(coding, wildcard)) for coding in ("zstd", "gzip")]
    # An implicit identity fallback does not displace an accepted coding;
    # an explicit identity preference participates in quality selection.
    identity = qualities.get("identity")
    coding, quality = max(offered, key=lambda item: item[1])
    identity_allowed = (identity is not None and identity > 0) or (
        identity is None and qualities.get("*") != 0
    )
    if quality > 0 and (identity is None or quality >= identity):
        return coding, identity_allowed
    if identity_allowed:
        return None, True
    raise ValueError("No acceptable response encoding")


def add_vary(headers, value):
    for i, (key, prior) in enumerate(headers):
        if key == b"vary":
            headers[i] = (key, prior + b", " + value)
            return
    headers.append((b"vary", value))


def _compressor(encoding):
    if encoding == "gzip":
        codec = zlib.compressobj(_COMPRESSION_LEVEL, wbits=31)

        def compress(body, more):
            return codec.compress(body) + codec.flush(
                zlib.Z_SYNC_FLUSH if more else zlib.Z_FINISH
            )

    else:
        codec = _zstd_module().ZstdCompressor(level=_COMPRESSION_LEVEL)

        def compress(body, more):
            return codec.compress(
                body, codec.FLUSH_BLOCK if more else codec.FLUSH_FRAME
            )

    return compress


def compression_middleware(app):
    _zstd_module()

    async def compressed(scope, receive, send):
        value = ",".join(
            value.decode("latin-1")
            for name, value in scope.get("headers", ())
            if name.lower() == b"accept-encoding"
        )
        try:
            encoding, identity_allowed = _select_encoding(value)
        except ValueError:
            await send(
                {
                    "type": "http.response.start",
                    "status": 406,
                    "headers": [
                        (b"content-length", b"0"),
                        (b"vary", b"Accept-Encoding"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        compress = None

        async def wrapped(message):
            nonlocal compress, pending
            if message["type"] == "http.response.start":
                headers = message["headers"]
                add_vary(headers, b"Accept-Encoding")
                fields = dict(headers)
                size = int(fields.get(b"content-length", _MINIMUM_SIZE))
                if (
                    encoding
                    and message["status"] != 204
                    and b"content-encoding" not in fields
                    and (size >= _MINIMUM_SIZE or not identity_allowed)
                ):
                    compress = _compressor(encoding)
                    headers[:] = [
                        pair for pair in headers if pair[0] != b"content-length"
                    ]
                    headers.append((b"content-encoding", encoding.encode()))
                    if b"content-length" in fields:
                        # Delay headers only for finite JSON bodies.
                        pending = message
                        return
            elif message["type"] == "http.response.body" and compress:
                body = compress(
                    message.get("body", b""), message.get("more_body", False)
                )
                if pending is not None:
                    pending["headers"].append(
                        (b"content-length", str(len(body)).encode())
                    )
                    await send(pending)
                    pending = None
                message = {**message, "body": body}
            await send(message)

        pending = None
        await app(scope, receive, wrapped)

    return compressed
