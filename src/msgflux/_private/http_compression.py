"""One compression frame with individually flushable HTTP blocks."""

import sys
import zlib
from importlib import import_module

_COMPRESSION_LEVEL = 1


def zstd_module():
    try:
        return import_module(
            "compression.zstd" if sys.version_info >= (3, 14) else "backports.zstd"
        )
    except ImportError as exc:
        raise ImportError(
            "HTTP compression requires zstd support. "
            "Install msgflux[zstd] or msgflux[service]."
        ) from exc


def new_compressor(encoding):
    if encoding == "gzip":
        return zlib.compressobj(_COMPRESSION_LEVEL, wbits=zlib.MAX_WBITS + 16)
    return zstd_module().ZstdCompressor(level=_COMPRESSION_LEVEL)


def block_compressor(encoding):
    codec = new_compressor(encoding)
    if encoding == "gzip":

        def compress(body, more):
            return codec.compress(body) + codec.flush(
                zlib.Z_SYNC_FLUSH if more else zlib.Z_FINISH
            )

    else:

        def compress(body, more):
            return codec.compress(
                body, codec.FLUSH_BLOCK if more else codec.FLUSH_FRAME
            )

    return compress
