"""Central detection for the optional msgspec-ext native helpers."""

from __future__ import annotations

import platform
import sys

from msgspec_ext import sqlite_guard


# Native wheels are published for CPython 3.11-3.14 on Linux x86-64 glibc.
# Other supported targets keep the portable fallback path.
def _requires_native_guard() -> bool:
    return (
        sys.implementation.name == "cpython"
        and sys.platform == "linux"
        and platform.machine().lower() in {"x86_64", "amd64"}
        and platform.libc_ver()[0] == "glibc"
        and (3, 11) <= sys.version_info[:2] <= (3, 14)
    )


try:
    from msgspec_ext import json_guard as _json_guard
except ImportError:
    if _requires_native_guard():
        raise
    _json_guard = None


def _symbol(name: str):
    if _json_guard is None:
        return None
    try:
        return getattr(_json_guard, name)
    except AttributeError:
        if _requires_native_guard():
            raise RuntimeError(
                f"installed msgspec-ext json_guard is missing required symbol {name!r}"
            ) from None
        return None


ascii_buffer = _symbol("ascii_buffer")
capture_indexed_maps = _symbol("capture_indexed_maps")
chatml_json_parts = _symbol("chatml_json_parts")
copy_flat = _symbol("copy_flat")
copy_plain_tree = _symbol("copy_plain_tree")
distinct_strings = _symbol("distinct_strings")
eligible = _symbol("eligible")
eligible_text_indices = _symbol("eligible_text_indices")
escape_ascii = _symbol("escape_ascii")
is_plain_tree = _symbol("is_plain_tree")
json_size_cache = _symbol("json_size_cache")
json_size_step = _symbol("json_size_step")
json_string_size = _symbol("json_string_size")
json_text_parts = _symbol("json_text_parts")
json_tree_size = _symbol("json_tree_size")
json_utf8_blocks = _symbol("json_utf8_blocks")
msgpack_map = _symbol("msgpack_map")
omit_string = _symbol("omit_string")
pending_records = _symbol("pending_records")
project_chatml = _symbol("project_chatml")
project_map_prefix = _symbol("project_map_prefix")
same_plain_tree = _symbol("same_plain_tree")
string_identity_mask = _symbol("string_identity_mask")
unique_strings = _symbol("unique_strings")
validate_indexed_maps = _symbol("validate_indexed_maps")

install_sqlite_guard = sqlite_guard.install
