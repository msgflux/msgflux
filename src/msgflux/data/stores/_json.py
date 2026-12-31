"""Fast JSON codec shared by the checkpoint stores.

msgspec is used whenever it is provably equivalent to the stdlib ``json``
behaviour these stores historically relied on; anything else falls back to
``json`` so stored semantics never change.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable

import msgspec

from msgflux._private.history_copy import HistoryPrefix

try:
    from msgspec_ext.json_guard import eligible as _native_eligible
except ImportError:  # Universal wheels and older msgspec-ext releases.
    _native_eligible = None

try:
    from msgspec_ext.json_guard import omit_string as _omit_string
except ImportError:
    _omit_string = None

_PAYLOAD_ENCODER = msgspec.json.Encoder()
_SORTED_PAYLOAD_ENCODER = msgspec.json.Encoder(order="sorted")

_UNSUPPORTED = object()
_MIN_TRANSIENT_CHARS = 512
_MAX_TRANSIENT_CHARS = 256 * 1024


def _encode_prepared(prepared: Any, payload: Any, *, sort_keys: bool) -> bytes | str:
    """Encode one already-prepared payload, preserving legacy JSON fallback."""
    if prepared is not _UNSUPPORTED:
        encoder = _SORTED_PAYLOAD_ENCODER if sort_keys else _PAYLOAD_ENCODER
        try:
            return encoder.encode(prepared)
        except (UnicodeEncodeError, msgspec.EncodeError, OverflowError):
            pass
    return json.dumps(payload, ensure_ascii=False, sort_keys=sort_keys, default=str)


def _encode_stored(payload: Any, *, sort_keys: bool) -> bytes | str:
    """Encode a stored JSON document (item payload, state row, event).

    Plain JSON values (exact dict/list/str/int/finite float/bool/None with str
    keys) use msgspec, ~10x faster than ``json`` and decoding to the same
    value. Anything else keeps the historical ``json.dumps(default=str)``
    semantics (NaN, datetimes, sets, enums...).
    """
    prepared = _prepare(payload, transient=True)
    return _encode_prepared(prepared, payload, sort_keys=sort_keys)


def prepare_encoding_payload(payload: Any, *, transient: bool = True) -> Any:
    """Return one prepared tree reusable by canonical and storage encoders."""
    return _prepare(payload, transient=transient)


def encode_json_text(payload: Any, *, sort_keys: bool = False) -> str:
    """Return the stored JSON spelling, including legacy fallbacks."""
    encoded = _encode_stored(payload, sort_keys=sort_keys)
    return encoded.decode() if isinstance(encoded, bytes) else encoded


def encode_json_text_prepared(
    payload: Any, prepared: Any, *, sort_keys: bool = False
) -> str:
    """Encode one prepared payload without repeating transient preparation."""
    encoded = _encode_prepared(prepared, payload, sort_keys=sort_keys)
    return encoded.decode() if isinstance(encoded, bytes) else encoded


def encode_item_bytes(payload: Any) -> bytes:
    """Hash native sorted bytes directly, keeping legacy fallback spelling."""
    encoded = _encode_stored(payload, sort_keys=True)
    return (
        encoded
        if isinstance(encoded, bytes)
        else encoded.encode("utf-8", "surrogatepass")
    )


def encode_item_bytes_prepared(payload: Any, prepared: Any) -> bytes:
    """Encode canonical item bytes for a payload prepared once."""
    encoded = _encode_prepared(prepared, payload, sort_keys=True)
    return (
        encoded
        if isinstance(encoded, bytes)
        else encoded.encode("utf-8", "surrogatepass")
    )


_DECODER = msgspec.json.Decoder()


def decode_json_text(text: str | bytes) -> Any:
    """Decode stored JSON; msgspec rejects exactly what it would decode differently.

    ``NaN``/``Infinity``, out-of-range floats and lone surrogates raise in
    msgspec and are then decoded by ``json`` with its historical semantics.
    """
    try:
        return _DECODER.decode(text)
    except msgspec.DecodeError:
        return json.loads(text)


def encode_canonical_json(value: Any) -> bytes:
    """Deterministic sorted, compact UTF-8 JSON for content addressing.

    Callers pass validated JSON-native values (finite floats, str keys).
    """
    return _SORTED_PAYLOAD_ENCODER.encode(value)


def is_plain_json(value: Any) -> bool:
    """Qualify optional optimizations without copying or invoking user hooks.

    Full APIs accept opaque objects and Mapping subclasses. Only exact native
    JSON containers/scalars are eligible for automatic fingerprints, so an
    optional optimization never calls an opaque object's iteration/conversion
    methods. The active set is bounded by nesting depth and rejects cycles.
    """
    return _prepare(value, transient=False) is not _UNSUPPORTED


def _prepare(value: Any, *, transient: bool) -> Any:
    remaining = _MAX_TRANSIENT_CHARS if transient else 0
    if _native_eligible is not None and _native_eligible(
        value, _MIN_TRANSIENT_CHARS, remaining
    ):
        return value
    try:
        return _JSONInput(remaining).prepare(value)
    except RecursionError:
        return _UNSUPPORTED


class _JSONInput(msgspec.Struct):
    """Validate an encoder input and only rebuild paths to temporary text."""

    remaining: int
    active: set[int] = msgspec.field(default_factory=set)

    def prepare(self, value: Any) -> Any:
        kind = type(value)
        if kind is str:
            # CPython can attach a second, UTF-8 representation to a live
            # string when msgspec encodes it. A distinct temporary string
            # lets that cache die with the item. Bound this per encoding.
            if (
                _MIN_TRANSIENT_CHARS <= len(value) <= self.remaining
                and not value.isascii()
            ):
                self.remaining -= len(value)
                return "".join((value, ""))
            return value
        if value is None or kind is bool or kind is int:
            return value
        if kind is float:
            return value if math.isfinite(value) else _UNSUPPORTED
        if kind is not list and kind is not dict:
            return _UNSUPPORTED
        return self._container(value)

    def _container(self, value):
        identity = id(value)
        if identity in self.active:
            return _UNSUPPORTED
        self.active.add(identity)
        try:
            patches = None
            is_dict = type(value) is dict
            pairs = value.items() if is_dict else enumerate(value)
            for key, item in pairs:
                if is_dict and type(key) is not str:
                    return _UNSUPPORTED
                child = self.prepare(item)
                if child is _UNSUPPORTED:
                    return _UNSUPPORTED
                if child is not item:
                    if patches is None:
                        patches = {}
                    patches[key] = child
            return _apply_patches(value, patches)
        finally:
            self.active.remove(identity)


def _apply_patches(value, patches):
    # Only copy a container after validating all keys. An opaque key could
    # otherwise run user-defined equality or hashing code on assignment.
    if not patches:
        return value
    result = value.copy()
    for key, child in patches.items():
        result[key] = child
    return result


def _hash_item(digest, item, *, transient: bool = True, scratch=None):
    """Update the digest and lend the validated input for immediate encoding."""
    prepared = _prepare(item, transient=transient)
    if prepared is _UNSUPPORTED:
        raise ValueError("Automatic checkpoint hashing requires plain JSON items")
    if scratch is None:
        encoded = encode_canonical_json(prepared)
    else:
        _SORTED_PAYLOAD_ENCODER.encode_into(prepared, scratch)
        encoded = scratch
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)
    return prepared


def _projected_payload(digest, item, scratch: bytearray) -> bytes | bytearray:
    """Hash the occurrence before projecting its payload into private scratch."""
    prepared = _hash_item(digest, item, scratch=scratch if _omit_string else None)
    if _omit_string is not None and _omit_string(scratch, b'"item_id"'):
        return scratch
    payload = prepared.copy()
    del payload["item_id"]
    return encode_canonical_json(payload)


def fingerprint_items(
    items: Iterable[Any], prefix_count: int, *, transient: bool = True
) -> tuple[str, str]:
    """Return the existing length-framed prefix and full checkpoint hashes.

    Sample a single SHA-256 stream at the prefix boundary. Each item is
    qualified once before canonical encoding, using O(largest item) scratch.
    Set transient=False for repeatedly rehashed, mutable histories to allow
    the interpreter to reuse its cached UTF-8 representation.
    """
    prefix, digest = fingerprint_state(items, prefix_count, transient=transient)
    return prefix, digest.hexdigest()


def fingerprint_state(
    items: Iterable[Any], prefix_count: int, *, transient: bool = True
) -> tuple[str, Any]:
    """Retain the resumable SHA-256 state without retaining the input items."""
    digest = hashlib.sha256()
    prefix = digest.hexdigest()
    for index, item in enumerate(items, 1):
        _hash_item(digest, item, transient=transient)
        if index == prefix_count:
            prefix = digest.hexdigest()
    return prefix, digest


def extend_fingerprint(digest: Any, items: Iterable[Any]) -> None:
    """Add length-framed items to a private hash state."""
    for item in items:
        _hash_item(digest, item)


def fingerprint_append(
    items: list[Any], count: int, suffix: list[Any], owner: HistoryPrefix
) -> tuple[str, str]:
    """Hash the same length-framed stream as fingerprint_items, resuming if safe."""
    saved = owner.saved
    if saved is not None and saved[0] == count:
        digest = saved[1].copy()
    else:
        digest = hashlib.sha256()
        for index in range(count):
            _hash_item(digest, items[index])
    prefix = digest.hexdigest()
    extend_fingerprint(digest, suffix)
    # This is a memo of the live history, independent of store publication.
    # The planner still compares its prefix against the acknowledged tracker.
    if owner.exclusive:
        owner.saved = (count + len(suffix), digest)
    return prefix, digest.hexdigest()
