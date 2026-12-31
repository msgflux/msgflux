"""Versioned payloads for SQLite message items. Addresses always use sorted JSON."""

import sys
from functools import cache
from typing import Annotated, Any, Generic, TypeVar

import msgspec

from msgflux.data.stores import _json

try:
    from msgspec_ext.json_guard import msgpack_map as _msgpack_map
except ImportError:
    _msgpack_map = None

_ITEM_TAG = 1
_Value = TypeVar("_Value")
_FAST_DEPTH = 5


class _ItemV1(
    msgspec.Struct,
    Generic[_Value],
    array_like=True,
    tag=_ITEM_TAG,
    frozen=True,
    forbid_unknown_fields=True,
):
    """A two-element MessagePack array containing the version and item."""

    payload: dict[str, _Value]


_ENCODER = msgspec.msgpack.Encoder()
_DECODER = msgspec.msgpack.Decoder(_ItemV1[Any])
# Admission has already checked the JSON domain of these immutable rows.
decode_validated_frame = _DECODER.decode


@cache
def typed_item_decoder():
    # Validate common message shapes in the decoder itself. Deeper tool
    # arguments can still take the recursive path without a format limit.
    limit = sys.float_info.max
    finite = Annotated[float, msgspec.Meta(ge=-limit, le=limit)]
    scalar = int | str | bool | None | finite
    value = scalar
    for _ in range(_FAST_DEPTH):
        value = scalar | list[value] | dict[str, value]
    return msgspec.msgpack.Decoder(_ItemV1[value])


def encode_msgpack_item_prepared(payload: dict[str, Any], prepared: Any) -> str | bytes:
    """Encode one prepared item, falling back to legacy JSON text."""
    if prepared is not _json._UNSUPPORTED:
        try:
            return _ENCODER.encode(_ItemV1(prepared))
        except (OverflowError, UnicodeEncodeError, msgspec.EncodeError):
            pass
    return _json.encode_json_text(payload)


def encode_msgpack_item(payload: dict[str, Any]) -> str | bytes:
    """Keep JSON behavior for non-native values and integers outside MessagePack."""
    prepared = _json._prepare(payload, transient=True)
    return encode_msgpack_item_prepared(payload, prepared)


try:
    from msgspec_ext.json_guard import capture_indexed_maps as _capture_indexed_maps
except ImportError:
    capture_indexed_items = None
else:

    def capture_indexed_items(rows, batch, validator, budget, overhead):
        return _capture_indexed_maps(
            rows, batch, _ITEM_TAG, validator, "item_id", budget, overhead
        )


try:
    from msgspec_ext.json_guard import validate_indexed_maps as _validate_indexed_maps
except ImportError:
    validate_indexed_items = None
else:

    def validate_indexed_items(rows, count, validator):
        """Validate indexed V1 rows and report the first missing position."""
        return _validate_indexed_maps(rows, count, _ITEM_TAG, validator)


def verified_item_frame(data: str | bytes) -> bool:
    """Recognize a subset of V1 rows without materializing their payload."""
    return _msgpack_map is not None and _msgpack_map(data, _ITEM_TAG)


def decode_item_blob(data: bytes) -> dict[str, Any]:
    """Validate the tagged binary row and reject values outside the JSON domain."""
    try:
        return typed_item_decoder().decode(data).payload
    except msgspec.ValidationError:
        return decode_extended_item(data)


def decode_extended_item(data: bytes) -> dict[str, Any]:
    # A valid tool argument may be deeper than the fast schema. This
    # decoder still enforces the envelope, version and payload shape.
    item = _DECODER.decode(data).payload
    if not _json.is_plain_json(item):
        raise ValueError("Checkpoint message item contains a non-JSON value") from None
    return item
