"""Cache system for model responses with insertion-order eviction."""

import hashlib
import json
import math
from typing import Any, Dict, Optional

import msgspec

from msgflux._private.history_copy import history_text_digests

try:
    from msgspec_ext.json_guard import eligible as _native_eligible
except ImportError:
    _native_eligible = None

try:
    from msgspec_ext.json_guard import eligible_text_indices as _native_text_indices
except ImportError:
    _native_text_indices = None

try:
    from msgspec_ext.json_guard import ascii_buffer as _ascii_buffer
except ImportError:
    _ascii_buffer = None

_MIN_DIGEST_CHARS = 32768
_CACHE_ENCODER = msgspec.msgpack.Encoder(order="sorted")


def _plain_cache_value(value: Any) -> bool:
    """Avoid implicit conversions of richer types such as dates to strings."""
    kind = type(value)
    if kind is dict:
        return all(
            type(key) is str and _plain_cache_value(item) for key, item in value.items()
        )
    if kind is list or kind is tuple:
        return all(_plain_cache_value(item) for item in value)
    if kind is float:
        return not math.isnan(value)  # Normalize signed NaNs through JSON.
    return kind is str or kind is int or kind is bool or value is None


def generate_cache_key(**kwargs) -> str:
    """Generate a deterministic cache key from keyword arguments.

    Args:
        **kwargs: Keyword arguments

    Returns:
        A SHA256 hash string as cache key
    """
    # Filter out non-cacheable items
    cacheable_kwargs = {}
    for key, value in kwargs.items():
        # Skip stream_response and other non-deterministic params
        if key in ["stream_response"]:
            continue

        # Handle generation_schema specially
        if key == "generation_schema" and value is not None:
            # Include schema name/type for caching
            cacheable_kwargs["generation_schema_type"] = (
                value.__name__ if hasattr(value, "__name__") else str(type(value))
            )
            continue
        elif key == "tool_catalog" and hasattr(value, "cache_key_data"):
            cacheable_kwargs[key] = value.cache_key_data()
            continue

        # Convert msgspec Structs to dicts
        if hasattr(value, "__msgspec_fields__"):
            cacheable_kwargs[key] = msgspec.structs.asdict(value)
        elif isinstance(value, (list, dict, str, int, float, bool, type(None))):
            cacheable_kwargs[key] = value
        else:
            # For complex objects, use their string representation
            cacheable_kwargs[key] = str(value)

    return hashlib.sha256(_cache_key_bytes(cacheable_kwargs)).hexdigest()


def _digest_text(text: str) -> bytes:
    # The exporter pins immutable ASCII storage while hashlib releases the GIL.
    buffer = _ascii_buffer(text) if _ascii_buffer is not None else None
    return hashlib.sha256(text.encode() if buffer is None else buffer).digest()


def _encode_cache_params(params: dict) -> bytes:
    """Use binary digests only after validating a tree without binary leaves."""
    messages = params.get("messages")
    if type(messages) not in (list, tuple):
        return _CACHE_ENCODER.encode(params)
    parts = {}
    for index, item in enumerate(messages):
        if type(item) is dict:
            content = item.get("content")
            if type(content) is str and len(content) >= _MIN_DIGEST_CHARS:
                parts[index] = content
    return _encode_text_parts(params, messages, parts)


def _encode_text_parts(params, messages, parts):
    if parts:
        digests = history_text_digests(list(parts.values()), _digest_text)
        copied = list(messages)
        for index, content in parts.items():
            copied[index] = dict(messages[index], content=digests[id(content)])
        params = dict(params, messages=copied)
    return _CACHE_ENCODER.encode(params)


def _cache_key_bytes(params: dict) -> bytes:
    """Keep JSON equivalence for enums, container subclasses and non-string keys."""
    try:
        # An empty exclusion range accepts all string lengths. The bounded
        # native walk is stricter than Python (e.g. tuples and infinities).
        if _native_text_indices is not None and type(params.get("messages")) is list:
            indices = _native_text_indices(
                params, "messages", "content", _MIN_DIGEST_CHARS
            )
            if indices is not None:
                if not indices:
                    return _CACHE_ENCODER.encode(params)
                messages = params["messages"]
                parts = {i: messages[i]["content"] for i in indices}
                return _encode_text_parts(params, messages, parts)
        elif _native_eligible is not None and _native_eligible(params, 1, 0):
            return _encode_cache_params(params)
        if _plain_cache_value(params):
            return _encode_cache_params(params)
    except (OverflowError, UnicodeEncodeError, RecursionError):
        # Large integers, unpaired surrogates or deep containers need JSON.
        pass

    try:
        encoded = json.dumps(params, sort_keys=True)
    except (TypeError, ValueError):
        return str(sorted(params.items())).encode()

    try:
        normalized = json.loads(encoded)
        # Decoding can collapse duplicate keys or reorder numeric keys.
        if json.dumps(normalized, sort_keys=True) == encoded:
            return _encode_cache_params(normalized)
    except (OverflowError, UnicodeEncodeError, RecursionError):
        pass
    return encoded.encode()


class ResponseCache:
    """Model response cache with insertion-order eviction.

    This cache is designed to be used as an instance attribute,
    allowing each model instance to have its own cache.
    """

    def __init__(self, maxsize: Optional[int] = 128):
        """Initialize response cache.

        Args:
            maxsize: Maximum number of cached responses
        """
        self.maxsize = maxsize
        self._cache = {}
        self.hits = 0
        self.misses = 0

    def get(self, cache_key: str) -> tuple[bool, Any]:
        """Get value from cache.

        Args:
            cache_key: Cache key to lookup

        Returns:
            Tuple of (hit: bool, value: Any).
            If hit is False, value is None.
        """
        if cache_key in self._cache:
            self.hits += 1
            return (True, self._cache[cache_key])
        else:
            self.misses += 1
            return (False, None)

    def set(self, cache_key: str, value: Any):
        """Set value in cache.

        Args:
            cache_key: Cache key
            value: Value to store
        """
        # If cache is full, remove oldest entry (simple FIFO for now)
        if len(self._cache) >= self.maxsize and cache_key not in self._cache:
            # Remove first inserted key (FIFO)
            first_key = next(iter(self._cache))
            del self._cache[first_key]

        self._cache[cache_key] = value

    def cache_info(self) -> Dict[str, int]:
        """Get cache statistics.

        Returns:
            Dict with hits, misses, maxsize, and currsize
        """
        return {
            "hits": self.hits,
            "misses": self.misses,
            "maxsize": self.maxsize,
            "currsize": len(self._cache),
        }

    def cache_clear(self):
        """Clear the cache."""
        self._cache.clear()
        self.hits = 0
        self.misses = 0
