"""Tests for model response caching system."""

from datetime import date
from enum import Enum

import pytest

from msgflux._private.history_copy import _MAX_TEXT_DIGESTS, request_history
from msgflux.chat_messages import ChatMessages
from msgflux.models import cache as model_cache
from msgflux.models.cache import ResponseCache, generate_cache_key
from msgflux.tools import ToolCatalog, ToolCatalogEntry, ToolCatalogView, ToolRef


class TestCacheKeyGeneration:
    """Tests for cache key generation."""

    @pytest.mark.parametrize("chunk", ["a\x00", "á", "😀"])
    def test_text_buffer_key_matches_utf8_encoding(self, monkeypatch, chunk):
        messages = [{"content": chunk * model_cache._MIN_DIGEST_CHARS}]
        actual = generate_cache_key(messages=messages)
        monkeypatch.setattr(model_cache, "_ascii_buffer", None)
        assert generate_cache_key(messages=messages) == actual

    def test_reuse_owned_content_across_appends(self, monkeypatch):
        history = ChatMessages()
        text = "á" * model_cache._MIN_DIGEST_CHARS
        history.add_user(text)
        original = model_cache._digest_text
        calls = []

        def count(value):
            calls.append(value)
            return original(value)

        monkeypatch.setattr(model_cache, "_digest_text", count)
        with request_history(history):
            first = generate_cache_key(messages=history.to_chatml())
            history.add_assistant("ok")
            projected = history.to_chatml()
            second = generate_cache_key(messages=projected)
            assert calls == [text]
            assert first != second
            assert projected[0]["content"] == text
            assert (
                generate_cache_key(messages=projected, _account_name="other") != second
            )
            assert (
                generate_cache_key(messages=[dict(projected[0], role="assistant")])
                != first
            )
            assert calls == [text]
            history[0]["content"] = text + "!"
            assert history._prefix.text_digests is None
            assert generate_cache_key(messages=history.to_chatml()) != second
        assert generate_cache_key(messages=projected) == second

    def test_digest_ownership_and_restoration(self):
        text = "x" * model_cache._MIN_DIGEST_CHARS
        history = ChatMessages()
        history.add_user(text)
        state = history._to_state()
        with request_history(history):
            generate_cache_key(messages=[{"role": "system", "content": text + "!"}])
            assert history._prefix.text_digests is None
            key = generate_cache_key(messages=history.to_chatml())
            assert len(history._prefix.text_digests) == 1
            history._hydrate_state(state, take_ownership=True)
            assert history._prefix.text_digests is None
            assert generate_cache_key(messages=history.to_chatml()) == key
            with request_history(ChatMessages()):
                assert generate_cache_key(messages=history.to_chatml()) == key

    def test_digest_memo_is_bounded_and_drops_on_invalidation(self, monkeypatch):
        monkeypatch.setattr(model_cache, "_MIN_DIGEST_CHARS", 1)
        history = ChatMessages()
        for index in range(_MAX_TEXT_DIGESTS + 2):
            history.add_user(str(index))
        projected = history.to_chatml()
        with request_history(history):
            key = generate_cache_key(messages=projected)
            assert len(history._prefix.text_digests) == _MAX_TEXT_DIGESTS
            history._prefix.invalidate_item(0)
            assert history._prefix.text_digests is None
            assert generate_cache_key(messages=projected) == key
        assert generate_cache_key(messages=projected) == key

    def test_large_text_cannot_alias_a_binary_digest(self, monkeypatch):
        monkeypatch.setattr(model_cache, "_MIN_DIGEST_CHARS", 1)
        text = "original"
        digest = model_cache._digest_text(text)
        assert generate_cache_key(messages=[{"content": text}]) != generate_cache_key(
            messages=[{"content": digest}]
        )

    @pytest.mark.parametrize("minimum", [2, 100])
    def test_native_text_indices_match_previous_guard(self, monkeypatch, minimum):
        if model_cache._native_text_indices is None:
            pytest.skip("Native text selection unavailable")
        messages = [
            {"role": "user", "content": "á🌍"},
            {"role": "assistant", "content": [{"text": "nested"}]},
            {"role": "user", "content": "last"},
        ]
        monkeypatch.setattr(model_cache, "_MIN_DIGEST_CHARS", minimum)
        with monkeypatch.context() as previous:
            previous.setattr(model_cache, "_native_text_indices", None)
            expected = generate_cache_key(messages=messages)

        def unexpected_scan(params):
            pytest.fail("native selection already examined message content")

        monkeypatch.setattr(model_cache, "_encode_cache_params", unexpected_scan)
        assert generate_cache_key(messages=messages) == expected

    def test_native_text_overflow_preserves_all_content(self, monkeypatch):
        monkeypatch.setattr(model_cache, "_MIN_DIGEST_CHARS", 1)
        messages = [{"content": str(i)} for i in range(65)]
        actual = generate_cache_key(messages=messages)
        monkeypatch.setattr(model_cache, "_native_text_indices", None)
        assert actual == generate_cache_key(messages=messages)
        messages[-1]["content"] = "changed"
        assert actual != generate_cache_key(messages=messages)

    def test_native_guard_skips_python_walk(self, monkeypatch):
        if model_cache._native_eligible is None:
            pytest.skip("Native msgspec-ext guard unavailable")
        messages = [{"role": "user", "content": "olá 🌍"}]
        with monkeypatch.context() as fallback:
            fallback.setattr(model_cache, "_native_eligible", None)
            fallback.setattr(model_cache, "_native_text_indices", None)
            expected = generate_cache_key(messages=messages)

        def unexpected_walk(value):
            pytest.fail("native validation already accepted the payload")

        monkeypatch.setattr(model_cache, "_plain_cache_value", unexpected_walk)
        assert generate_cache_key(messages=messages) == expected

    @pytest.mark.parametrize("value", [("olá",), float("inf"), [0] * 65537])
    def test_native_rejection_preserves_python_key(self, monkeypatch, value):
        key = generate_cache_key(messages=[value])
        monkeypatch.setattr(model_cache, "_native_eligible", None)
        monkeypatch.setattr(model_cache, "_native_text_indices", None)
        assert generate_cache_key(messages=[value]) == key

    def test_generate_cache_key_basic(self):
        """Test basic cache key generation."""
        key1 = generate_cache_key(messages=["Hello"], model="gpt-4")
        key2 = generate_cache_key(messages=["Hello"], model="gpt-4")
        assert key1 == key2

    def test_generate_cache_key_order_independent(self):
        """Test that kwarg order doesn't affect cache key."""
        key1 = generate_cache_key(messages=["Hello"], model="gpt-4", temperature=0.7)
        key2 = generate_cache_key(temperature=0.7, model="gpt-4", messages=["Hello"])
        assert key1 == key2

    def test_nested_json_equivalents_share_cache_key(self):
        class Role(str, Enum):
            USER = "user"

        first = {"role": Role.USER, "content": ("olá", {"b": 2, "a": 1})}
        second = {"content": ["olá", {"a": 1, "b": 2}], "role": "user"}
        assert generate_cache_key(messages=[first]) == generate_cache_key(
            messages=[second]
        )

    def test_json_normalization_preserves_duplicate_key_distinction(self):
        duplicate = {float("nan"): 1, float("nan"): 2}
        assert generate_cache_key(data=duplicate) != generate_cache_key(data={"NaN": 2})

    def test_distinct_nested_types_do_not_share_cache_keys(self):
        values = [True, 1, 1.0, None, float("inf"), "2026-01-01", date(2026, 1, 1)]
        assert len({generate_cache_key(messages=[value]) for value in values}) == len(
            values
        )

    @pytest.mark.parametrize("value", [2**80, "\ud800"])
    def test_cache_key_outside_msgpack_range(self, value):
        assert generate_cache_key(messages=[value]) != generate_cache_key(messages=[])

    def test_generate_cache_key_different_values(self):
        """Test that different values produce different keys."""
        key1 = generate_cache_key(messages=["Hello"], model="gpt-4")
        key2 = generate_cache_key(messages=["Hi"], model="gpt-4")
        assert key1 != key2

    def test_generate_cache_key_filters_stream_response(self):
        """Test that stream_response is filtered from cache key."""
        key1 = generate_cache_key(messages=["Hello"], stream_response="dummy")
        key2 = generate_cache_key(messages=["Hello"])
        assert key1 == key2

    def test_generate_cache_key_with_lists(self):
        """Test cache key with list values."""
        key1 = generate_cache_key(messages=[{"role": "user", "content": "Hello"}])
        key2 = generate_cache_key(messages=[{"role": "user", "content": "Hello"}])
        assert key1 == key2

    def test_generate_cache_key_with_nested_dict(self):
        """Test cache key with nested dict values."""
        key1 = generate_cache_key(
            messages=[{"role": "user", "content": "Hello"}],
            tool_catalog=ToolCatalog.from_function_schemas(
                schemas=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object"},
                        },
                    }
                ]
            ),
        )
        key2 = generate_cache_key(
            messages=[{"role": "user", "content": "Hello"}],
            tool_catalog=ToolCatalog.from_function_schemas(
                schemas=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object"},
                        },
                    }
                ]
            ),
        )
        assert key1 == key2

    def test_tool_catalog_view_cache_key_ignores_thread_identity(self):
        def catalog(thread_id, *, loaded=False):
            return ToolCatalogView(
                library_id="weather_tools",
                thread_id=thread_id,
                entries=(
                    ToolCatalogEntry(
                        ref=ToolRef(
                            library_id="weather_tools",
                            tool_id="get_weather",
                        ),
                        description="Get weather.",
                        input_schema={"type": "object"},
                        deferred=True,
                        loaded=loaded,
                    ),
                ),
            )

        first = generate_cache_key(tool_catalog=catalog("thread_a"))
        second = generate_cache_key(tool_catalog=catalog("thread_b"))
        loaded = generate_cache_key(tool_catalog=catalog("thread_b", loaded=True))

        assert first == second
        assert loaded != first


class TestResponseCache:
    """Tests for ResponseCache class."""

    def test_cache_initialization(self):
        """Test cache initialization."""
        cache = ResponseCache(maxsize=100)
        assert cache.maxsize == 100
        assert cache.hits == 0
        assert cache.misses == 0

    def test_cache_set_and_get(self):
        """Test basic cache set and get operations."""
        cache = ResponseCache(maxsize=10)

        # Set a value
        cache.set("key1", "value1")

        # Get the value
        hit, value = cache.get("key1")
        assert hit is True
        assert value == "value1"
        assert cache.hits == 1
        assert cache.misses == 0

    def test_cache_miss(self):
        """Test cache miss."""
        cache = ResponseCache(maxsize=10)

        # Try to get non-existent key
        hit, value = cache.get("nonexistent")
        assert hit is False
        assert value is None
        assert cache.hits == 0
        assert cache.misses == 1

    def test_cache_multiple_values(self):
        """Test caching multiple values."""
        cache = ResponseCache(maxsize=10)

        # Set multiple values
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")

        # Get all values
        hit1, value1 = cache.get("key1")
        hit2, value2 = cache.get("key2")
        hit3, value3 = cache.get("key3")

        assert all([hit1, hit2, hit3])
        assert value1 == "value1"
        assert value2 == "value2"
        assert value3 == "value3"

    def test_cache_info(self):
        """Test cache statistics."""
        cache = ResponseCache(maxsize=5)

        # Add some values
        cache.set("key1", "value1")
        cache.set("key2", "value2")

        # Access them
        cache.get("key1")
        cache.get("key2")
        cache.get("nonexistent")

        info = cache.cache_info()
        assert info["hits"] == 2
        assert info["misses"] == 1
        assert info["maxsize"] == 5

    def test_cache_clear(self):
        """Test cache clearing."""
        cache = ResponseCache(maxsize=10)

        # Set values
        cache.set("key1", "value1")
        cache.set("key2", "value2")

        # Verify they exist
        hit1, _ = cache.get("key1")
        assert hit1 is True

        # Clear cache
        cache.cache_clear()

        # Verify cache is empty and stats are reset
        info = cache.cache_info()
        assert info["currsize"] == 0
        assert info["hits"] == 0
        assert info["misses"] == 0

        # Verify key is no longer in cache (this will increment misses)
        hit2, _ = cache.get("key1")
        assert hit2 is False
        assert cache.misses == 1  # This get() call increments misses

    def test_cache_lru_eviction(self):
        """Test LRU eviction when cache is full."""
        cache = ResponseCache(maxsize=3)

        # Fill cache
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        cache.set("key3", "value3")

        # Add one more (should evict least recently used)
        cache.set("key4", "value4")

        # Check cache info
        info = cache.cache_info()
        assert info["currsize"] <= 3

    def test_cache_with_complex_objects(self):
        """Test caching complex objects."""
        cache = ResponseCache(maxsize=10)

        complex_obj = {
            "data": [1, 2, 3],
            "metadata": {"key": "value"},
            "nested": {"deep": {"value": 42}},
        }

        cache.set("complex", complex_obj)
        hit, retrieved = cache.get("complex")

        assert hit is True
        assert retrieved == complex_obj

    def test_overwrite_at_capacity_preserves_other_entries(self):
        cache = ResponseCache(maxsize=2)
        cache.set("first", 1)
        cache.set("second", 2)
        cache.set("second", 3)

        assert cache.cache_info()["currsize"] == 2
        assert cache.get("first") == (True, 1)
        assert cache.get("second") == (True, 3)

    def test_cache_overwrite(self):
        """Test overwriting cached values."""
        cache = ResponseCache(maxsize=10)

        cache.set("key1", "value1")
        cache.set("key1", "value2")  # Overwrite

        hit, value = cache.get("key1")
        assert hit is True
        assert value == "value2"


class TestCacheIntegration:
    """Integration tests for cache with models."""

    @pytest.mark.skipif(
        True,  # Skip by default as it requires OpenAI API key
        reason="Integration test requires OpenAI API key",
    )
    def test_model_cache_integration(self):
        """Test cache integration with actual model."""
        from msgflux.models import Model

        # Create model with cache
        model = Model.chat_completion(
            "openai/gpt-4o-mini",
            enable_cache=True,
            cache_size=10,
            temperature=0.0,  # Deterministic
        )

        # First call (cache miss)
        response1 = model("What is 1+1?")
        result1 = response1.consume()

        # Second identical call (cache hit)
        response2 = model("What is 1+1?")
        result2 = response2.consume()

        # Results should be identical from cache
        assert result1 == result2

        # Check cache stats
        if model._response_cache:
            stats = model._response_cache.cache_info()
            assert stats["hits"] >= 1
