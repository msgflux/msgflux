from types import SimpleNamespace

import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.models.response import ModelResponse
from msgflux.models.types import ChatCompletionModel


class PortableCompactionModel(ChatCompletionModel):
    provider = "portable"
    api_mode = "messages"
    model_id = "summary-model"

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        response = ModelResponse()
        response.set_response_type("text_generation")
        response.add("Keep decision A and unresolved action B.")
        response.metadata = {"usage": {"input_tokens": 50, "output_tokens": 10}}
        return response

    async def acall(self, **kwargs):
        return self(**kwargs)


def test_context_capacity_prefers_explicit_configuration_over_profile():
    model = PortableCompactionModel()
    model.context_length = 200_000
    model.profile = SimpleNamespace(limits=SimpleNamespace(context=100_000))

    assert model.context_capacity == 200_000


def test_context_capacity_uses_profile_and_treats_zero_as_unknown():
    model = PortableCompactionModel()
    model.profile = SimpleNamespace(limits=SimpleNamespace(context=100_000))
    assert model.context_capacity == 100_000

    model.profile = SimpleNamespace(limits=SimpleNamespace(context=0))
    assert model.context_capacity is None


def test_generic_compaction_returns_complete_portable_summary_view():
    model = PortableCompactionModel()
    messages = ChatMessages([{"role": "user", "content": "Long history"}])

    compacted = model.compact_context(messages, system_prompt="Follow policy X.")

    assert compacted.format == "messages"
    assert compacted.items == [
        {
            "role": "system",
            "content": (
                "<conversation_summary>\n"
                "Keep decision A and unresolved action B.\n"
                "</conversation_summary>"
            ),
        }
    ]
    assert compacted.usage == {"input_tokens": 50, "output_tokens": 10}
    assert model.calls[0]["messages"] is messages
    assert model.calls[0]["stream"] is False
    assert (
        "Original agent instructions:\nFollow policy X."
        in model.calls[0]["system_prompt"]
    )
    assert "tool_catalog" not in model.calls[0]


def test_generic_token_estimate_counts_materialized_view_not_canonical_history():
    model = PortableCompactionModel()
    messages = ChatMessages()
    messages.begin_turn()
    messages.add_user("x" * 3_000)
    messages.add_assistant("y" * 3_000)
    messages.end_turn()
    boundary = messages.latest_completed_turn_boundary()["item_id"]
    before = model.count_context_tokens(messages)
    messages.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {
                "format": "messages",
                "items": [{"role": "system", "content": "short summary"}],
            }
        ],
    )

    after = model.count_context_tokens(messages)

    assert after.input_tokens < before.input_tokens


@pytest.mark.asyncio
async def test_generic_async_compaction_uses_same_portable_contract():
    model = PortableCompactionModel()

    compacted = await model.acompact_context(
        ChatMessages([{"role": "user", "content": "History"}])
    )

    assert compacted.format == "messages"
    assert compacted.model_id == "summary-model"


def test_generic_compaction_rejects_empty_or_non_text_summary():
    class EmptyCompactionModel(PortableCompactionModel):
        def __call__(self, **_kwargs):
            return ModelResponse()

    with pytest.raises(TypeError, match="non-empty text"):
        EmptyCompactionModel().compact_context([])


def test_native_counter_only_borrows_private_uncompacted_history(monkeypatch):
    import msgflux.models.types as model_types

    counter = model_types._json_tree_size
    if counter is None:
        pytest.skip("native JSON sizing unavailable")
    model = PortableCompactionModel()
    messages = ChatMessages()
    messages.add_user("Olá 世界")
    borrowed = []

    def observe(payload):
        if isinstance(payload, list):
            borrowed.append(payload is messages._owned_items)
        elif payload["messages"]:
            borrowed.append(payload["messages"] is messages._owned_items)
        return counter(payload)

    monkeypatch.setattr(model_types, "_json_tree_size", observe)
    estimate = model.count_context_tokens(messages)
    assert borrowed == [True]
    messages._prefix.expose()
    assert model.count_context_tokens(messages) == estimate
    assert borrowed == [True, False]


def test_native_counter_respects_custom_context_materialization(monkeypatch):
    model = PortableCompactionModel()
    messages = ChatMessages()
    messages.add_user("long " * 100)
    replacement = ChatMessages()
    replacement.add_user("short")
    expected = model.count_context_tokens(replacement)
    monkeypatch.setattr(
        ChatMessages, "materialize_context", lambda self, **kwargs: replacement
    )
    assert model.count_context_tokens(messages) == expected


def test_incremental_context_size_counts_only_new_items_and_resets_on_edit(monkeypatch):
    import msgflux.models.types as model_types
    from msgflux._private.response_metadata import attach_response_metadata

    counter = model_types._json_tree_size
    if counter is None:
        pytest.skip("native JSON sizing unavailable")
    messages = ChatMessages()
    model = PortableCompactionModel()
    scanned = []

    def observe(value):
        if type(value) is list:
            scanned.append(len(value))
        return counter(value)

    monkeypatch.setattr(model_types, "_json_tree_size", observe)

    def check(prompt):
        estimate = model.count_context_tokens(messages, system_prompt=prompt)
        with monkeypatch.context() as patch:
            patch.setattr(model_types, "_json_tree_size", None)
            assert estimate == model.count_context_tokens(
                messages, system_prompt=prompt
            )
        assert messages._prefix.context_size == (
            len(messages),
            counter(messages._owned_items),
        )

    check(None)
    messages.add_user('Olá "東京"\n')
    check("first")
    check("second prompt")
    messages.add_assistant("answer")
    messages.add_user("follow up")
    check("third")
    assert scanned == [1, 2]
    attach_response_metadata(messages, {"usage": {"input_tokens": 1000}}, after_index=0)
    check("third")
    assert scanned == [1, 2, 3]
    messages[0]["content"] = "changed" * 500
    assert messages._prefix.context_size == (0, 2)
    actual = model.count_context_tokens(messages)
    monkeypatch.setattr(model_types, "_json_tree_size", None)
    assert actual == model.count_context_tokens(messages)


def test_native_suffix_decline_does_not_publish_partial_size(monkeypatch):
    import msgflux.models.types as model_types

    counter = model_types._json_tree_size
    if counter is None:
        pytest.skip("native JSON sizing unavailable")
    model = PortableCompactionModel()
    messages = ChatMessages()
    messages.add_user("one")
    model.count_context_tokens(messages)
    cached = messages._prefix.context_size
    messages.add_assistant("two")
    with monkeypatch.context() as patch:
        patch.setattr(
            model_types,
            "_json_tree_size",
            lambda v: None if type(v) is list else counter(v),
        )
        estimate = model.count_context_tokens(messages)
    assert messages._prefix.context_size == cached
    assert model.count_context_tokens(messages) == estimate
    assert messages._prefix.context_size[0] == len(messages)


def test_compaction_appended_during_size_check_uses_new_view(monkeypatch):
    import msgflux.models.types as model_types

    if model_types._json_tree_size is None:
        pytest.skip("native JSON sizing unavailable")
    messages = ChatMessages()
    messages.begin_turn()
    messages.add_user("old" * 500)
    messages.end_turn()
    boundary = messages.latest_completed_turn_boundary()["item_id"]
    model = PortableCompactionModel()
    original = messages._latest_compaction

    def append_after_check():
        monkeypatch.setattr(messages, "_latest_compaction", original)
        messages.add_compaction(
            compacted_through_item_id=boundary,
            views=[
                {"format": "messages", "items": [{"role": "user", "content": "short"}]}
            ],
        )
        return None

    monkeypatch.setattr(messages, "_latest_compaction", append_after_check)
    estimate = model.count_context_tokens(messages)
    assert original() is not None
    assert messages._prefix.context_size == (0, 2)
    assert estimate == model.count_context_tokens(messages)
    assert messages._prefix.context_size == (len(messages), 2)


def test_compacted_size_uses_current_view_and_only_appended_items(monkeypatch):
    import msgflux.models.types as model_types

    counter = model_types._json_tree_size
    if counter is None:
        pytest.skip("native JSON sizing unavailable")
    model = PortableCompactionModel()
    messages = ChatMessages()
    messages.begin_turn()
    messages.add_user("history")
    messages.end_turn()
    boundary = messages.latest_completed_turn_boundary()["item_id"]
    portable = {
        "format": "messages",
        "items": [{"role": "system", "content": "résumé"}],
    }
    provider = {
        "format": "provider",
        "provider": model.provider,
        "api_mode": model.api_mode,
        "items": [{"type": "compaction", "encrypted_content": "wire" * 50}],
    }
    lengths = []

    def observe(payload):
        if type(payload) is list:
            lengths.append(len(payload))
        return counter(payload)

    def compare():
        lengths.clear()
        with monkeypatch.context() as patch:
            patch.setattr(model_types, "_json_tree_size", None)
            expected = model.count_context_tokens(messages)
        assert model.count_context_tokens(messages) == expected
        return expected.input_tokens

    monkeypatch.setattr(model_types, "_json_tree_size", observe)
    compare()
    messages.add_compaction(
        compacted_through_item_id=boundary, views=[portable, provider]
    )
    first = compare()
    assert lengths == [1, 0]
    model.provider = "other"
    assert compare() < first
    assert lengths == [1]
    messages.add_user("質問")
    compare()
    assert lengths == [1, 1]
    messages.add_assistant("answer")
    model.provider = provider["provider"]
    assert compare() > first
    assert lengths == [1, 1]
    # Both operation markers follow the same boundary and must be omitted.
    messages.add_compaction(compacted_through_item_id=boundary, views=[portable])
    compare()
    assert lengths == [1, 2]


def test_compacted_estimate_uses_newest_boundary_after_provider_switch():
    model = PortableCompactionModel()
    messages = ChatMessages()
    for text in ("first", "second"):
        messages.begin_turn()
        messages.add_user(text * 200)
        messages.end_turn()
        messages.add_compaction(
            compacted_through_item_id=messages.latest_completed_turn_boundary()[
                "item_id"
            ],
            views=[
                {
                    "format": "provider",
                    "provider": text,
                    "api_mode": model.api_mode,
                    "items": [{"role": "system", "content": text}],
                }
            ],
        )
        model.provider = text
        model.count_context_tokens(messages)
    model.provider = "first"
    with pytest.raises(ValueError, match="newest compaction"):
        model.count_context_tokens(messages)
    model.provider = "second"
    messages.add_user("tail")
    before = model.count_context_tokens(messages)
    messages[-1]["content"] = "larger" * 100
    messages.add_assistant("done")
    after = model.count_context_tokens(messages)
    assert after.input_tokens > before.input_tokens + 150
