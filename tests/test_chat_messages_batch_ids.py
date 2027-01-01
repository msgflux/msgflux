from copy import deepcopy
from typing import Any

import pytest

from msgflux.chat_messages import ChatMessages


def _message(content: str, *, item_id: Any = None) -> dict[str, Any]:
    item: dict[str, Any] = {
        "type": "message",
        "role": "user",
        "content": content,
    }
    if item_id is not None:
        item["item_id"] = item_id
    return item


def _item_ids(messages: ChatMessages) -> list[Any]:
    return [item["item_id"] for item in messages]


def _assert_unique_non_empty_ids(messages: ChatMessages) -> None:
    item_ids = _item_ids(messages)
    assert all(isinstance(item_id, str) and item_id for item_id in item_ids)
    assert len(set(item_ids)) == len(item_ids)


def test_constructor_reuses_explicit_ids_and_reassigns_duplicates():
    messages = ChatMessages(
        [
            _message("first", item_id="itm_shared"),
            _message("duplicate", item_id="itm_shared"),
            _message("missing"),
            _message("empty", item_id=""),
            _message("wrong-type", item_id=123),
        ]
    )

    assert _item_ids(messages)[0] == "itm_shared"
    assert _item_ids(messages)[1] != "itm_shared"
    _assert_unique_non_empty_ids(messages)


def test_extend_reuses_one_id_set_for_the_whole_batch():
    messages = ChatMessages([_message("existing", item_id="itm_existing")])
    messages.extend(
        [
            _message("explicit", item_id="itm_explicit"),
            _message("collides-with-existing", item_id="itm_existing"),
            _message("collides-with-batch", item_id="itm_explicit"),
            _message("generated"),
        ]
    )

    assert messages[0]["item_id"] == "itm_existing"
    assert messages[1]["item_id"] == "itm_explicit"
    assert messages[2]["item_id"] != "itm_existing"
    assert messages[3]["item_id"] != "itm_explicit"
    _assert_unique_non_empty_ids(messages)


def test_extend_from_chat_messages_preserves_ids_without_sharing_items():
    source = ChatMessages(
        [
            _message("first", item_id="itm_first"),
            _message("second", item_id="itm_second"),
        ]
    )
    target = ChatMessages()

    target.extend(source)

    assert _item_ids(target) == _item_ids(source)
    assert target[0] is not source[0]
    target[0]["content"] = "changed"
    assert source[0]["content"] == "first"


def test_copy_preserves_ids_and_deep_copies_items_and_metadata():
    source = ChatMessages(
        [
            _message("first", item_id="itm_first"),
            _message("second", item_id="itm_second"),
        ]
    )
    source.metadata["branch"] = {"items": ["original"]}

    copied = source.copy()

    assert _item_ids(copied) == _item_ids(source)
    assert _item_ids(deepcopy(source)) == _item_ids(source)
    assert copied[0] is not source[0]
    copied[0]["content"] = "changed"
    copied.metadata["branch"]["items"].append("copied")
    assert source[0]["content"] == "first"
    assert source.metadata["branch"]["items"] == ["original"]


def test_copy_preserves_legacy_hydrated_ids():
    state = {
        "items": [{"type": "message", "role": "user", "content": "legacy"}],
        "thread_id": "thread_1",
        "namespace": "agent:test",
    }
    messages = ChatMessages()
    messages._hydrate_state(state)

    copied = messages.copy()

    assert _item_ids(copied) == _item_ids(messages)
    assert len(set(_item_ids(copied))) == 1


def test_append_and_insert_preserve_explicit_ids_without_duplicates():
    messages = ChatMessages([_message("existing", item_id="itm_existing")])

    messages.append(_message("appended", item_id="itm_appended"))
    messages.insert(0, _message("inserted", item_id="itm_appended"))

    assert messages[0]["item_id"] != "itm_appended"
    assert messages[1]["item_id"] == "itm_existing"
    assert messages[2]["item_id"] == "itm_appended"
    _assert_unique_non_empty_ids(messages)


def test_extended_tool_calls_receive_isolated_ids():
    messages = ChatMessages()
    messages.extend(
        [
            {
                "role": "assistant",
                "content": "calling tools",
                "item_id": "itm_assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "function": {"name": "first", "arguments": "{}"},
                    },
                    {
                        "id": "call_2",
                        "function": {"name": "second", "arguments": "{}"},
                    },
                ],
            }
        ]
    )

    assert [item["type"] for item in messages] == [
        "message",
        "function_call",
        "function_call",
    ]
    assert messages[0]["item_id"] == "itm_assistant"
    _assert_unique_non_empty_ids(messages)


def test_setitem_can_reuse_the_replaced_id_but_not_other_ids():
    messages = ChatMessages(
        [
            _message("first", item_id="itm_first"),
            _message("second", item_id="itm_second"),
        ]
    )

    messages[0] = _message("replacement", item_id="itm_first")
    assert messages[0]["item_id"] == "itm_first"

    messages[0] = _message("collision", item_id="itm_second")
    assert messages[0]["item_id"] != "itm_second"
    _assert_unique_non_empty_ids(messages)


def test_extend_keeps_partial_mutation_when_an_item_fails():
    messages = ChatMessages([_message("existing", item_id="itm_existing")])

    with pytest.raises(TypeError):
        messages.extend(
            [
                _message("kept", item_id="itm_kept"),
                "not-a-mapping",
                _message("never-added"),
            ]
        )

    assert [item["content"] for item in messages] == ["existing", "kept"]
    _assert_unique_non_empty_ids(messages)


def test_extend_keeps_partial_mutation_when_a_generator_fails():
    messages = ChatMessages()

    def broken_items():
        yield _message("generated", item_id="itm_generated")
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        messages.extend(broken_items())

    assert [item["content"] for item in messages] == ["generated"]
    _assert_unique_non_empty_ids(messages)


def test_extend_rescans_when_a_generator_appends_between_yields():
    messages = ChatMessages()

    def items():
        yield _message("first")
        messages.append(_message("injected", item_id="itm_mid"))
        yield _message("yielded", item_id="itm_mid")

    messages.extend(items())

    assert [item["content"] for item in messages] == ["first", "injected", "yielded"]
    assert messages[1]["item_id"] == "itm_mid"
    assert messages[2]["item_id"] != "itm_mid"
    _assert_unique_non_empty_ids(messages)


def test_extend_rescans_when_a_generator_mutates_an_existing_id():
    messages = ChatMessages()

    def items():
        yield _message("first", item_id="itm_first")
        messages[0]["item_id"] = "itm_changed"
        yield _message("second", item_id="itm_changed")

    messages.extend(items())

    assert [item["content"] for item in messages] == ["first", "second"]
    assert messages[0]["item_id"] == "itm_changed"
    assert messages[1]["item_id"] != "itm_changed"
    _assert_unique_non_empty_ids(messages)


class _CountingItems(list):
    def __init__(self, items=()):
        super().__init__(items)
        self.iteration_count = 0

    def __iter__(self):
        self.iteration_count += 1
        return super().__iter__()


def test_generated_occurrences_do_not_scan_prior_ids():
    messages = ChatMessages()
    prior = _CountingItems([_message("seed", item_id="itm_seed")])
    messages._items = prior
    messages.add_assistant("answer")
    messages.add_tool("tool", "output")
    messages.extend([_message("missing"), _message("invalid", item_id="")])
    assert prior.iteration_count == 0
    _assert_unique_non_empty_ids(messages)


def test_extend_scans_existing_items_once_per_stable_sequence_batch():
    messages = ChatMessages()
    messages._items = _CountingItems(
        _message(f"existing-{index}", item_id=f"itm_existing_{index}")
        for index in range(50)
    )

    messages.extend(
        [_message(f"new-{index}", item_id=f"x{index}") for index in range(25)]
    )

    assert messages._items.iteration_count == 1
    assert len(messages) == 75
    _assert_unique_non_empty_ids(messages)


def test_constructor_copy_and_prefix_copy_scan_ids_once(monkeypatch):
    scans: list[int] = []
    original_item_id_set = ChatMessages._item_id_set

    def counting_item_id_set(self, *args, **kwargs):
        scans.append(len(self._items))
        return original_item_id_set(self, *args, **kwargs)

    monkeypatch.setattr(ChatMessages, "_item_id_set", counting_item_id_set)

    source = ChatMessages(
        [
            _message(f"existing-{index}", item_id=f"itm_existing_{index}")
            for index in range(50)
        ]
    )
    assert scans == [0]

    scans.clear()
    copied = source.copy()
    assert scans == [0]
    assert len(copied) == 50
    _assert_unique_non_empty_ids(copied)

    scans.clear()
    through = source.through_item(source[10]["item_id"])
    assert scans == [0]
    assert len(through) == 11
    assert _item_ids(through) == _item_ids(source)[:11]
    _assert_unique_non_empty_ids(through)


@pytest.mark.parametrize("base", [list, tuple])
def test_extend_rescans_effectful_sequence_subclasses(base):
    messages = ChatMessages()

    class EffectfulItems(base):
        def __iter__(self):
            yield _message("first", item_id="itm_a")
            messages[0]["item_id"] = "itm_changed"
            yield _message("second", item_id="itm_changed")

    messages.extend(EffectfulItems())

    assert messages[0]["item_id"] == "itm_changed"
    assert messages[1]["item_id"] != "itm_changed"
    _assert_unique_non_empty_ids(messages)


@pytest.mark.parametrize("take_ownership", [False, True])
def test_hydration_preserves_legacy_ids_and_rejects_duplicates(take_ownership):
    state = {"items": [_message("old")], "metadata": {"nested": [1]}}
    saved = deepcopy(state)
    chat = ChatMessages()
    chat._hydrate_state(state, take_ownership=take_ownership)
    expected = ChatMessages()
    expected._hydrate_state(saved)
    assert chat[0]["item_id"] == expected[0]["item_id"]
    chat.metadata["nested"].append(2)
    if not take_ownership:
        assert state == saved
    duplicate = {
        "items": [_message("first", item_id="a"), _message("second", item_id="a")]
    }
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        chat._hydrate_state(duplicate, take_ownership=take_ownership)


def test_explicit_id_sees_generated_id_in_same_normalization(monkeypatch):
    ids = iter(["first", "second"])
    monkeypatch.setattr("msgflux.chat_messages.new_item_id", lambda: next(ids))
    messages = ChatMessages()
    messages.add_response_items(
        [
            {
                "role": "assistant",
                "reasoning_content": "why",
                "content": "result",
                "item_id": "first",
            }
        ]
    )
    assert _item_ids(messages) == ["first", "second"]


def _private_checkpoint(items):
    from msgflux.data.stores._json import fingerprint_state

    messages = ChatMessages()
    messages._hydrate_state({"items": items}, take_ownership=True)
    messages._prefix.saved = (len(items), fingerprint_state(items, 0)[1])
    return messages


def test_stream_copy_detaches_nested_values_and_retains_private_digest():
    messages = _private_checkpoint(
        [
            _message("question", item_id="a"),
            {
                "type": "reasoning",
                "role": "assistant",
                "text": "thinking",
                "item_id": "b",
            },
            {"type": "function_call", "arguments": {"values": [1]}, "item_id": "c"},
        ]
    )
    messages.metadata["tags"] = ["source"]
    cloned = messages._copy_for_stream()
    assert cloned._prefix.saved is messages._prefix.saved
    assert cloned._to_state() == messages.copy()._to_state()
    cloned[2]["arguments"]["values"].append(2)
    cloned.metadata["tags"].clear()
    assert cloned._prefix.saved is None
    assert messages._prefix.saved is not None
    assert messages.metadata["tags"] == ["source"]
    assert messages[2]["arguments"]["values"] == [1]


@pytest.mark.parametrize(
    "item",
    [
        {"type": "reasoning", "content": "legacy", "item_id": "a"},
        {"type": "model_configuration", "reasoning_effort": " high ", "item_id": "a"},
        {"role": "assistant", "content": "legacy", "item_id": "a"},
    ],
)
def test_stream_copy_renormalizes_legacy_history_without_digest(item):
    messages = _private_checkpoint([item])
    cloned = messages._copy_for_stream()
    assert cloned._to_state() == messages.copy()._to_state()
    assert cloned._prefix.saved is None


def _reasoning(**extra):
    return {
        "type": "reasoning",
        "item_id": "r",
        "role": "assistant",
        "text": "thinking",
        **extra,
    }


def test_stream_copy_skips_recursive_comparison_of_canonical_reasoning(monkeypatch):
    messages = _private_checkpoint([_reasoning(provider_state={"parts": [1, 2]})])

    def unexpected(*args):
        pytest.fail("Canonical reasoning should not require recursive comparison")

    monkeypatch.setattr("msgflux.chat_messages.same_history_copy", unexpected)
    cloned = messages._copy_for_stream()
    assert cloned._to_state() == messages.copy()._to_state()
    assert cloned._prefix.saved is messages._prefix.saved
    cloned[0]["provider_state"]["parts"].clear()
    assert messages[0]["provider_state"]["parts"] == [1, 2]


@pytest.mark.parametrize(
    "legacy", ["content", "reasoning_content", "reasoning_text", "think"]
)
def test_stream_copy_removes_legacy_fields_even_with_canonical_text(legacy):
    messages = _private_checkpoint([_reasoning(**{legacy: None})])
    cloned = messages._copy_for_stream()
    assert cloned._to_state() == messages.copy()._to_state()
    assert cloned._prefix.saved is None
    assert legacy not in cloned[0]


@pytest.mark.parametrize(
    "method", ["_extract_reasoning_content", "_normalize_detached_item"]
)
@pytest.mark.parametrize("verified", [False, True])
def test_stream_copy_honors_custom_reasoning_methods(monkeypatch, method, verified):
    from msgflux._private.history_copy import StreamFormat

    messages = _private_checkpoint([_reasoning()])
    window = None
    if verified:
        messages._stream_baseline = messages._to_state()
        window = (messages._prefix.saved, ("r", None), StreamFormat((1, 0)))
    if method == "_extract_reasoning_content":
        monkeypatch.setattr(ChatMessages, method, lambda self, item: "changed")
    else:
        monkeypatch.setattr(
            ChatMessages, method, lambda self, item: [dict(item, text="changed")]
        )
    cloned = messages._copy_for_stream(stream_window=window)
    assert cloned._prefix.saved is None
    assert cloned[0]["text"] == "changed"


def test_stream_copy_preserves_aliases_and_custom_copy():
    shared = ["text"]
    messages = _private_checkpoint(
        [dict(_message("question", item_id="a"), a=shared, b=shared)]
    )
    cloned = messages._copy_for_stream()
    assert cloned._prefix.saved is None
    assert cloned[0]["a"] is cloned[0]["b"]
    assert cloned[0]["a"] is not shared
    messages.copy = lambda: cloned
    assert messages._copy_for_stream() is cloned


def test_stream_clone_reuses_only_a_private_tree_check(monkeypatch):
    from msgflux._private import history_copy

    messages = _private_checkpoint([_message("hello", item_id="a")])
    snapshot = messages._to_state()
    assert messages._prefix.tree_size == 1
    visited = []
    check = history_copy._is_history_tree
    native = history_copy._copy_tree

    def record_native(value):
        if native is not None and value is messages._owned_items:
            visited.append(len(value))
        return native(value) if native is not None else None

    def record_slow(value, seen):
        if seen is None and value is messages._owned_items:
            visited.append(len(value))
        return check(value, seen)

    if native is not None:
        monkeypatch.setattr(history_copy, "_copy_tree", record_native)
    monkeypatch.setattr(history_copy, "_is_history_tree", record_slow)
    copied = messages._copy_for_stream()
    assert not visited
    assert copied._to_state() == snapshot
    assert copied._owned_items[0] is not messages._owned_items[0]
    messages.add_assistant("reply")
    messages._to_state()
    assert visited == [2]
    assert messages._prefix.tree_size == 2
    shared = []
    messages[0]["metadata"] = {"a": shared, "b": shared}
    assert messages._prefix.tree_size is None
    edited = messages._to_state()["items"][0]["metadata"]
    assert edited["a"] is edited["b"] and edited["a"] is not shared


def test_tree_check_is_invalidated_by_annotation_and_replacement():
    from msgflux._private.response_metadata import attach_response_metadata

    messages = _private_checkpoint(
        [dict(_message("reply", item_id="a"), role="assistant")]
    )
    state = messages._to_state()
    assert messages._prefix.tree_size == 1
    attach_response_metadata(messages, {"usage": {"output_tokens": 2}}, after_index=0)
    assert messages._prefix.tree_size is None
    messages._to_state()
    assert messages._prefix.tree_size == 1
    messages._hydrate_state(state, take_ownership=True)
    assert messages._prefix.tree_size is None


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_tool_output_extends_verified_tree_without_rescanning(
    batch, legacy, monkeypatch
):
    from msgflux._private import history_copy

    messages = _private_checkpoint([_message("hello", item_id="a")])
    messages._to_state()
    original = history_copy._is_history_tree

    def check(value, seen):
        assert value is not messages._owned_items
        return original(value, seen)

    monkeypatch.setattr(history_copy, "_is_history_tree", check)
    output = {"parts": ["result"]}
    item = {"type": "function_call_output", "output": output, "item_id": "a"}
    if legacy:
        item = {"role": "tool", "tool_call_id": "call", "content": output}
    if batch:
        messages.extend([item, item])
    else:
        messages.append(item)
    output["parts"].clear()
    snapshot = messages._to_state()["items"]
    assert len(snapshot) == (3 if batch else 2)
    assert len({entry["item_id"] for entry in snapshot}) == len(snapshot)
    assert snapshot[1]["output"]["parts"] == ["result"]
    snapshot[1]["output"]["parts"].clear()
    assert messages._to_state()["items"][-1]["output"]["parts"] == ["result"]
    messages[0]["content"] = "edited"
    assert messages._prefix.tree_size is None


@pytest.mark.parametrize("custom", [False, True])
def test_tool_output_preserves_aliases_with_fallback_or_custom_normalizer(custom):
    messages = _private_checkpoint([_message("hello", item_id="a")])
    messages._to_state()
    shared = ["result"]
    item = {"type": "function_call_output", "output": [shared, shared]}
    if custom:
        messages._normalize_item = lambda _: [item]
    messages.append(item)
    assert messages._prefix.tree_size != len(messages)
    left, right = messages._to_state()["items"][-1]["output"]
    assert left is right
    assert left is not shared


def test_shared_stream_format_stops_before_legacy_suffix():
    from msgflux._private.history_copy import StreamFormat

    messages = _private_checkpoint(
        [
            _message("first", item_id="a"),
            {"type": "reasoning", "content": "legacy", "item_id": "b"},
        ]
    )
    messages._stream_baseline = messages._to_state()
    proof = StreamFormat((1, 0))
    cloned = messages._copy_for_stream(
        stream_window=(messages._prefix.saved, ("b", None), proof)
    )
    assert proof.through == 1
    assert cloned._prefix.saved is None
    assert cloned._to_state() == messages.copy()._to_state()


def test_shared_stream_only_inspects_unverified_suffix(monkeypatch):
    from msgflux import chat_messages
    from msgflux._private.history_copy import StreamFormat

    messages = _private_checkpoint([_reasoning(), _message("next", item_id="s")])
    messages._stream_baseline = messages._to_state()
    proof = StreamFormat((1, 0))
    checked = []
    original = chat_messages._PASSTHROUGH_ITEMS

    class ObserveKinds:
        def __contains__(self, kind):
            checked.append(kind)
            return kind in original

    monkeypatch.setattr(chat_messages, "_PASSTHROUGH_ITEMS", ObserveKinds())
    cloned = messages._copy_for_stream(
        stream_window=(messages._prefix.saved, ("s", None), proof)
    )
    assert checked == ["message"]
    assert proof.through == len(messages)
    assert cloned._shared_count == len(messages)


def test_restore_ids_declined_guard_keeps_legacy_and_duplicate_handling(monkeypatch):
    import msgflux.chat_messages as chat

    calls = []

    def decline(rows, field):
        calls.append((rows, field))
        return False

    monkeypatch.setattr(chat, "_unique_strings", decline)
    rows = [_message("old"), _message("current", item_id="explicit")]
    messages = ChatMessages()
    messages._restore_item_ids(rows)
    assert calls == [(rows, "item_id")]
    assert rows[0]["item_id"]
    assert rows[1]["item_id"] == "explicit"
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        messages._restore_item_ids([*rows, rows[0].copy()])


@pytest.mark.parametrize("native", [False, True])
def test_extend_detaches_stream_items_and_preserves_root_cycles(monkeypatch, native):
    from collections import UserDict

    from msgflux._private import history_copy

    if not native:
        monkeypatch.setattr(history_copy, "_copy_flat", None)
    flat = _message("answer")
    nested = _message("nested")
    shared = []
    nested.update(left=shared, right=shared)
    nested["source"] = nested
    wrapped = UserDict(_message("wrapped"))
    messages = ChatMessages()
    messages.extend([flat, nested, wrapped])
    assert all("item_id" not in item for item in (flat, nested, wrapped))
    flat["content"] = "changed"
    wrapped["content"] = "changed"
    shared.append("changed")
    assert messages[0]["content"] == "answer"
    assert messages[2]["content"] == "wrapped"
    item = messages[1]
    assert item["left"] == []
    assert item["left"] is item["right"]
    assert item["source"] is not item
    assert item["source"]["source"] is item["source"]
    assert "item_id" not in item["source"]


def test_stream_copy_retains_measured_context_prefix():
    from msgflux.models.types import ChatCompletionModel, _json_tree_size

    if _json_tree_size is None:
        pytest.skip("native JSON sizing unavailable")
    source = _private_checkpoint([_message("original", item_id="a")])
    model = ChatCompletionModel()
    expected = model.count_context_tokens(source)
    copied = source._copy_for_stream()
    assert copied._prefix.context_size == source._prefix.context_size
    assert model.count_context_tokens(copied) == expected
    copied[0]["content"] = "changed" * 200
    assert copied._prefix.context_size == (0, 2)
    assert model.count_context_tokens(copied) != expected
    assert model.count_context_tokens(source) == expected
