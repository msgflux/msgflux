from collections import UserDict
from copy import deepcopy

import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.models.types import reasoning_effort_from_history
from msgflux.models.codecs.reasoning import OpenRouterReasoningCodec
from msgflux.runtime import AbortSignal
from msgflux.runtime.context import (
    DEFAULT_NAMESPACE,
    ExecutionScope,
    execution_context,
    get_execution_context,
    get_execution_scope,
    thread_context,
)


def test_default_execution_scope_is_available():
    scope = get_execution_scope()

    assert scope.thread_id is None
    assert scope.namespace == DEFAULT_NAMESPACE


def test_chat_messages_deepcopy_does_not_copy_runtime_stream_lock():
    messages = ChatMessages([{"role": "user", "content": "hello"}])

    copied = deepcopy(messages)

    assert copied is not messages
    assert copied.to_items() == messages.to_items()


def test_execution_context_accepts_scope_and_explicit_overrides():
    base_scope = ExecutionScope(
        thread_id="thread_1",
        namespace="root",
        run_id="run_1",
    )

    with execution_context(scope=base_scope, namespace="agent"):
        scope = get_execution_scope()

    assert scope.thread_id == "thread_1"
    assert scope.namespace == "agent"
    assert scope.run_id == "run_1"
    assert scope.root_run_id == "run_1"


def test_execution_context_exposes_abort_signal():
    abort_signal = AbortSignal()
    scope = ExecutionScope(
        thread_id="thread_1",
        namespace="root",
        run_id="run_1",
        abort_signal=abort_signal,
    )

    with execution_context(scope=scope):
        context = get_execution_context()

    assert context["abort_signal"] is abort_signal
    assert context["scope"].abort_signal is abort_signal
    assert "abort_signal" not in scope.to_dict()


def test_chat_messages_inherit_thread_context():
    with thread_context(thread_id="user_42", namespace="support"):
        chat = ChatMessages()

    assert chat.thread_id == "user_42"
    assert chat.namespace == "support"


def test_private_effort_tracks_appends_and_resets_on_exposure():
    chat = ChatMessages()
    chat.add_user("hello")
    assert reasoning_effort_from_history(chat) is None
    assert chat._prefix.effort == (1, None)
    chat.append({"type": "model_configuration", "reasoning_effort": "low"})
    assert reasoning_effort_from_history(chat) == "low"
    chat.add_user("next")
    assert reasoning_effort_from_history(chat) == "low"
    chat.append({"type": "model_configuration", "reasoning_effort": "high"})
    assert reasoning_effort_from_history(chat) == "high"
    assert chat._prefix.effort == (len(chat), "high")
    retained = chat[-1]
    assert chat._prefix.effort == (0, None)
    retained["reasoning_effort"] = "medium"
    assert reasoning_effort_from_history(chat) == "medium"
    del retained["reasoning_effort"]
    assert reasoning_effort_from_history(chat) == "low"


def test_effort_survives_mapping_inputs_and_rechecks_restored_history():
    config = {"type": "model_configuration", "reasoning_effort": "high"}
    assert reasoning_effort_from_history([UserDict(config), None]) == "high"
    chat = ChatMessages([config])
    assert reasoning_effort_from_history(chat) == "high"
    chat._hydrate_state(
        ChatMessages([{"role": "user", "content": "hi"}])._to_state(),
        take_ownership=True,
    )
    assert reasoning_effort_from_history(chat) is None


def test_chat_messages_state_roundtrip():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    turn_id = chat.begin_turn()
    chat.add_user("What is 2+2?")
    chat.add_assistant_response("4", reasoning_content="Simple arithmetic.")
    chat.end_turn()

    state = chat._to_state()

    restored = ChatMessages()
    restored._hydrate_state(state)

    assert restored.thread_id == "thread_1"
    assert restored.namespace == "agent:test"
    assert restored.turns[0]["turn_id"] == turn_id
    assert set(state) == {"items", "metadata", "thread_id", "namespace"}
    assert [item["event"] for item in state["items"] if item.get("type") == "turn"] == [
        "start",
        "complete",
    ]
    assert restored.to_chatml()[0]["content"] == "What is 2+2?"
    assert restored.to_chatml()[-1]["content"] == "4"


def test_chat_messages_assign_unique_stable_item_ids_without_schema_version():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    chat.add_user("same")
    chat.add_user("same")

    state = chat._to_state()
    restored = ChatMessages()
    restored._hydrate_state(state)

    item_ids = [item["item_id"] for item in state["items"]]
    assert len(set(item_ids)) == 2
    assert [item["item_id"] for item in restored] == item_ids
    assert "schema_version" not in state


def test_legacy_chat_messages_get_deterministic_item_ids_on_hydration():
    state = {
        "items": [{"type": "message", "role": "user", "content": "legacy"}],
        "thread_id": "thread_1",
        "namespace": "agent:test",
    }
    first = ChatMessages()
    second = ChatMessages()

    first._hydrate_state(state)
    second._hydrate_state(state)

    assert first[0]["item_id"] == second[0]["item_id"]


def test_loaded_tools_survive_copy_and_state_roundtrip():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    chat.load_tools("agent_tools", ["lookup", "search"])

    copied = chat.copy()
    restored = ChatMessages()
    restored._hydrate_state(chat._to_state())

    assert copied.get_loaded_tools("agent_tools") == {"lookup", "search"}
    assert restored.get_loaded_tools("agent_tools") == {"lookup", "search"}


def test_turns_and_examples_are_derived_from_the_timeline():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    chat.begin_turn(turn_id="turn_1")
    chat.add_user("Question")
    chat.add_reasoning("Reason")
    chat.add_assistant("Answer")
    chat.end_turn(event="complete")

    example = chat.to_examples()[0]

    assert example.inputs == {
        "trajectory": [{"type": "message", "role": "user", "content": "Question"}]
    }
    assert example.labels["trajectory"][0]["type"] == "reasoning"
    assert example.labels["trajectory"][0]["text"] == "Reason"
    assert example.labels["trajectory"][1] == {
        "type": "message",
        "role": "assistant",
        "content": "Answer",
    }


def test_active_turn_only_copies_the_latest_turn_and_tracks_timeline_edits():
    chat = ChatMessages()
    chat.begin_turn(turn_id="old")
    chat.end_turn()
    chat.begin_turn(turn_id="previous")
    chat.end_turn()
    copied = []

    class CopyProbe:
        def __deepcopy__(self, memo):
            copied.append(True)
            return self

    chat[0]["metadata"] = {"old": CopyProbe()}
    assert chat.begin_turn(metadata={"steps": [1]}) == "turn_3"
    active = chat.get_active_turn()
    assert active["index"] == 2
    assert active["start_item_index"] == 4
    active["events"][0]["metadata"]["steps"].append(2)
    assert chat[4]["metadata"]["steps"] == [1]
    completed = chat.end_turn()
    assert not copied
    assert completed == chat.turns[-1]
    assert chat.get_active_turn() is None
    chat[-1]["event"] = "resume"
    assert chat.get_active_turn() == chat.turns[-1]


def test_latest_turn_matches_full_history_for_legacy_and_overlapping_events():
    chat = ChatMessages()
    chat.begin_turn(turn_id="a")
    chat.end_turn(event="pause")
    chat.begin_turn(turn_id="b")
    chat.append({"type": "turn", "event": "complete", "turn_id": "a"})
    chat.append({"type": "turn", "event": "start", "turn_id": None})
    assert chat.get_active_turn() == chat.turns[-1]
    del chat[2]["index"]
    assert chat.get_active_turn() == chat.turns[-1]
    assert chat.get_active_turn()["index"] == 1
    chat.begin_turn(turn_id="b")
    assert chat.get_active_turn() == chat.turns[-1]
    assert chat.get_active_turn()["index"] == 2


def test_failed_turn_can_resume_without_parallel_turn_state():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    chat.begin_turn(turn_id="turn_1")
    chat.add_user("Question")
    chat.end_turn(event="fail", metadata={"error": "timeout"})
    chat.resume_turn("turn_1")
    chat.add_assistant("Answer")
    chat.end_turn()

    state = chat._to_state()

    assert "turns" not in state
    assert chat.turns[0]["status"] == "completed"
    assert [item["event"] for item in state["items"] if item.get("type") == "turn"] == [
        "start",
        "fail",
        "resume",
        "complete",
    ]


def test_reasoning_state_only_roundtrips_to_its_provider():
    chat = ChatMessages()
    details = [{"type": "reasoning.encrypted", "data": "opaque"}]
    chat.add_reasoning(
        "Visible summary",
        provider="openrouter",
        provider_state=details,
    )
    chat.add_assistant("Answer")

    same_provider = chat.to_chatml(
        provider="openrouter",
        reasoning_codec=OpenRouterReasoningCodec(),
    )
    other_provider = chat.to_chatml(provider="openai")

    assert same_provider == [
        {
            "role": "assistant",
            "content": "Answer",
            "reasoning_content": "Visible summary",
            "reasoning_details": details,
        }
    ]
    assert other_provider == [
        {
            "role": "assistant",
            "content": "Answer",
            "reasoning_content": "Visible summary",
        }
    ]


def test_openai_reasoning_state_converts_back_to_responses_item():
    raw_item = {
        "type": "reasoning",
        "id": "rs_1",
        "encrypted_content": "opaque",
        "summary": [],
    }
    chat = ChatMessages()
    chat.add_reasoning(provider="openai", provider_state=raw_item)

    assert chat.to_responses_input() == [raw_item]


def test_chatml_multimodal_content_survives_canonical_roundtrip():
    content = [
        {"type": "text", "text": "Describe this image"},
        {
            "type": "image_url",
            "image_url": {"url": "https://example.com/image.png", "detail": "low"},
        },
        {
            "type": "video_url",
            "video_url": {"url": "https://example.com/video.mp4"},
        },
    ]

    chat = ChatMessages.from_chatml([{"role": "user", "content": content}])

    assert chat.to_chatml() == [{"role": "user", "content": content}]


def test_consecutive_reasoning_items_are_combined_for_chatml():
    chat = ChatMessages()
    chat.add_reasoning("first ")
    chat.add_reasoning("second")
    chat.add_assistant("answer")

    assert chat.to_chatml() == [
        {
            "role": "assistant",
            "content": "answer",
            "reasoning_content": "first second",
        }
    ]


def test_function_call_provider_state_only_roundtrips_to_its_provider():
    chat = ChatMessages(
        [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": '{"sku":"1842"}',
                "provider_state": {
                    "provider": "openrouter",
                    "data": {"thought_signature": "opaque"},
                },
            }
        ]
    )

    same_provider_call = chat.to_chatml(provider="openrouter")[0]["tool_calls"][0]
    other_provider_call = chat.to_chatml(provider="openai")[0]["tool_calls"][0]

    assert same_provider_call["thought_signature"] == "opaque"
    assert "thought_signature" not in other_provider_call


def test_function_call_provider_state_does_not_cross_api_modes():
    chat = ChatMessages(
        [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": "{}",
                "provider_state": {
                    "provider": "openai",
                    "api_mode": "responses",
                    "data": {"id": "fc_1", "status": "completed"},
                },
            }
        ]
    )

    chat_call = chat.to_chatml(provider="openai")[0]["tool_calls"][0]
    responses_call = chat.to_responses_input()[0]

    assert "status" not in chat_call
    assert responses_call["status"] == "completed"


def test_openai_function_call_provider_state_converts_to_responses_item():
    chat = ChatMessages(
        [
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "lookup",
                "arguments": "{}",
                "provider_state": {
                    "provider": "openai",
                    "data": {"id": "fc_1", "status": "completed"},
                },
            }
        ]
    )

    assert chat.to_responses_input() == [
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": "{}",
            "status": "completed",
        }
    ]


def test_chat_messages_close_interrupted_tool_calls():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    chat.append(
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": "{}",
        }
    )

    closed = chat.close_interrupted_tool_calls(reason="user pressed interrupt")
    closed_again = chat.close_interrupted_tool_calls(reason="user pressed interrupt")

    items = chat.to_items()
    assert closed == 1
    assert closed_again == 0
    assert items[-1]["type"] == "function_call_output"
    assert items[-1]["call_id"] == "call_1"
    assert items[-1]["status"] == "interrupted"
    assert items[-1]["output"]["status"] == "interrupted"
    assert items[-1]["output"]["details"] == "user pressed interrupt"
    assert chat.to_responses_input()[-1]["status"] == "incomplete"


def test_chat_messages_close_interrupted_tool_calls_reopens_reused_id():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    first_call = {
        "type": "function_call",
        "call_id": "reused-id",
        "name": "lookup",
        "arguments": "{}",
    }
    first_output = {
        "type": "function_call_output",
        "call_id": "reused-id",
        "output": "first",
    }
    chat.append(first_call)
    chat.append(first_output)
    chat.append({**first_call, "arguments": '{"attempt":2}'})

    closed = chat.close_interrupted_tool_calls(reason="user pressed interrupt")
    closed_again = chat.close_interrupted_tool_calls(reason="user pressed interrupt")

    items = chat.to_items()
    assert closed == 1
    assert closed_again == 0
    assert [item["type"] for item in items] == [
        "function_call",
        "function_call_output",
        "function_call",
        "function_call_output",
    ]
    assert items[1]["output"] == "first"
    assert items[-1]["call_id"] == "reused-id"
    assert items[-1]["status"] == "interrupted"
    assert items[-1]["output"]["status"] == "interrupted"


def _completed_turn(chat: ChatMessages, user: str, assistant: str) -> str:
    chat.begin_turn()
    chat.add_user(user)
    chat.add_assistant(assistant)
    chat.end_turn()
    return chat.latest_completed_turn_boundary()["item_id"]


def test_compaction_materializes_portable_view_and_preserves_canonical_history():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    boundary = _completed_turn(chat, "old question", "old answer")
    canonical_before = chat.to_items()
    chat.begin_turn()
    chat.add_user("new question")
    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {
                "format": "messages",
                "items": [
                    {
                        "role": "system",
                        "content": "<conversation_summary>old facts</conversation_summary>",
                    }
                ],
            }
        ],
    )

    projected = chat.to_chatml(provider="anthropic", api_mode="messages")

    assert projected == [
        {
            "role": "system",
            "content": "<conversation_summary>old facts</conversation_summary>",
        },
        {"role": "user", "content": "new question"},
    ]
    assert chat.to_items()[: len(canonical_before)] == canonical_before
    assert chat.to_items()[-1]["type"] == "compaction"


def test_newest_compaction_view_wins_without_stacking_summaries():
    chat = ChatMessages()
    first_boundary = _completed_turn(chat, "first", "one")
    first_operation = chat.add_compaction(
        compacted_through_item_id=first_boundary,
        views=[{"format": "messages", "items": [{"role": "system", "content": "S1"}]}],
    )
    second_boundary = _completed_turn(chat, "second", "two")
    second_operation = chat.add_compaction(
        compacted_through_item_id=second_boundary,
        views=[{"format": "messages", "items": [{"role": "system", "content": "S2"}]}],
    )
    chat.begin_turn()
    chat.add_user("third")

    assert chat.to_chatml() == [
        {"role": "system", "content": "S2"},
        {"role": "user", "content": "third"},
    ]
    assert "parent_compaction_id" not in first_operation
    assert second_operation["parent_compaction_id"] == first_operation["item_id"]

    restored = ChatMessages()
    restored._hydrate_state(chat._to_state())
    assert (
        restored.latest_compaction()["parent_compaction_id"]
        == first_operation["item_id"]
    )


def test_compaction_prefers_exact_provider_view_and_keeps_wire_item_opaque():
    chat = ChatMessages()
    boundary = _completed_turn(chat, "question", "answer")
    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {
                "format": "messages",
                "items": [{"role": "system", "content": "portable"}],
            },
            {
                "format": "provider",
                "provider": "openai",
                "api_mode": "responses",
                "items": [{"type": "compaction", "encrypted_content": "opaque"}],
            },
        ],
    )
    chat.begin_turn()
    chat.add_user("next")

    assert chat.to_responses_input() == [
        {"type": "compaction", "encrypted_content": "opaque"},
        {"type": "message", "role": "user", "content": "next"},
    ]
    assert chat.to_chatml(provider="anthropic", api_mode="messages")[0] == {
        "role": "system",
        "content": "portable",
    }


def test_provider_only_compaction_rejects_incompatible_projection():
    chat = ChatMessages()
    boundary = _completed_turn(chat, "question", "answer")
    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {
                "format": "provider",
                "provider": "openai",
                "api_mode": "responses",
                "items": [{"type": "compaction", "encrypted_content": "opaque"}],
            }
        ],
    )

    try:
        chat.to_chatml(provider="openrouter", api_mode="chat_completions")
    except ValueError as error:
        assert "no portable view" in str(error)
    else:
        raise AssertionError("Expected an incompatible compaction error")


def test_compaction_state_roundtrip_and_examples_ignore_operation():
    chat = ChatMessages(thread_id="thread_1", namespace="agent:test")
    boundary = _completed_turn(chat, "question", "answer")
    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[{"format": "messages", "items": [{"role": "system", "content": "S"}]}],
    )
    restored = ChatMessages()
    restored._hydrate_state(chat._to_state())

    assert restored.to_chatml() == [{"role": "system", "content": "S"}]
    assert restored.to_examples()[0].labels == {
        "trajectory": [{"type": "message", "role": "assistant", "content": "answer"}]
    }


def test_resume_older_and_legacy_turns_preserves_index():
    chat = ChatMessages(thread_id="thread")
    chat.begin_turn(turn_id="older")
    chat.end_turn(event="pause")
    chat.begin_turn(turn_id="latest")
    chat.end_turn(event="fail")
    del chat[2]["index"]
    chat.resume_turn("older")
    assert chat[-1]["index"] == 0
    chat.resume_turn("latest")
    assert chat[-1]["index"] == 1
    assert chat.get_active_turn() == chat.turns[-1]


def test_publish_staged_history_copies_once_and_keeps_containers_independent():
    copied = []

    class CopyProbe:
        def __deepcopy__(self, memo):
            copied.append(True)
            return CopyProbe()

    staged = ChatMessages(thread_id="t", namespace="agent")
    staged.add_user("original")
    staged[0]["metadata"] = {"data": [1], "probe": CopyProbe()}
    staged.metadata = {"tags": ["t"]}
    original = ChatMessages()
    original._replace_from(staged)
    assert len(copied) == 1
    original[0]["metadata"]["data"].append(2)
    staged.metadata["tags"].append("other")
    assert staged[0]["metadata"]["data"] == [1]
    assert original.metadata["tags"] == ["t"]
    assert original.thread_id == "t"
    assert original[0]["item_id"] == staged[0]["item_id"]


def test_publish_custom_serialized_history_copies_borrowed_snapshot():
    staged = ChatMessages()
    staged.add_user("original")
    snapshot = staged._to_state()
    snapshot["metadata"]["tags"] = ["t"]
    staged._to_state = lambda: snapshot
    original = ChatMessages()
    original._replace_from(staged)
    original.metadata["tags"].append("other")
    original[0]["content"] = "edited"
    assert snapshot["metadata"]["tags"] == ["t"]
    assert snapshot["items"][0]["content"] == "original"


def test_plain_snapshots_copy_containers_without_deepcopy(monkeypatch):
    from msgflux._private import history_copy

    def unexpected(_value):
        raise AssertionError("Ordinary history should not need deepcopy")

    monkeypatch.setattr(history_copy, "deepcopy", unexpected)
    messages = ChatMessages()
    messages.add_user("input")
    messages[0]["content"] = [{"type": "text", "text": "text"}]
    messages[0]["metadata"] = {
        "blob": b"raw",
        "numbers": [True, None, 2**100, float("inf")],
    }
    messages.metadata = {"tags": ["a"]}
    state = messages._to_state()
    assert state["items"] == list(messages)
    assert state["metadata"] == messages.metadata
    assert state["items"][0]["metadata"]["blob"] is messages[0]["metadata"]["blob"]
    assert messages.to_chatml() == [{"role": "user", "content": "text"}]
    assert messages.to_responses_input()[0]["role"] == "user"
    restored = ChatMessages()
    restored._hydrate_state(state)
    for view in (messages.copy(), restored, messages.materialize_context()):
        view[0]["content"][0]["text"] = "changed"
        view[0]["metadata"]["numbers"].append(3)
        view.metadata["tags"].clear()
    assert state["items"][0]["content"][0]["text"] == "text"
    assert len(state["items"][0]["metadata"]["numbers"]) == 4
    assert state["metadata"]["tags"] == ["a"]
    assert state["items"] == list(messages)
    assert state["metadata"] == messages.metadata


def test_snapshot_preserves_cycles_aliases_and_custom_copy_hooks():
    copied = []

    class Payload(dict):
        def __deepcopy__(self, memo):
            copied.append(True)
            return Payload(flag=True)

    messages = ChatMessages()
    messages.add_user("a")
    messages.add_user("b")
    shared = []
    shared.append(shared)
    messages[0]["metadata"] = {"loop": shared}
    messages[1]["metadata"] = {"other": shared}
    messages.metadata = {"native": Payload(), "tuple": (1,), "keys": {1: "one"}}
    state = messages._to_state()
    clone = state["items"][0]["metadata"]["loop"]
    assert clone is not shared
    assert clone[0] is clone
    assert clone is state["items"][1]["metadata"]["other"]
    assert copied == [True]
    assert type(state["metadata"]["native"]) is Payload
    assert state["metadata"]["native"]["flag"] is True
    assert state["metadata"]["tuple"] == (1,)
    assert state["metadata"]["keys"] == {1: "one"}


def test_materialized_compaction_and_suffix_are_independent():
    messages = ChatMessages()
    boundary = _completed_turn(messages, "question", "answer")
    messages.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {
                "format": "messages",
                "items": [
                    {"role": "system", "content": [{"type": "text", "text": "summary"}]}
                ],
            }
        ],
    )
    messages.add_user("later")
    messages[-1]["metadata"] = {"tags": ["suffix"]}
    before = messages.to_items()
    view = messages.materialize_context()
    view[0]["content"][0]["text"] = "edited"
    view[-1]["metadata"]["tags"].clear()
    assert messages.to_items() == before


@pytest.mark.parametrize("method", ["to_chatml", "to_responses_input"])
def test_projection_avoids_copying_turns_and_plain_messages(monkeypatch, method):
    from msgflux.models.codecs.reasoning import OpenAIResponsesReasoningCodec

    chat = ChatMessages()
    chat.begin_turn()
    chat.add_reasoning("internal")
    chat.add_user([{"type": "text", "text": "first"}, {"type": "text", "text": "last"}])
    chat.add_assistant("answer")
    chat.end_turn()
    before = chat.to_items()
    copy = chat._safe_copy
    copied = []

    def record(value):
        if isinstance(value, dict):
            copied.append(value.get("type"))
        return copy(value)

    monkeypatch.setattr(chat, "_safe_copy", record)
    params = {"provider": "openai", "reasoning_codec": OpenAIResponsesReasoningCodec()}
    output = getattr(chat, method)(**params)
    assert "turn" not in copied
    assert "message" not in copied
    assert chat._prefix.exclusive
    assert output == getattr(chat, method)(**params)
    user = next(item for item in output if item.get("role") == "user")
    user["content"][0]["text"] = "edited externally"
    assert chat.to_items() == before


@pytest.mark.parametrize("method", ["to_chatml", "to_responses_input"])
def test_projection_matches_eager_snapshot_with_compaction_and_tools(method):
    chat = ChatMessages()
    boundary = _completed_turn(chat, "old", "obsolete")
    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {"format": "messages", "items": [{"role": "system", "content": "summary"}]}
        ],
    )
    chat.begin_turn()
    chat.add_user([{"type": "input_text", "text": "question"}])
    chat.append(
        {
            "type": "function_call",
            "call_id": "a",
            "name": "lookup",
            "arguments": {"nested": [1]},
        }
    )
    chat.add_tool("a", {"value": [1, 2]})
    chat.append(
        {
            "type": "message",
            "role": "assistant",
            "content": "answer",
            "provider_state": {
                "provider": "openai",
                "data": {"custom": {"nested": [1]}},
            },
        }
    )
    before = chat.to_items()
    project = getattr(chat, method)
    output = project(provider="openai")
    assert chat._prefix.exclusive
    assert output[0]["content"] == "summary"
    assert "obsolete" not in str(output)
    # Index access deliberately selects the eager reference implementation.
    assert chat[0]["type"] == "turn"
    assert output == project(provider="openai")
    output[-1]["custom"]["nested"].append(2)
    if method == "to_chatml":
        output[2]["tool_calls"][0]["function"]["arguments"]["nested"].clear()
    else:
        output[2]["arguments"]["nested"].clear()
    assert chat.to_items() == before


@pytest.mark.parametrize("method", ["to_chatml", "to_responses_input"])
@pytest.mark.parametrize("override", ["subclass", "instance", "class"])
def test_reasoning_callback_cannot_rewrite_current_request(
    monkeypatch, method, override
):
    from msgflux.models.codecs.reasoning import OpenAIResponsesReasoningCodec

    chat = ChatMessages()
    chat.add_reasoning("thought")
    chat.add_assistant("answer")
    chat.add_user("original")

    def edit(*args, **kwargs):
        chat[-1]["content"] = "later"
        return {}

    callback = (
        "encode_chat_message" if method == "to_chatml" else "encode_responses_item"
    )
    if override == "subclass":

        class CustomCodec(OpenAIResponsesReasoningCodec):
            pass

        monkeypatch.setattr(CustomCodec, callback, edit)
        codec = CustomCodec()
    else:
        codec = OpenAIResponsesReasoningCodec()
        monkeypatch.setattr(
            codec if override == "instance" else type(codec), callback, edit
        )
    result = getattr(chat, method)(provider="openai", reasoning_codec=codec)
    assert result[-1]["content"] == "original"
    assert chat[-1]["content"] == "later"


def test_custom_materialization_and_observer_history_keep_their_own_sources():
    class CustomHistory(ChatMessages):
        def _materialized_items(self, **kwargs):
            return [{"type": "message", "role": "assistant", "content": "custom"}]

    chat = CustomHistory([{"role": "user", "content": "source"}])
    assert chat.to_chatml()[-1]["content"] == "custom"
    assert chat.to_responses_input()[-1]["content"] == "custom"
    observer = [{"type": "message", "role": "assistant", "content": "page"}]
    assert chat.to_chatml(_observer_items=observer)[-1]["content"] == "page"


@pytest.mark.parametrize("updates", [False, True])
def test_native_responses_prefix_resumes_at_first_unhandled_item(monkeypatch, updates):
    import msgflux.chat_messages as module
    from msgflux.models.codecs.reasoning import OpenAIResponsesReasoningCodec
    from msgflux.utils.msgspec import msgspec_dumps

    native = module._project_map_prefix
    if native is None:
        pytest.skip("native map projection unavailable")
    chat = ChatMessages()
    chat.begin_turn()
    chat.add_user("question")
    chat.add_reasoning("internal")
    chat.add_assistant("checking")
    chat.append(
        {"type": "function_call", "call_id": "a", "name": "search", "arguments": "{}"}
    )
    chat.append({"type": "function_call_output", "call_id": "a", "output": ""})
    chat.add_user("next")
    chat.add_assistant("answer")
    chat.append({"type": "model_configuration", "reasoning_effort": "high"})
    chat.add_reasoning(
        provider="openai", provider_state={"type": "reasoning", "summary": []}
    )
    chat.add_assistant("done")
    consumed = []

    def track(*args):
        n, rows = native(*args)
        consumed.append(n)
        return n, rows

    kwargs = {
        "reasoning_updates": updates,
        "reasoning_codec": OpenAIResponsesReasoningCodec(),
    }
    monkeypatch.setattr(module, "_project_map_prefix", track)
    projected = chat.to_responses_input(**kwargs)
    assert consumed == [8 if updates else 9]
    monkeypatch.setattr(module, "_project_map_prefix", None)
    expected = chat.to_responses_input(**kwargs)
    assert msgspec_dumps(projected) == msgspec_dumps(expected)
    projected[0]["content"] = "changed"
    assert chat.to_responses_input(**kwargs) == expected


def test_simple_projection_validates_only_appends_across_formats(monkeypatch):
    chat = ChatMessages()
    _completed_turn(chat, "question", "answer")
    checked = []
    validate = chat._simple_occurrence

    def record(item):
        checked.append(item["item_id"])
        return validate(item)

    monkeypatch.setattr(chat, "_simple_occurrence", record)
    first = chat.to_responses_input()
    assert len(checked) == len(chat)
    first[0]["content"] = "external"
    assert chat.to_chatml()[0]["content"] == "question"
    checked.clear()
    chat.add_user("next")
    assert chat.to_responses_input()[-1]["content"] == "next"
    assert checked == [chat.to_items()[-1]["item_id"]]
    chat.to_chatml()
    assert len(checked) == 1


@pytest.mark.parametrize("method", ["to_chatml", "to_responses_input"])
def test_simple_projection_matches_eager_tools_and_turns(method):
    chat = ChatMessages()
    _completed_turn(chat, "old", "done")
    chat.add_user("next")
    for cid in ("a", "b"):
        chat.append(
            {
                "type": "function_call",
                "name": "lookup",
                "call_id": cid,
                "arguments": "{}",
                "status": "completed",
            }
        )
    chat.add_tool("a", "first")
    chat.append(
        {
            "type": "function_call_output",
            "call_id": "b",
            "output": "second",
            "status": "interrupted",
        }
    )
    chat.add_assistant("end")
    project = getattr(chat, method)
    output = project()
    assert chat._prefix.simple_through == len(chat)
    before = deepcopy(output)
    if method == "to_chatml":
        output[3]["tool_calls"][0]["function"]["name"] = "changed"
        with_ids = project(include_message_ids=True)
    else:
        output[3]["name"] = "changed"
    assert project() == before
    assert chat[0]["type"] == "turn"
    assert project() == before
    if method == "to_chatml":
        assert project(include_message_ids=True) == with_ids


@pytest.mark.parametrize("method", ["to_chatml", "to_responses_input"])
def test_simple_projection_rechecks_compaction_and_steering(method):
    chat = ChatMessages()
    boundary = _completed_turn(chat, "old", "done")
    project = getattr(chat, method)
    assert project()[0]["content"] == "old"
    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {"format": "messages", "items": [{"role": "system", "content": "summary"}]}
        ],
    )
    chat.add_user("next")
    assert [x["content"] for x in project()] == ["summary", "next"]
    assert chat._prefix.simple_through is None
    chat = ChatMessages([{"role": "user", "content": "first"}])
    project = getattr(chat, method)
    project()
    chat.insert(0, {"role": "system", "content": "steer"})
    assert [x["content"] for x in project()] == ["steer", "first"]
    chat[1]["content"] = "edited"
    assert project()[1]["content"] == "edited"


@pytest.mark.parametrize("method", ["to_chatml", "to_responses_input"])
@pytest.mark.parametrize(
    "extra",
    [
        {
            "type": "message",
            "role": "assistant",
            "content": "answer",
            "provider_state": {
                "provider": "openai",
                "data": {"custom": {"nested": [1]}},
            },
        },
        {
            "type": "message",
            "role": "assistant",
            "content": "answer",
            "phase": "commentary",
            "visibility": "commentary",
        },
        {
            "type": "function_call",
            "call_id": "a",
            "name": "lookup",
            "arguments": {"nested": [1]},
        },
        {"type": "function_call_output", "call_id": "a", "output": {"nested": [1]}},
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "text", "text": "next"}],
        },
    ],
)
def test_simple_projection_falls_back_after_complex_append(method, extra):
    chat = ChatMessages([{"role": "user", "content": "first"}])
    project = getattr(chat, method)
    project()
    chat.append(extra)
    kwargs = {"provider": "openai"}
    if method == "to_chatml":
        kwargs["include_commentary"] = True
    output = project(**kwargs)
    assert chat._prefix.simple_through is None
    assert chat[0]["content"] == "first"
    assert project(**kwargs) == output


def test_simple_projection_resets_after_owned_replacement():
    chat = ChatMessages([{"role": "user", "content": "first"}])
    chat.to_chatml()
    replacement = ChatMessages()
    replacement.add_user([{"type": "text", "text": "replacement"}])
    chat._replace_from(replacement)
    assert chat.to_chatml() == [{"role": "user", "content": "replacement"}]
    assert chat._prefix.simple_through is None


def test_native_turns_detach_events_without_copying_the_result(monkeypatch):
    import msgflux.chat_messages as history

    chat = ChatMessages()
    chat.begin_turn(metadata={"steps": [1]})
    chat.end_turn(metadata={"steps": [2]})

    def unexpected(value, **kwargs):
        pytest.fail("A verified turn should not require a second copy")

    monkeypatch.setattr(history, "copy_history", unexpected)
    turn = chat.turns[0]
    turn["events"][0]["metadata"]["steps"].clear()
    turn["events"].pop()
    assert [event["metadata"]["steps"] for event in chat.turns[0]["events"]] == [
        [1],
        [2],
    ]


def test_turns_detach_mutable_legacy_fields_and_preserve_aliases():
    chat = ChatMessages()
    chat.begin_turn()
    shared = ["stamp"]
    chat[0].update(timestamp=shared, index=shared)
    turn = chat.get_active_turn()
    assert turn["started_at"] is turn["index"]
    assert turn["started_at"] is not turn["events"][0]["timestamp"]
    turn["started_at"].clear()
    turn["events"][0]["timestamp"].clear()
    assert shared == ["stamp"]


def test_turns_detach_custom_copy_result_and_ignore_orphan_events():
    chat = ChatMessages()
    chat.append({"type": "turn", "event": "complete", "turn_id": "unknown"})
    chat.begin_turn(metadata={"steps": [1]})
    calls = []

    def borrowed(value):
        calls.append(value)
        return value

    chat._safe_copy = borrowed
    turn = chat.turns[0]
    assert calls == [chat[1]]
    turn["events"][0]["metadata"]["steps"].clear()
    assert chat[1]["metadata"]["steps"] == [1]


def test_flat_history_copy_preserves_identity_aliases_and_timeline_proofs(monkeypatch):
    from msgflux._private import history_copy as hc

    values = {"text": "ação", "count": 2**100, "data": b"data", "score": -0.0}
    original = hc._copy_flat
    for helper in (original, None):
        monkeypatch.setattr(hc, "_copy_flat", helper)
        copied = hc.copy_history(values)
        assert copied is not values
        assert all(copied[key] is value for key, value in values.items())
        copied.clear()
        assert len(values) == 4

        shared = [values]
        nested = hc.copy_history({"a": shared, "b": shared})
        assert nested["a"] is nested["b"] and nested["a"] is not shared
        assert nested["a"][0] is not values

        prefix = hc.HistoryPrefix()
        assert hc.copy_history([], timeline=prefix) == []
        assert prefix.tree_size == 0


@pytest.mark.parametrize("complex_history", [False, True])
def test_extract_only_chatml_keeps_reasoning_for_other_codecs(
    monkeypatch, complex_history
):
    from msgflux.models.codecs.reasoning import (
        OllamaReasoningCodec,
        OpenAICompatibleReasoningCodec,
    )

    chat = ChatMessages()
    if complex_history:
        chat.add_user([{"type": "text", "text": "question"}])
    else:
        chat.add_user("question")
    chat.add_reasoning(
        "private", provider="openrouter", provider_state=[{"nested": [1]}]
    )
    chat.add_assistant("answer")
    before = chat.to_items()
    copied = []
    copy = chat._safe_copy

    def record(item):
        if isinstance(item, dict):
            copied.append(item.get("type"))
        return copy(item)

    monkeypatch.setattr(chat, "_safe_copy", record)
    codec = OpenAICompatibleReasoningCodec()
    options = {"provider": "opencode-go", "reasoning_codec": codec}
    output = chat.to_chatml(**options)
    assert output[-1] == {"role": "assistant", "content": "answer"}
    assert "reasoning" not in copied
    assert chat.to_chatml(reasoning_codec=codec)[-1]["reasoning_content"] == "private"
    assert (
        chat.to_chatml(provider="ollama", reasoning_codec=OllamaReasoningCodec())[-1][
            "thinking"
        ]
        == "private"
    )
    replay = chat.to_chatml(
        provider="openrouter", reasoning_codec=OpenRouterReasoningCodec()
    )
    replay[-1]["reasoning_details"][0]["nested"].clear()
    assert chat.to_items() == before
    assert chat.to_chatml(**options) == output
    assert chat[0]["role"] == "user"
    assert chat.to_chatml(**options) == output


def test_extract_only_chatml_preserves_cache_key_across_compaction_and_append():
    from msgflux.models.cache import ResponseCache, generate_cache_key
    from msgflux.models.codecs.reasoning import OpenAICompatibleReasoningCodec

    chat = ChatMessages()
    boundary = _completed_turn(chat, "old", "obsolete")
    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {"format": "messages", "items": [{"role": "system", "content": "summary"}]}
        ],
    )
    chat.add_user("question")
    chat.add_reasoning("private")
    chat.add_assistant("answer")
    options = {
        "provider": "opencode-go",
        "reasoning_codec": OpenAICompatibleReasoningCodec(),
    }
    expected = [
        {"role": "system", "content": "summary"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]
    cache = ResponseCache()
    cache.set(generate_cache_key(messages=expected), "cached")

    def lookup():
        return cache.get(generate_cache_key(messages=chat.to_chatml(**options)))

    assert lookup() == (True, "cached")
    chat.add_reasoning("not replayed")
    assert lookup() == (True, "cached")
    chat.add_user("follow-up")
    assert lookup() == (False, None)


def test_compaction_position_tracks_appends_edits_and_exposure():
    chat = ChatMessages()
    boundary = _completed_turn(chat, "question", "answer")
    assert chat.latest_compaction() is None
    assert chat._prefix.compaction == (len(chat), None)

    chat.add_compaction(
        compacted_through_item_id=boundary,
        views=[
            {"format": "messages", "items": [{"role": "system", "content": "summary"}]}
        ],
    )
    index = len(chat) - 1
    chat.add_user("next")
    assert chat.to_chatml()[0]["content"] == "summary"
    assert chat._prefix.compaction == (len(chat), index)
    chat.latest_compaction()["views"].clear()
    assert chat.to_chatml()[0]["content"] == "summary"

    chat._prefix.invalidate_item(index)
    assert chat._prefix.compaction == (0, None)
    assert chat.latest_compaction()["type"] == "compaction"
    operation = chat[index]
    assert chat._prefix.compaction == (0, None)
    operation["type"] = "turn"
    assert chat.latest_compaction() is None
    operation["type"] = "compaction"
    assert chat.to_chatml()[0]["content"] == "summary"


def test_compaction_lookup_preserves_custom_predicate(monkeypatch):
    chat = ChatMessages()
    chat.add_user("first")
    assert chat.latest_compaction() is None
    monkeypatch.setattr(chat, "_is_compaction_operation", lambda item: True)
    assert chat.latest_compaction()["content"] == "first"


def test_compaction_boundary_lookup_rechecks_ids_and_drops_exposed_positions():
    chat = ChatMessages()
    first = _completed_turn(chat, "one", "first")
    index = len(chat) - 1
    chat.add_compaction(
        compacted_through_item_id=first,
        views=[
            {"format": "messages", "items": [{"role": "system", "content": "summary"}]}
        ],
    )
    second = _completed_turn(chat, "two", "second")
    assert chat.to_chatml()[0]["content"] == "summary"
    assert chat._prefix.last_item_index == index
    assert len(chat.through_item(second)) == len(chat)
    assert chat._prefix.last_item_index == len(chat) - 1
    assert len(chat.through_item(first)) == index + 1
    chat._prefix.invalidate_item(index + 1)
    assert chat._prefix.last_item_index == index
    chat._prefix.invalidate_item(index)
    assert chat._prefix.last_item_index is None
    assert chat.to_chatml()[0]["content"] == "summary"
    boundary = chat[index]
    assert chat._prefix.last_item_index is None
    boundary["item_id"] = "replaced"
    with pytest.raises(ValueError, match="Unknown ChatMessages item_id"):
        chat.to_chatml()
    boundary["item_id"] = first
    assert chat.to_chatml()[0]["content"] == "summary"
    assert chat._prefix.last_item_index is None


def test_restored_boundary_search_limits_reverse_lookup_to_validated_prefix():
    chat = ChatMessages()
    first = _completed_turn(chat, "old", "first")
    second = _completed_turn(chat, "recent", "second")
    chat.add_compaction(
        compacted_through_item_id=second,
        views=[
            {"format": "messages", "items": [{"role": "system", "content": "summary"}]}
        ],
    )
    restored = ChatMessages()
    restored._hydrate_state(chat._to_state(), take_ownership=True)
    size = len(restored)
    assert restored._prefix.unique_ids_through == size
    assert restored.to_chatml() == [{"role": "system", "content": "summary"}]
    assert len(restored.through_item(first)) < size
    third = _completed_turn(restored, "new", "third")
    assert restored._prefix.unique_ids_through == size
    assert len(restored.through_item(third)) == len(restored)
    restored._prefix.invalidate_item(size)
    assert restored._prefix.unique_ids_through == size
    restored._prefix.invalidate_item(0)
    assert restored._prefix.unique_ids_through == 0
    assert restored._item_index(second) == size - 2


def test_restored_boundary_search_preserves_first_match_after_exposure():
    source = ChatMessages()
    boundary = _completed_turn(source, "old", "first")
    chat = ChatMessages()
    chat._hydrate_state(source._to_state(), take_ownership=True)
    assert chat._item_index(boundary) == len(chat) - 1
    chat[0]["item_id"] = boundary
    assert chat._prefix.unique_ids_through == 0
    assert chat._item_index(boundary) == 0


def test_custom_restore_cannot_authorize_reverse_lookup(monkeypatch):
    chat = ChatMessages()
    monkeypatch.setattr(chat, "_restore_item_ids", lambda items: True)
    chat._hydrate_state(
        {"items": [{"item_id": "dup"}, {"item_id": "dup"}]}, take_ownership=True
    )
    assert chat._item_index("dup") == 0


@pytest.mark.parametrize("provider", [None, "openai", "other"])
def test_chatml_message_projection_keeps_matching_provider_fields(provider):
    chat = ChatMessages()
    chat.add_user("question")
    chat.append(
        {
            "type": "message",
            "role": "assistant",
            "content": "answer",
            "provider_state": {
                "provider": "openai",
                "data": {"content": "stale", "extra": {"values": [1]}},
            },
        }
    )
    answer = {"role": "assistant", "content": "answer"}
    if provider == "openai":
        answer["extra"] = {"values": [1]}
    assert chat.to_chatml(provider=provider) == [
        {"role": "user", "content": "question"},
        answer,
    ]


@pytest.mark.parametrize("intervening", [False, True])
@pytest.mark.parametrize("with_ids", [False, True])
@pytest.mark.parametrize("with_phase", [False, True])
def test_extract_only_chatml_keeps_tool_commentary_local_to_its_call(
    intervening, with_ids, with_phase
):
    from msgflux.models.cache import generate_cache_key
    from msgflux.models.codecs.reasoning import OpenAICompatibleReasoningCodec

    chat = ChatMessages()
    chat.add_user("question")
    chat.add_reasoning("private")
    chat.append(
        {
            "type": "message",
            "role": "assistant",
            "content": "checking",
            "visibility": "commentary",
        }
    )
    options = {
        "provider": "opencode-go",
        "reasoning_codec": OpenAICompatibleReasoningCodec(),
        "include_commentary": with_phase,
        "include_message_ids": with_ids,
    }
    assert ("phase" in chat.to_chatml(**options)[-1]) == with_phase
    if intervening:
        chat.add_assistant("later")
    chat.append(
        {"type": "function_call", "name": "lookup", "call_id": "a", "arguments": "{}"}
    )
    result = chat.to_chatml(**options)
    assert chat._prefix.reasoning_chatml_through == len(chat)
    assert result[-1]["tool_calls"][0]["id"] == "a"
    if intervening:
        assert "content" not in result[-1]
        assert result[-2]["content"] == "later"
    else:
        assert result[-1]["content"] == "checking"
        assert result[-1].get("phase") == ("commentary" if with_phase else None)
        assert ("message_id" in result[-1]) == with_ids

    # Native thinking replay must validate independently of extract-only ChatML.
    assert chat._simple_projection(allow_reasoning=True) is None
    assert chat.to_chatml(**options) == result
    assert chat[0]["role"] == "user"
    eager = chat.to_chatml(**options)
    assert eager == result
    assert generate_cache_key(messages=result) == generate_cache_key(messages=eager)


def test_configuration_keeps_private_projection_and_detaches_updates():
    chat = ChatMessages(
        [
            {"role": "assistant", "content": "answer"},
            {"type": "model_configuration", "reasoning_effort": "low"},
            {"type": "model_configuration", "reasoning_effort": "high"},
            {"role": "user", "content": "next"},
        ]
    )
    expected = chat.to_chatml(_observer_items=chat.to_items())
    assert chat.to_chatml() == expected
    assert chat._prefix.simple_through == len(chat)
    assert len(chat.to_responses_input()) == 2
    result = chat.to_responses_input(reasoning_updates=True)
    assert result[1] == {
        "type": "configuration_update",
        "reasoning": {"effort": "high"},
    }
    result[1]["reasoning"]["effort"] = "low"
    assert (
        chat.to_responses_input(reasoning_updates=True)[1]["reasoning"]["effort"]
        == "high"
    )


def test_plain_chatml_prefix_stops_before_first_tool_and_keeps_outputs_detached():
    chat = ChatMessages()
    _completed_turn(chat, "question", "answer")
    first = chat.to_chatml()
    first[0]["content"] = "external"
    assert chat.to_chatml()[0]["content"] == "question"
    boundary = len(chat)
    for name in ("a", "b"):
        chat.append(
            {"type": "function_call", "call_id": name, "name": name, "arguments": "{}"}
        )
    chat.add_tool("a", "one")
    chat.add_tool("b", "two")
    chat.add_user("follow-up")
    expected = chat.to_chatml(_observer_items=chat.to_items())
    assert chat.to_chatml() == expected
    assert chat._prefix.plain_end == boundary
    assert chat.to_chatml(include_message_ids=True) == chat.to_chatml(
        _observer_items=chat.to_items(), include_message_ids=True
    )
    chat[0]["metadata"] = {}
    assert chat.to_chatml() == expected


def test_grouped_calls_preserve_provider_state_and_reasoning_boundaries():
    chat = ChatMessages()
    for call_id in ("a", "b", "c"):
        if call_id == "c":
            chat.add_reasoning("next step")
        chat.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": "lookup",
                "arguments": "",
                "provider_state": {
                    "provider": "openrouter",
                    "data": {"extra": {"signature": call_id}, "id": "old"},
                },
            }
        )
    messages = chat.to_chatml(provider="openrouter")
    first, second = messages
    assert [call["id"] for call in first["tool_calls"]] == ["a", "b"]
    assert first["tool_calls"][1]["function"]["arguments"] == "{}"
    assert second["reasoning_content"] == "next step"
    assert second["tool_calls"][0]["id"] == "c"
    first["tool_calls"][1]["extra"]["signature"] = "changed"
    again = chat.to_chatml(provider="openrouter")
    assert again[0]["tool_calls"][1]["extra"]["signature"] == "b"
    assert "extra" not in chat.to_chatml(provider="openai")[0]["tool_calls"][1]


def test_responses_empty_provider_data_preserves_native_content():
    part = {"type": "text", "text": "answer"}
    chat = ChatMessages(
        [
            {
                "type": "message",
                "role": "assistant",
                "content": [part],
                "provider_state": {
                    "provider": "openai",
                    "api_mode": "responses",
                    "data": {},
                },
            }
        ]
    )
    native = chat.to_responses_input()[0]["content"]
    assert native == [part]
    native[0]["text"] = "edited"
    assert chat.to_responses_input()[0]["content"][0]["text"] == "answer"
    assert chat.to_responses_input(provider="other")[0]["content"] == [
        {"type": "input_text", "text": "answer"}
    ]


def test_responses_borrows_tools_but_detaches_reasoning_with_commentary():
    from msgflux.models.codecs.reasoning import OpenAIResponsesReasoningCodec

    chat = ChatMessages()
    chat.add_user("question")
    chat.add_reasoning(
        provider="openai",
        provider_state={
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": "thought"}],
        },
    )
    chat.append(
        {
            "type": "message",
            "role": "assistant",
            "content": "checking",
            "visibility": "commentary",
        }
    )
    chat.append(
        {"type": "function_call", "call_id": "a", "name": "lookup", "arguments": "{}"}
    )
    codec = OpenAIResponsesReasoningCodec()
    result = chat.to_responses_input(reasoning_codec=codec)
    assert chat._prefix.reasoning_chatml_through == len(chat)
    assert result[2] == {"type": "message", "role": "assistant", "content": "checking"}
    result[1]["summary"][0]["text"] = "edited"
    assert (
        chat.to_responses_input(reasoning_codec=codec)[1]["summary"][0]["text"]
        == "thought"
    )
    chat.append(
        {"type": "function_call_output", "call_id": "a", "output": {"nested": [1]}}
    )
    projected = chat.to_responses_input(reasoning_codec=codec)
    assert chat._prefix.reasoning_chatml_through is None
    assert chat[0]["role"] == "user"
    assert chat.to_responses_input(reasoning_codec=codec) == projected


def test_responses_skips_only_stateless_reasoning_for_builtin_codec(monkeypatch):
    from msgflux.models.cache import ResponseCache, generate_cache_key
    from msgflux.models.codecs.reasoning import OpenAIResponsesReasoningCodec

    chat = ChatMessages()
    chat.add_reasoning("local")
    native = {"type": "reasoning", "id": "rs_1", "summary": []}
    chat.add_reasoning(provider="openai", provider_state=native)
    codec = OpenAIResponsesReasoningCodec()
    copied = []
    copy = chat._safe_copy

    def record(item):
        copied.append(item)
        return copy(item)

    monkeypatch.setattr(chat, "_safe_copy", record)
    result = chat.to_responses_input(reasoning_codec=codec)
    assert len(copied) == 1
    assert result == [native]
    cache = ResponseCache()
    cache.set(generate_cache_key(messages=[native]), "hit")
    assert cache.get(generate_cache_key(messages=result)) == (True, "hit")
    assert chat.to_responses_input()[0]["content"] == "local"

    seen = []
    original = OpenAIResponsesReasoningCodec.matches_state

    def match(self, state, **kwargs):
        seen.append(state)
        return original(self, state, **kwargs)

    monkeypatch.setattr(OpenAIResponsesReasoningCodec, "matches_state", match)
    assert chat.to_responses_input(reasoning_codec=codec) == result
    assert len(seen) == 2 and seen[0] is None


def test_native_chatml_tool_groups_match_python_and_detach(monkeypatch):
    import msgflux.chat_messages as chat_module
    from msgflux.models.cache import generate_cache_key
    from msgflux.models.codecs.reasoning import OpenAICompatibleReasoningCodec

    if chat_module._project_chatml is None:
        pytest.skip("Native ChatML projection unavailable")
    chat = ChatMessages()
    for _ in range(chat_module._MIN_NATIVE_CHATML_ITEMS):
        chat.add_user("question")
    chat.add_reasoning("private")
    chat.append(
        {
            "type": "message",
            "role": "assistant",
            "content": "checking",
            "visibility": "commentary",
        }
    )
    for key in ("a", "b"):
        chat.append(
            {
                "type": "function_call",
                "name": "lookup",
                "call_id": key,
                "arguments": "{}",
            }
        )
    chat.add_tool("a", "first")
    chat.add_tool("b", "second")
    options = {
        "provider": "opencode-go",
        "reasoning_codec": OpenAICompatibleReasoningCodec(),
    }
    native = chat_module._project_chatml
    seen = []

    def project(items):
        result = native(items)
        seen.append(result is not None)
        return result

    monkeypatch.setattr(chat_module, "_project_chatml", project)
    result = chat.to_chatml(**options)
    assert seen == [True]
    assert result[-3]["content"] == "checking"
    assert len(result[-3]["tool_calls"]) == 2
    with monkeypatch.context() as fallback:
        fallback.setattr(chat_module, "_project_chatml", None)
        expected = chat.to_chatml(**options)
    assert result == expected
    assert generate_cache_key(messages=result) == generate_cache_key(messages=expected)
    result[-3]["tool_calls"][0]["function"]["name"] = "changed"
    assert chat.to_chatml(**options) == expected
    chat.append({"type": "function_call", "name": "lookup", "call_id": "c"})
    assert (
        chat.to_chatml(**options)[-1]["tool_calls"][0]["function"]["arguments"] == "{}"
    )
    assert seen[-1] is False


def test_chatml_native_guard_keeps_reasoning_replay_and_display_options(monkeypatch):
    import msgflux.chat_messages as chat_module
    from msgflux.models.codecs.reasoning import (
        OpenAICompatibleReasoningCodec,
        OpenRouterReasoningCodec,
    )

    monkeypatch.setattr(chat_module, "_MIN_NATIVE_CHATML_ITEMS", 1)
    chat = ChatMessages()
    chat.add_reasoning("private")
    chat.append(
        {"type": "function_call", "name": "lookup", "call_id": "a", "arguments": "{}"}
    )
    options = {
        "provider": "opencode-go",
        "reasoning_codec": OpenAICompatibleReasoningCodec(),
    }
    openrouter = {
        "provider": "openrouter",
        "reasoning_codec": OpenRouterReasoningCodec(),
    }
    calls = (
        {"include_commentary": True, **options},
        {"include_message_ids": True, **options},
        openrouter,
    )
    for kwargs in calls:
        native = chat.to_chatml(**kwargs)
        with monkeypatch.context() as fallback:
            fallback.setattr(chat_module, "_project_chatml", None)
            expected = chat.to_chatml(**kwargs)
        assert native == expected


def test_nested_history_guard_preserves_aliases_and_cycles(monkeypatch):
    from msgflux._private import history_copy as hc

    for guard in (hc._plain_tree, None, lambda _: None):
        monkeypatch.setattr(hc, "_plain_tree", guard)
        leaf = [b"bytes", 2**100, float("inf")]
        tree = [{"a": leaf}]
        detached = hc.copy_history_tree(tree)
        assert detached == tree and detached[0]["a"] is not leaf
        tree.append({"b": leaf})
        assert hc.copy_history_tree(tree) is None
        leaf.append(tree)
        copied = hc.copy_history(tree)
        assert copied[0]["a"] is copied[1]["b"]
        assert copied[0]["a"][-1] is copied and copied is not tree
