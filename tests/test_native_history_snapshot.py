"""Differential tests for optional native history and snapshot acceleration."""

import json

import msgspec
import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.models.transport.http_json import prepare_chatml_upload
from msgflux.models.types import ChatCompletionModel
from msgflux.runtime.event_hub import ThreadSnapshot
from msgflux.runtime.service import serialization
from msgflux._private import history_copy


def _observer_parts_supported():
    from msgflux.chat_messages import _native_chatml_json_parts

    return _native_chatml_json_parts([], 512, None, True, True) is not None


def _history(count=80):
    messages = ChatMessages(thread_id="thread", namespace="agent")
    for index in range(count):
        if index % 9 == 4:
            messages.append(
                {
                    "type": "message",
                    "role": "assistant",
                    "content": f"Checking {index}.",
                    "visibility": "commentary",
                }
            )
            messages.append(
                {
                    "type": "function_call",
                    "call_id": f"call-{index}",
                    "name": "lookup",
                    "arguments": '{"value":1}',
                }
            )
            messages.append(
                {
                    "type": "function_call_output",
                    "call_id": f"call-{index}",
                    "output": "é" * 700 if index % 2 else "ok",
                }
            )
        else:
            messages.append(
                {
                    "type": "message",
                    "role": "user" if index % 2 == 0 else "assistant",
                    "content": ("世界" if index % 3 == 0 else "x")
                    * (700 if index % 5 == 0 else 20),
                }
            )
    return messages


def test_snapshot_fast_path_matches_portable_fallback(monkeypatch):
    messages = _history()
    snapshot = ThreadSnapshot("thread", namespace="agent", messages=messages)
    encoded = serialization.encode_snapshot(snapshot)
    blocked = serialization.snapshot_block_iter(snapshot)
    if _observer_parts_supported():
        assert blocked is not None
        assert b"".join(blocked) == encoded
    else:
        assert blocked is None

    monkeypatch.setattr(serialization, "_snapshot_parts", lambda _snapshot: None)
    assert serialization.snapshot_block_iter(snapshot) is None
    fallback = serialization.encode_snapshot(snapshot)
    assert fallback == encoded


def test_responses_projection_preserves_reasoning_in_observer_snapshot():
    messages = ChatMessages(thread_id="thread", namespace="agent")
    messages.add_user("question")
    messages.add_reasoning("private")
    messages.add_assistant("answer")
    assert messages.to_responses_input()[0] == {
        "type": "message",
        "role": "user",
        "content": "question",
    }
    assert messages._prefix.reasoning_chatml_through == len(messages)
    snapshot = ThreadSnapshot("thread", namespace="agent", messages=messages)
    encoded = json.loads(serialization.encode_snapshot(snapshot))
    assert encoded["messages"] == messages.to_chatml(
        include_commentary=True, include_message_ids=True
    )
    assert encoded["messages"][-1]["content"] == "answer"
    assert encoded["messages"][-1]["reasoning_content"] == "private"


def test_snapshot_fast_path_falls_back_for_phase_commentary(monkeypatch):
    messages = _history(12)
    messages.append(
        {
            "type": "message",
            "role": "assistant",
            "content": "Phase-only commentary.",
            "phase": "commentary",
        }
    )
    for index in range(80):
        messages.append({"type": "message", "role": "user", "content": f"next {index}"})
    snapshot = ThreadSnapshot("thread", messages=messages)
    encoded = serialization.encode_snapshot(snapshot)
    monkeypatch.setattr(serialization, "_snapshot_parts", lambda _snapshot: None)
    assert serialization.encode_snapshot(snapshot) == encoded
    assert serialization.snapshot_block_iter(snapshot) is None


def test_pure_message_projection_uses_native_record_and_parts(monkeypatch):
    messages = ChatMessages(thread_id="thread", namespace="agent")
    for index in range(80):
        messages.append(
            {
                "type": "message",
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"message {index} " + ("é" * (600 if index % 5 == 0 else 5)),
            }
        )
    native = messages.to_chatml()
    from msgflux import chat_messages as chat_module
    from msgflux.models.transport import http_json

    monkeypatch.setattr(chat_module, "_project_chatml", None)
    fallback = messages.to_chatml()
    assert fallback == native
    monkeypatch.undo()

    # Pure-message histories previously skipped chatml_json_parts because
    # plain_end was None; sized uploads may now use the native parts path.
    from msgflux.models.codecs.reasoning import ReasoningCodec

    codec = ReasoningCodec()
    messages._prefix.sized_upload = True
    upload = prepare_chatml_upload(messages, codec, None)
    if chat_module._chatml_json_parts is None:
        assert upload is None
    else:
        assert upload is not None
        assert upload.materialize() == messages.to_chatml()

    monkeypatch.setattr(http_json, "_chatml_json_parts", None)
    messages._prefix.sized_upload = True
    assert prepare_chatml_upload(messages, codec, None) is None


def test_observer_flags_match_python_to_chatml(monkeypatch):
    messages = _history(80)
    for include_commentary, include_message_ids in (
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ):
        native = messages.to_chatml(
            include_commentary=include_commentary,
            include_message_ids=include_message_ids,
        )
        from msgflux import chat_messages as chat_module

        monkeypatch.setattr(chat_module, "_project_chatml", None)
        fallback = messages.to_chatml(
            include_commentary=include_commentary,
            include_message_ids=include_message_ids,
        )
        monkeypatch.undo()
        assert native == fallback


def test_history_copy_native_matches_fallback_and_aliases(monkeypatch):
    leaf_bytes = b"shared"
    big_int = 1 << 200
    source = [
        {
            "nested": [leaf_bytes, None, True, big_int, -0.0, float("nan")],
            "map": {"text": "é" * 40, "values": [1, {"a": "b"}]},
        }
        for _ in range(40)
    ]

    native = history_copy.copy_history_tree(source)
    assert native is not None
    assert native[0]["nested"][0] is leaf_bytes
    assert native[0]["nested"][3] is big_int
    assert native[0]["nested"][5] != native[0]["nested"][5]  # NaN
    assert history_copy.same_history_copy(source, native) is True
    aliased_source = [{"first": {"x": 1}}, {}]
    aliased_source[1]["again"] = aliased_source[0]
    assert history_copy.copy_history_tree(aliased_source) is None

    plain = [{"nested": [leaf_bytes, {"a": [1, 2]}]}]
    copied = history_copy.copy_history_tree(plain)
    assert copied == plain and copied is not plain
    assert history_copy.same_history_copy(plain, copied)
    assert not history_copy.same_history_copy({"a": 1, "b": 2}, {"b": 2, "a": 1})

    monkeypatch.setattr(history_copy, "_copy_tree", None)
    monkeypatch.setattr(history_copy, "_same_tree", None)
    monkeypatch.setattr(history_copy, "_plain_tree", None)
    fallback = history_copy.copy_history_tree(plain)
    assert fallback == copied
    assert history_copy.same_history_copy(plain, fallback)


def test_token_estimate_uses_native_size_with_same_result(monkeypatch):
    messages = _history(80)
    model = ChatCompletionModel()
    native = model.count_context_tokens(messages, system_prompt="system")
    from msgflux import models as models_pkg

    import msgflux.models.types as model_types

    monkeypatch.setattr(model_types, "_json_tree_size", None)
    fallback = model.count_context_tokens(messages, system_prompt="system")
    assert native == fallback
    assert native.source == "heuristic" and native.input_tokens > 0


def test_snapshot_fast_path_matches_portable_live_values(monkeypatch):
    from datetime import datetime, timezone
    from decimal import Decimal
    from enum import Enum
    from uuid import UUID

    from msgflux.runtime.event_hub import (
        BackgroundTaskSnapshot,
        LiveRunSnapshot,
        RunningToolSnapshot,
    )

    class Mode(Enum):
        ACTIVE = "active"

    messages = _history(70)
    value = {
        "tuple": (1, [2, None]),
        "bytes": b"\x00\xff",
        "datetime": datetime(2026, 11, 1, tzinfo=timezone.utc),
        "decimal": Decimal("1.25"),
        "uuid": UUID(int=42),
        "enum": Mode.ACTIVE,
        "nan": float("nan"),
    }
    snapshot = ThreadSnapshot(
        "thread",
        namespace="agent",
        messages=messages,
        active_runs=(LiveRunSnapshot("run", ("child",), streaming_message=value),),
        running_tools=(
            RunningToolSnapshot("run", (), "call", "tool", {"value": value}),
        ),
        background_tasks=(
            BackgroundTaskSnapshot("task", "tool", "running", {"value": value}),
        ),
    )
    encoded = serialization.encode_snapshot(snapshot)
    monkeypatch.setattr(serialization, "_snapshot_parts", lambda _snapshot: None)
    assert serialization.encode_snapshot(snapshot) == encoded


@pytest.mark.asyncio
async def test_watch_streams_large_snapshot_in_bounded_chunks(tmp_path):
    from unittest.mock import Mock

    from tests.service_asgi import watch_chunks
    from msgflux.data.stores import SQLiteCheckpointStore
    from msgflux.nn import Agent
    from msgflux.runtime.service import (
        AgentService,
        AgentSession,
        SQLiteServiceStore,
    )
    from msgflux.runtime.service.http import create_service_app

    store = SQLiteCheckpointStore(str(tmp_path / "checkpoints.sqlite3"))
    service = AgentService(store=SQLiteServiceStore())
    agent = Agent(
        name="main",
        model=Mock(model_type="chat_completion"),
        checkpoint_store=store,
    )
    service.register("main", lambda _thread: AgentSession(agent))
    try:
        thread = await service.open_thread("main", thread_id="large-snapshot")
        messages = ChatMessages(thread_id=thread.thread_id, namespace="main")
        for index in range(80):
            messages.add_user(f"history {index} " + "x" * 2000)
            messages.add_assistant(f"answer {index}")
        store.save_state(
            "main",
            thread.thread_id,
            "seed",
            {"status": "completed", "messages": messages._to_state()},
        )
        snapshot = await service.snapshot(thread.thread_id)
        expected = serialization.encode_snapshot(snapshot)
        assert len(expected) > 128 * 1024
        app = create_service_app(service, token="secret")
        chunks = []
        async with watch_chunks(app, thread.thread_id) as read:
            while True:
                chunk = await read()
                chunks.append(chunk)
                joined = b"".join(chunks)
                if joined.endswith(b"\r\n\r\n"):
                    break
        if _observer_parts_supported():
            assert len(chunks) > 1
        assert joined == b"event: snapshot\r\ndata: " + expected + b"\r\n\r\n"
    finally:
        await service.aclose()
        service.store.close()
        store.close()
