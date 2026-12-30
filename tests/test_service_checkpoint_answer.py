"""Final-answer extraction preserves the projected ChatML contract."""

import threading
from unittest.mock import Mock

import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.records import ServiceThread
from msgflux.runtime.service.serialization import checkpoint_answer


def _reference_answer(checkpoint):
    """Keep the historical projector as the semantic oracle for this test."""
    response_text = checkpoint.get("response_text")
    if isinstance(response_text, str):
        return response_text
    messages = ChatMessages()
    messages._hydrate_state(checkpoint["messages"])
    for message in reversed(messages.to_chatml()):
        if message.get("role") == "user":
            break
        if (
            message.get("role") != "assistant"
            or message.get("tool_calls")
            or message.get("phase") == "commentary"
        ):
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            text = "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
                and part.get("type") in {"text", "output_text"}
            )
            if text:
                return text
    return None


def _checkpoint(items, **extra):
    return {
        "status": "completed",
        "messages": {"items": items, "metadata": {}},
        **extra,
    }


@pytest.mark.parametrize(
    "items,expected",
    [
        (
            [
                {"type": "message", "role": "user", "content": "question"},
                {"type": "message", "role": "assistant", "content": "answer"},
            ],
            "answer",
        ),
        (
            [
                {"type": "turn", "turn_id": "run", "event": "start"},
                {"type": "message", "role": "user", "content": "question"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "part one "},
                        {"type": "output_text", "text": "part two"},
                    ],
                },
                {"type": "turn", "turn_id": "run", "event": "complete"},
            ],
            "part one part two",
        ),
        (
            [
                {"type": "message", "role": "user", "content": "question"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "input_text", "text": "input answer"}],
                },
            ],
            "input answer",
        ),
        (
            [
                {"type": "message", "role": "assistant", "content": "older"},
                {"type": "message", "role": "user", "content": "question"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "input_image", "image_url": "url"}],
                },
            ],
            None,
        ),
        (
            [
                {"type": "message", "role": "assistant", "content": "older"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "input_image", "image_url": "url"}],
                },
            ],
            "older",
        ),
        (
            [
                {"type": "message", "role": "assistant", "content": ""},
                {"type": "message", "role": "user", "content": "later question"},
            ],
            None,
        ),
        (
            [
                {"type": "message", "role": "user", "content": "question"},
                {"type": "message", "role": "assistant", "content": []},
            ],
            "",
        ),
        (
            [
                {"type": "message", "role": "user", "content": "question"},
                {"type": "function_call_output", "call_id": "c", "output": "tool"},
                {"type": "message", "role": "assistant", "content": "after tool"},
            ],
            "after tool",
        ),
        (
            [
                {"type": "function_call", "call_id": "c", "name": "read"},
                {"type": "function_call_output", "call_id": "c", "output": "tool"},
            ],
            None,
        ),
        (
            [
                {"type": "turn", "turn_id": "run", "event": "start"},
                {"type": "function_call", "call_id": "c", "name": "read"},
                {"type": "reasoning", "role": "assistant", "text": "thinking"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "final after reasoning",
                },
            ],
            "final after reasoning",
        ),
        (
            [
                {"type": "message", "role": "user", "content": "question"},
                {"type": "message", "role": "system", "content": "system note"},
                {"type": "message", "role": "assistant", "content": "answer"},
            ],
            "answer",
        ),
        (
            [
                {"type": "message", "role": "assistant", "content": "answer"},
                {"type": "message", "role": "user", "content": "question"},
                {"type": "message", "role": "assistant", "content": "newer"},
            ],
            "newer",
        ),
        (
            [
                {"role": "user", "content": "legacy question"},
                {"role": "assistant", "content": "legacy answer"},
            ],
            "legacy answer",
        ),
        (
            [
                {"role": "user", "content": "legacy question"},
                {
                    "role": "assistant",
                    "content": "commentary",
                    "phase": "commentary",
                },
                {"role": "assistant", "content": "legacy final"},
            ],
            "legacy final",
        ),
    ],
)
def test_checkpoint_answer_matches_projected_oracle(items, expected):
    checkpoint = _checkpoint(items)
    assert checkpoint_answer(checkpoint) == expected
    assert checkpoint_answer(checkpoint) == _reference_answer(checkpoint)


def test_checkpoint_answer_preserves_explicit_response_text_override():
    checkpoint = _checkpoint(
        [{"type": "message", "role": "assistant", "content": "message"}],
        response_text="stored response",
    )
    assert checkpoint_answer(checkpoint) == "stored response"


def test_checkpoint_answer_falls_back_for_non_message_tail():
    checkpoint = _checkpoint(
        [
            {"type": "message", "role": "assistant", "content": "old"},
            {"type": "message", "role": "user", "content": "question"},
            {"type": "message", "role": "assistant", "content": "candidate"},
            {"type": "custom_record", "payload": {"nested": True}},
        ]
    )
    assert checkpoint_answer(checkpoint) == _reference_answer(checkpoint)


@pytest.mark.asyncio
async def test_result_reads_leave_blocking_checkpoint_load_off_the_loop():
    store = InMemoryCheckpointStore()
    agent = Agent(name="answer", model=Mock(model_type="chat_completion"))
    agent.checkpoint_store = store
    service = AgentService(store=SQLiteServiceStore())
    service.store.bind_thread(ServiceThread("thread", "main"))
    namespace = agent.get_module_name()
    store.save_state(
        namespace,
        "thread",
        "run",
        {
            "status": "completed",
            "messages": {
                "items": [{"type": "message", "role": "assistant", "content": "done"}],
                "metadata": {},
            },
        },
    )
    record = service.store.admit("thread", "request", "prompt", namespace, run_id="run")
    claimed = service.store._claim_receipt(record, "owner")
    assert claimed is not None
    service.store.finish(claimed, "owner", "completed")
    main_thread = threading.current_thread()
    worker_threads = []
    original_load = store.load_state

    def record_thread(*args, **kwargs):
        worker_threads.append(threading.current_thread())
        return original_load(*args, **kwargs)

    store.load_state = record_thread
    service.register("main", lambda _thread: AgentSession(agent))
    try:
        result = await service.run_result("thread", "run")
        assert result.output == "done"
        assert worker_threads and all(
            thread is not main_thread for thread in worker_threads
        )
    finally:
        await service.aclose()
        service.store.close()
