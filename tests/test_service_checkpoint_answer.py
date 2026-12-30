"""Final-answer extraction preserves the projected ChatML contract."""

import asyncio
import threading
from unittest.mock import Mock

import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import InMemoryCheckpointStore, SQLiteCheckpointStore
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
    normalized = []
    for index, item in enumerate(items):
        if isinstance(item, dict) and "item_id" not in item:
            normalized.append({**item, "item_id": f"item-{index}"})
        else:
            normalized.append(item)
    return {
        "status": "completed",
        "messages": {"items": normalized, "metadata": {}},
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


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "text", "text": 123}],
        [{"type": "output_text", "text": 123}],
        [{"type": "input_audio", "input_audio": "invalid"}],
        [{"type": "text"}],
        [{"type": "text", "text": "kept"}, {"type": "input_audio", "input_audio": {}}],
    ],
)
def test_checkpoint_answer_malformed_parts_match_projected_oracle(content):
    checkpoint = _checkpoint(
        [
            {"type": "message", "role": "user", "content": "question"},
            {"type": "message", "role": "assistant", "content": content},
        ]
    )
    assert checkpoint_answer(checkpoint) == _reference_answer(checkpoint)


def test_checkpoint_answer_multiple_non_string_text_falls_back_to_typeerror():
    checkpoint = _checkpoint(
        [
            {"type": "message", "role": "user", "content": "question"},
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "first"},
                    {"type": "text", "text": 123},
                ],
            },
        ]
    )
    with pytest.raises(TypeError):
        checkpoint_answer(checkpoint)
    with pytest.raises(TypeError):
        _reference_answer(checkpoint)


def test_checkpoint_answer_accepts_mapping_subclass_parts():
    class Part(dict):
        pass

    checkpoint = _checkpoint(
        [
            {"type": "message", "role": "user", "content": "question"},
            {
                "type": "message",
                "role": "assistant",
                "content": [Part(type="text", text="mapped")],
            },
        ]
    )
    assert checkpoint_answer(checkpoint) == "mapped"
    assert _reference_answer(checkpoint) == "mapped"


def test_checkpoint_answer_duplicate_ids_fall_back_to_validation():
    checkpoint = _checkpoint(
        [
            {
                "type": "message",
                "role": "user",
                "content": "question",
                "item_id": "same",
            },
            {
                "type": "message",
                "role": "assistant",
                "content": "answer",
                "item_id": "same",
            },
        ]
    )
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        checkpoint_answer(checkpoint)
    with pytest.raises(ValueError, match="Duplicate ChatMessages item_id"):
        _reference_answer(checkpoint)


def test_checkpoint_answer_non_mapping_history_falls_back_to_projection_error():
    checkpoint = _checkpoint(
        [
            "not-a-mapping",
            {
                "type": "message",
                "role": "assistant",
                "content": "answer",
                "item_id": "assistant",
            },
        ]
    )
    with pytest.raises(AttributeError):
        checkpoint_answer(checkpoint)
    with pytest.raises(AttributeError):
        _reference_answer(checkpoint)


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


@pytest.mark.asyncio
async def test_result_offloads_checkpoint_answer_projection(monkeypatch):
    from msgflux.runtime.service import serialization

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
    original_answer = serialization.checkpoint_answer

    def record_thread(checkpoint):
        worker_threads.append(threading.current_thread())
        return original_answer(checkpoint)

    monkeypatch.setattr(serialization, "checkpoint_answer", record_thread)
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


@pytest.mark.asyncio
@pytest.mark.parametrize("override", ["sync", "async"])
async def test_result_reads_honor_sqlite_instance_overrides(tmp_path, override):
    store = SQLiteCheckpointStore(tmp_path / "checkpoints.sqlite3")
    agent = Agent(name="answer", model=Mock(model_type="chat_completion"))
    agent.checkpoint_store = store
    service = AgentService(store=SQLiteServiceStore())
    service.store.bind_thread(ServiceThread("thread", "main"))
    namespace = agent.get_module_name()
    state = {
        "status": "completed",
        "messages": {
            "items": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "stored",
                    "item_id": "assistant",
                }
            ],
            "metadata": {},
        },
    }
    store.save_state(namespace, "thread", "run", state)
    overridden = {
        **state,
        "messages": {
            "items": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "override",
                    "item_id": "assistant",
                }
            ],
            "metadata": {},
        },
    }
    if override == "sync":
        store.load_state = Mock(return_value=overridden)
    else:

        async def custom_aload_state(*_args):
            return overridden

        store.aload_state = custom_aload_state
    record = service.store.admit("thread", "request", "prompt", namespace, run_id="run")
    claimed = service.store._claim_receipt(record, "owner")
    assert claimed is not None
    service.store.finish(claimed, "owner", "completed")
    service.register("main", lambda _thread: AgentSession(agent))
    try:
        result = await service.run_result("thread", "run")
        assert result.output == "override"
        paused = {**overridden, "status": "paused"}
        if override == "sync":
            store.load_state.return_value = paused
        else:

            async def custom_paused_aload(*_args):
                return paused

            store.aload_state = custom_paused_aload
        inspection = await service.inspect_run("thread", "run")
        assert inspection.checkpoint_status == "paused"
        assert "Admission and checkpoint statuses differ." in inspection.reasons
    finally:
        await service.aclose()
        service.store.close()
        store.close()


@pytest.mark.asyncio
async def test_cancelled_result_read_joins_worker_before_releasing_session():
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
                "items": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": "done",
                        "item_id": "assistant",
                    }
                ],
                "metadata": {},
            },
        },
    )
    record = service.store.admit("thread", "request", "prompt", namespace, run_id="run")
    claimed = service.store._claim_receipt(record, "owner")
    assert claimed is not None
    service.store.finish(claimed, "owner", "completed")
    entered = threading.Event()
    release = threading.Event()

    def blocked_load(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        raise RuntimeError("late read failure")

    store.load_state = blocked_load
    service.register("main", lambda _thread: AgentSession(agent))
    task = None
    try:
        task = asyncio.create_task(service.run_result("thread", "run"))
        while not entered.is_set():
            await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        if task is not None and not task.done():
            await asyncio.gather(task, return_exceptions=True)
        await service.aclose()
        service.store.close()


@pytest.mark.asyncio
async def test_async_read_joins_and_preserves_cancellation():
    service = AgentService(store=SQLiteServiceStore())
    entered = asyncio.Event()
    release = asyncio.Event()

    async def failing_read():
        entered.set()
        await release.wait()
        raise RuntimeError("late async read failure")

    task = None
    try:
        task = asyncio.create_task(service._run_async_read(failing_read()))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        if task is not None and not task.done():
            await asyncio.gather(task, return_exceptions=True)
        await service.aclose()
        service.store.close()
