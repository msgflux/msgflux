"""Real socket integration for service lifetime and frontend reconnection."""

import asyncio
import gc
import os
import socket
import weakref
from contextlib import aclosing, asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("litestar")
uvicorn = pytest.importorskip("uvicorn")

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import InMemoryCheckpointStore, SQLiteCheckpointStore
from msgflux.models.providers.opencode import OpenCodeGoChatCompletion
from msgflux.models.response import ModelResponse
from msgflux.models.tool_call_agg import ToolCallAggregator
from msgflux.nn import Agent
from msgflux.nn.hooks import Hook
from msgflux.runtime import (
    AgentApprovals,
    AgentWorkspace,
    DockerWorkspaceBackend,
    InMemoryApprovalStore,
    PermissionSet,
)
from msgflux.runtime.context import get_execution_scope
from msgflux.runtime.event_hub import get_event_hub
from msgflux.runtime.events import ExecutionEvent
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.tools.builtin import BashTool, ReadFileTool
from msgflux.runtime.service.http import (
    AgentServiceClient,
    AgentServiceHTTPError,
    create_service_app,
)

TOKEN = "socket-integration-token"


def _response(text):
    response = ModelResponse()
    response.set_response_type("text_generation")
    response.add(text)
    return response


@pytest.mark.asyncio
async def test_recent_snapshots_page_before_item_without_detaching_watch(
    tmp_path, monkeypatch
):
    store = SQLiteCheckpointStore(str(tmp_path / "checkpoints.sqlite3"))
    agent = _agent(lambda *_: _response("answer"), checkpoints=store)
    namespace = agent.get_module_name()
    hub = get_event_hub()
    subscribe = Mock(wraps=hub._subscribe)
    monkeypatch.setattr(hub, "_subscribe", subscribe)
    fetch = Mock(wraps=store._fetch_item_texts)
    monkeypatch.setattr(store, "_fetch_item_texts", fetch)

    try:
        async with _server(lambda _: AgentSession(agent)) as (_, url):
            async with aclosing(AgentServiceClient(url, token=TOKEN)) as client:
                thread_id = (await client.open_thread("main")).thread_id
                messages = ChatMessages(thread_id=thread_id, namespace=namespace)
                for index in range(70):
                    messages.add_user(f"Prompt {index}")
                    messages.append(
                        {
                            "type": "function_call",
                            "call_id": f"call-{index}",
                            "name": "read",
                            "arguments": "{}",
                        }
                    )
                    messages.add_tool(f"call-{index}", f"Result {index}")
                    messages.add_assistant(f"Answer {index}")

                def save():
                    store.save_state(
                        namespace,
                        thread_id,
                        "saved",
                        {"status": "completed", "messages": messages._to_state()},
                    )

                save()
                full = await client.snapshot(thread_id)
                assert len(full.messages) == 280
                subscribe.assert_not_called()
                fetch.reset_mock()
                recent = await client.snapshot(thread_id, limit=2)
                assert recent.messages == full.messages[-8:]
                assert isinstance(recent.at_item_id, str)
                subscribe.assert_not_called()
                assert sum(len(call.args[2]) for call in fetch.call_args_list) < 60
                before_answer = await client.snapshot(
                    thread_id, limit=1, at_item_id=full.messages[-1]["message_id"]
                )
                assert before_answer.messages == full.messages[-4:-1]

                async with client.watch(thread_id, limit=2) as watch:
                    assert watch.snapshot.messages == recent.messages
                    assert watch.snapshot.at_item_id == recent.at_item_id
                    subscribe.assert_called_once()
                    messages.add_user("New prompt")
                    messages.add_assistant("New answer")
                    save()
                    hub.publish(
                        thread_id,
                        ExecutionEvent("message.end", "", {"content": "New answer"}),
                    )
                    earlier = await client.snapshot(
                        thread_id, limit=2, at_item_id=recent.at_item_id
                    )
                    assert earlier.messages == full.messages[-16:-8]
                    event = await asyncio.wait_for(anext(watch), 2)
                    assert event.data["content"] == "New answer"
                    subscribe.assert_called_once()

                oldest = await client.snapshot(
                    thread_id, limit=100, at_item_id=earlier.at_item_id
                )
                assert oldest.messages == full.messages[:-16]
                assert not isinstance(oldest.at_item_id, str)
                with pytest.raises(AgentServiceHTTPError) as error:
                    await client.snapshot(thread_id, limit=2, at_item_id="unknown")
                assert error.value.code == "invalid_request"
    finally:
        store.close()


def _agent(
    answer, *, name="main", tools=(), checkpoints=None, approvals=None, agent_dir=None
):
    model = Mock()
    model.model_type = "chat_completion"
    if checkpoints is None and agent_dir is None:
        checkpoints = InMemoryCheckpointStore()
    agent = Agent(
        name=name,
        model=model,
        tools=list(tools),
        checkpoint_store=checkpoints,
        approvals=approvals,
        agent_dir=agent_dir,
    )
    agent.generator.aforward = AsyncMock(side_effect=answer)
    return agent


@asynccontextmanager
async def _server(
    factory, *, journal_path=":memory:", event_buffer_limit=1024, http_config=None
):
    journal = SQLiteServiceStore(journal_path)
    service = AgentService(store=journal)
    service.register("main", factory)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    listener.setblocking(False)
    port = listener.getsockname()[1]
    config = uvicorn.Config(
        create_service_app(
            service,
            token=TOKEN,
            http_config=http_config,
            event_buffer_limit=event_buffer_limit,
        ),
        host="127.0.0.1",
        port=port,
        log_level="error",
        access_log=False,
        ws="none",
        lifespan="on",
        timeout_graceful_shutdown=2,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve(sockets=[listener]))

    async def started():
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("Server exited before startup")
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(started(), 5)
        yield service, f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, 5)
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            listener.close()
            await service.aclose()
            journal.close()


async def _root_terminal(watcher, run_id):
    events = []
    async for event in watcher:
        events.append(event)
        if (
            event.run_id == run_id
            and len(event.source_path) == 1
            and event.type in {"run.end", "run.error", "run.paused", "run.interrupted"}
        ):
            return events
    raise AssertionError("Connection ended before the run settled")


async def _no_watchers(thread_id):
    while get_event_hub()._watchers.get(thread_id):
        await asyncio.sleep(0.01)


async def _first_message_delta(watcher):
    received = []
    async for event in watcher:
        received.append(event)
        if event.type == "message.delta":
            return received
    raise AssertionError("Connection ended before the first text delta")


def _mock_chat_text_provider(monkeypatch, model, mode, release, *, second_release=None):
    request_count = 0

    async def provider(_model, _metadata, **params):
        nonlocal request_count
        request_count += 1
        assert params["tools"]
        if mode == "nonstream":
            assert not params.get("stream")
            return model.api_adapter.decode_response(
                {"choices": [{"message": {"content": "Answer"}}]}
            )
        assert params.get("stream") is True
        first_request = request_count == 1

        async def chunks():
            def event(delta, finish_reason=None):
                return model.api_adapter.decode_stream_event(
                    {"choices": [{"delta": delta, "finish_reason": finish_reason}]}
                )

            if not first_request and second_release is None:
                yield event({"content": "Answer"}, "stop")
                return
            yield event({"content": "First"})
            await (release if first_request else second_release).wait()
            yield event({"content": " second"})
            if mode == "tool":
                yield event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ]
                    },
                    "tool_calls",
                )

        return chunks()

    monkeypatch.setattr(OpenCodeGoChatCompletion, "_aexecute_with_metadata", provider)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["final", "tool", "steering", "buffered", "nonstream"])
async def test_chat_text_crosses_sse_before_tool_classification(monkeypatch, mode):
    release = asyncio.Event()
    calls = []

    def lookup() -> str:
        """Return a value to the assistant."""
        calls.append("lookup")
        return "result"

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "offline-test-key")
    model = OpenCodeGoChatCompletion("deepseek-v4.1-flash", retry=False)
    _mock_chat_text_provider(monkeypatch, model, mode, release)
    incremental = mode in {"final", "tool", "steering"}
    agent = Agent(
        name="main",
        model=model,
        tools=[lookup],
        checkpoint_store=InMemoryCheckpointStore(),
        config={"stream": mode != "nonstream"},
    )
    if mode == "buffered":
        Hook(
            event="transform_output",
            handler=lambda ctx: replace(ctx, output=ctx.output.upper()),
        ).register(agent)

    async with _server(lambda _: AgentSession(agent)) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main")
            async with client.watch(thread.thread_id) as watcher:
                receipt = await client.prompt(
                    thread.thread_id, "hello", request_id=mode
                )
                received = []
                if incremental:
                    received = await asyncio.wait_for(_first_message_delta(watcher), 3)
                    first_delta = received[-1]
                    message_id = first_delta.data["message_id"]
                    assert first_delta.data["delta"] == "First"
                    assert first_delta.source_path == ("agent:main",)
                    assert not release.is_set()
                    async with client.watch(thread.thread_id) as reconnected:
                        (active,) = reconnected.snapshot.active_runs
                        assert active["message_id"] == message_id
                        assert active["streaming_message"] == "First"
                if mode == "steering":
                    notice = await client.steer_thread(thread.thread_id, "Continue")
                    assert notice.status == "queued"
                    assert notice.run_id == receipt.run_id
                release.set()
                received += await asyncio.wait_for(
                    _root_terminal(watcher, receipt.run_id), 3
                )
            ended = [event.data for event in received if event.type == "message.end"]
            deltas = [event.data for event in received if event.type == "message.delta"]
            if incremental:
                assert [
                    delta["delta"]
                    for delta in deltas
                    if delta["message_id"] == message_id
                ] == [
                    "First",
                    " second",
                ]
                assert ended[0] == {
                    "message_id": message_id,
                    "phase": "commentary" if mode == "tool" else "final",
                    "content": "First second",
                }
                assert not any(event.type == "commentary.delta" for event in received)
            else:
                assert not deltas
                assert ended == [
                    {"content": "FIRST SECOND" if mode == "buffered" else "Answer"}
                ]
            assert calls == (["lookup"] if mode == "tool" else [])
            if mode in {"tool", "steering"}:
                assert ended[1] == {
                    "content": "Answer",
                    "phase": "final",
                    "message_id": deltas[-1]["message_id"],
                }
                assert ended[1]["message_id"] != message_id
            assert (await service.wait(thread.thread_id, mode)).status == "completed"
        finally:
            release.set()
            await client.aclose()


@pytest.mark.asyncio
async def test_reconnect_between_steered_responses_with_identical_text(monkeypatch):
    first_release, second_release = asyncio.Event(), asyncio.Event()

    def lookup() -> str:
        """Offer a tool that the provider never calls."""
        return "result"

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "offline-test-key")
    model = OpenCodeGoChatCompletion("deepseek-v4.1-flash", retry=False)
    _mock_chat_text_provider(
        monkeypatch,
        model,
        "steering",
        first_release,
        second_release=second_release,
    )
    agent = Agent(
        name="main",
        model=model,
        tools=[lookup],
        checkpoint_store=InMemoryCheckpointStore(),
        config={"stream": True},
    )
    async with _server(lambda _: AgentSession(agent)) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main")
            async with client.watch(thread.thread_id) as original:
                receipt = await client.prompt(
                    thread.thread_id, "hello", request_id="steer"
                )
                received = await asyncio.wait_for(_first_message_delta(original), 3)
                first_id = received[-1].data["message_id"]
                notice = await client.steer_thread(thread.thread_id, "Repeat that")
                assert notice.run_id == receipt.run_id and notice.status == "queued"
                first_release.set()
                async with asyncio.timeout(3):
                    async for event in original:
                        if (
                            event.type == "message.delta"
                            and event.data["message_id"] != first_id
                        ):
                            second_id = event.data["message_id"]
                            break
                async with client.watch(thread.thread_id) as reconnected:
                    history = reconnected.snapshot.messages
                    assert [
                        item["message_id"]
                        for item in history
                        if item["role"] == "assistant"
                    ] == [first_id]
                    assert (
                        reconnected.snapshot.active_runs[0]["message_id"] == second_id
                    )
                    assert (
                        reconnected.snapshot.active_runs[0]["streaming_message"]
                        == "First"
                    )
                    second_release.set()
                    tail = await asyncio.wait_for(
                        _root_terminal(reconnected, receipt.run_id), 3
                    )
                    assert [
                        event.data["message_id"]
                        for event in tail
                        if event.type == "message.end"
                    ] == [first_id, second_id]
                    assert (
                        await service.wait(thread.thread_id, "steer")
                    ).status == "completed"
                    snapshot = await client.snapshot(thread.thread_id)
                    assert [
                        (item["message_id"], item["content"])
                        for item in snapshot.messages
                        if item["role"] == "assistant"
                    ] == [(first_id, "First second"), (second_id, "First second")]
        finally:
            first_release.set()
            second_release.set()
            await client.aclose()


@pytest.mark.asyncio
async def test_two_frontends_detach_reconnect_and_deduplicate_over_real_tcp():
    entered, release = asyncio.Event(), asyncio.Event()

    async def answer(**_kwargs):
        entered.set()
        await release.wait()
        return _response("Olá — 日本語 — 🌋")

    agent = _agent(answer)
    async with _server(lambda _thread: AgentSession(agent)) as (service, url):
        first = AgentServiceClient(url, token=TOKEN)
        second = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await first.open_thread("main", thread_id="socket-two-fronts")
            assert await first.agents() == ("main",)
            assert thread in await second.threads()
            async with second.watch(thread.thread_id) as remaining:
                assert remaining.snapshot.thread_id == thread.thread_id
                async with first.watch(thread.thread_id) as detached:
                    receipt = await first.prompt(
                        thread.thread_id, "hello", request_id="same"
                    )
                    event = await asyncio.wait_for(anext(detached), 3)
                    assert event.type == "run.start"
                    await asyncio.wait_for(entered.wait(), 3)
                assert not release.is_set()
                assert (
                    await second.receipt(thread.thread_id, "same")
                ).status == "running"
                release.set()
                events = await asyncio.wait_for(
                    _root_terminal(remaining, receipt.run_id), 3
                )
                assert any(
                    event.type == "message.end" and "日本語" in str(event.data)
                    for event in events
                )
                assert (
                    await service.wait(thread.thread_id, "same")
                ).status == "completed"
            async with first.watch(thread.thread_id) as reattached:
                assert any("Olá" in str(item) for item in reattached.snapshot.messages)
                assert reattached.snapshot.active_runs == ()
            duplicate = await second.prompt(
                thread.thread_id, "hello", request_id="same"
            )
            assert duplicate.run_id == receipt.run_id
            assert duplicate.status == "completed"
            assert agent.generator.aforward.await_count == 1
            await asyncio.wait_for(_no_watchers(thread.thread_id), 3)
        finally:
            release.set()
            await first.aclose()
            await second.aclose()


@pytest.mark.asyncio
async def test_tcp_sse_watcher_spans_managed_release_and_reload(tmp_path):
    agents = []
    observed_history = []
    agent_dir = tmp_path / "tcp-watch-reload-agent"

    def factory(_thread):
        generation = len(agents)

        async def answer(**kwargs):
            if generation:
                observed_history.extend(kwargs["messages"].to_chatml())
            return _response(f"socket-answer-{generation}")

        agent = _agent(answer, name="main", agent_dir=agent_dir)
        agents.append(agent)
        return AgentSession(agent)

    async with _server(factory) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        watcher_context = None
        try:
            thread = await client.open_thread("main", thread_id="tcp-watch-reload")
            first = await client.prompt(
                thread.thread_id, "remember silver pine", request_id="one"
            )
            assert (
                await service.wait(thread.thread_id, first.request_id)
            ).status == "completed"
            old_agent = agents[0]
            old_agent_ref = weakref.ref(old_agent)
            old_resources = old_agent._owned_threads[thread.thread_id].resources

            context = client.watch(thread.thread_id)
            watcher = await context.__aenter__()
            watcher_context = context
            assert any(
                item.get("role") == "user"
                and "remember silver pine" in item.get("content", "")
                for item in watcher.snapshot.messages
            )
            assert await service.release_session(thread.thread_id) is True
            assert old_resources._closed
            agents[0] = None
            del old_agent
            gc.collect()
            assert old_agent_ref() is None

            second = await client.prompt(
                thread.thread_id, "what did I ask?", request_id="two"
            )
            assert (
                await service.wait(thread.thread_id, second.request_id)
            ).status == "completed"
            assert await service.release_session(thread.thread_id) is True
            assert any(
                item.get("role") == "user"
                and "remember silver pine" in item.get("content", "")
                for item in observed_history
            )

            events = await asyncio.wait_for(_root_terminal(watcher, second.run_id), 3)
            assert any(
                event.type == "run.end" and event.run_id == second.run_id
                for event in events
            )
            await watcher_context.__aexit__(None, None, None)
            watcher_context = None
            await asyncio.wait_for(_no_watchers(thread.thread_id), 3)
        finally:
            if watcher_context is not None:
                await watcher_context.__aexit__(None, None, None)
            await client.aclose()


@pytest.mark.asyncio
async def test_remote_interrupt_targets_one_thread_and_preserves_other_run():
    entered = {key: asyncio.Event() for key in ("one", "two")}
    release = asyncio.Event()

    def factory(binding):
        thread_id = binding.thread_id

        async def answer(**_kwargs):
            entered[thread_id].set()
            if thread_id == "one":
                signal = get_execution_scope().abort_signal
                await signal.wait()
                signal.raise_if_aborted()
            else:
                await release.wait()
            return _response("done")

        return AgentSession(_agent(answer))

    async with _server(factory) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            for thread in entered:
                await client.open_thread("main", thread_id=thread)
            first = await client.prompt("one", "first", request_id="one")
            second = await client.prompt("two", "second", request_id="two")
            await asyncio.wait_for(
                asyncio.gather(*(event.wait() for event in entered.values())), 3
            )
            assert await client.interrupt("two", first.run_id) is False
            assert await client.interrupt("one", first.run_id) is True
            assert (await service.wait("one", "one")).status == "interrupted"
            assert (await client.receipt("two", "two")).status == "running"
            release.set()
            assert (await service.wait("two", "two")).status == "completed"
            assert (await client.receipt("two", "two")).run_id == second.run_id
        finally:
            release.set()
            await client.aclose()


@pytest.mark.asyncio
async def test_remote_steering_reaches_next_model_request_after_tool():
    entered, release = asyncio.Event(), asyncio.Event()
    history = []

    async def lookup(query: str):
        entered.set()
        await release.wait()
        return query

    calls = ToolCallAggregator()
    calls.process(0, "lookup-1", "lookup", '{"query":"value"}')
    tool_response = ModelResponse()
    tool_response.set_response_type("tool_call")
    tool_response.add(calls)

    async def answer(**kwargs):
        history.append(kwargs["messages"].to_chatml())
        return tool_response if len(history) == 1 else _response("steered")

    agent = _agent(answer, tools=[lookup])
    async with _server(lambda _thread: AgentSession(agent)) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main")
            receipt = await client.prompt(
                thread.thread_id, "look up", request_id="steer"
            )
            await asyncio.wait_for(entered.wait(), 3)
            notice = await client.steer(
                thread.thread_id, receipt.run_id, "Use the existing tests"
            )
            assert notice["notification_id"]
            release.set()
            assert (await service.wait(thread.thread_id, "steer")).status == "completed"
            assert "Use the existing tests" in str(history[-1])
        finally:
            release.set()
            await client.aclose()


@pytest.mark.asyncio
async def test_real_stream_errors_and_failed_provider_remain_observable():
    async def failure(**_kwargs):
        raise RuntimeError("offline provider")

    agent = _agent(failure)
    async with _server(lambda _thread: AgentSession(agent)) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        invalid = AgentServiceClient(url, token="wrong")
        try:
            with pytest.raises(AgentServiceHTTPError) as error:
                async with invalid.watch("missing"):
                    pass
            assert error.value.status_code == 401
            with pytest.raises(AgentServiceHTTPError) as error:
                async with client.watch("missing"):
                    pass
            assert error.value.status_code == 404
            thread = await client.open_thread("main")
            async with client.watch(thread.thread_id) as observer:
                receipt = await client.prompt(
                    thread.thread_id, "fail", request_id="failed"
                )
                events = await asyncio.wait_for(
                    _root_terminal(observer, receipt.run_id), 3
                )
                assert events[-1].type == "run.error"
            assert (await service.wait(thread.thread_id, "failed")).status == "failed"
            assert (
                await client.receipt(thread.thread_id, "failed")
            ).error == "offline provider"
            await asyncio.wait_for(_no_watchers(thread.thread_id), 3)
        finally:
            await invalid.aclose()
            await client.aclose()


@pytest.mark.asyncio
async def test_remote_approval_pause_resumes_same_run_after_host_decision():
    approvals = InMemoryApprovalStore()
    invoked = []

    def change(value: str):
        invoked.append(value)
        return value

    calls = ToolCallAggregator()
    calls.process(0, "change-1", "change", '{"value":"approved"}')
    tool = ModelResponse()
    tool.set_response_type("tool_call")
    tool.add(calls)
    responses = iter([tool, _response("done")])
    agent = _agent(
        lambda **_kwargs: next(responses),
        tools=[change],
        approvals=AgentApprovals(approvals, {"change": "v1"}, "socket-policy"),
    )
    factory = lambda _thread: AgentSession(
        agent, scope_factory=lambda scope: scope.with_overrides(principal="socket-user")
    )
    async with _server(factory) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main")
            receipt = await client.prompt(
                thread.thread_id, "change", request_id="approval"
            )
            assert (await service.wait(thread.thread_id, "approval")).status == "paused"
            assert invoked == []
            snapshot = await client.snapshot(thread.thread_id)
            assert snapshot.approvals
            approval = approvals.pending("main", thread.thread_id, receipt.run_id)[0]
            await agent.adecide_approval(
                approval.request_id, approved=True, decided_by="socket-user"
            )
            async with client.watch(thread.thread_id) as observer:
                resumed = await client.resume_checkpoint(
                    thread.thread_id, receipt.run_id
                )
                assert resumed.run_id == receipt.run_id
                await asyncio.wait_for(_root_terminal(observer, receipt.run_id), 3)
            assert (
                await service.wait(thread.thread_id, "approval")
            ).status == "completed"
            assert invoked == ["approved"]
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_server_restart_restores_history_and_receipt_without_repeating_input(
    tmp_path,
):
    journal_path = tmp_path / "service.sqlite3"
    checkpoint_path = tmp_path / "checkpoints.sqlite3"
    checkpoints = SQLiteCheckpointStore(str(checkpoint_path))
    first_agent = _agent(
        lambda **_kwargs: _response("saved cobalt"), checkpoints=checkpoints
    )
    async with _server(
        lambda _thread: AgentSession(first_agent), journal_path=journal_path
    ) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main", thread_id="persistent-http")
            original = await client.prompt(
                thread.thread_id, "remember cobalt", request_id="old"
            )
            assert (await service.wait(thread.thread_id, "old")).status == "completed"
        finally:
            await client.aclose()
    checkpoints.close()

    seen = []

    async def answer(**kwargs):
        seen.append(kwargs["messages"].to_chatml())
        return _response("cobalt")

    reopened = SQLiteCheckpointStore(str(checkpoint_path))
    second_agent = _agent(answer, checkpoints=reopened)
    try:
        async with _server(
            lambda _thread: AgentSession(second_agent), journal_path=journal_path
        ) as (service, url):
            client = AgentServiceClient(url, token=TOKEN)
            try:
                async with client.watch(thread.thread_id) as observer:
                    assert "saved cobalt" in str(observer.snapshot.messages)
                old = await client.receipt(thread.thread_id, "old")
                assert old.run_id == original.run_id and old.status == "completed"
                duplicate = await client.prompt(
                    thread.thread_id, "remember cobalt", request_id="old"
                )
                assert duplicate == old
                assert second_agent.generator.aforward.await_count == 0
                await client.prompt(thread.thread_id, "what word?", request_id="new")
                assert (
                    await service.wait(thread.thread_id, "new")
                ).status == "completed"
                assert "saved cobalt" in str(seen)
                assert second_agent.generator.aforward.await_count == 1
            finally:
                await client.aclose()
    finally:
        reopened.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_kind", ["local", "docker"])
async def test_workspace_read_and_real_bash_results_are_portable_over_sse(
    tmp_path, backend_kind
):
    (tmp_path / "note.txt").write_text("workspace-value", encoding="utf-8")
    if backend_kind == "docker":
        image = os.environ.get("MSGFLUX_TEST_DOCKER_IMAGE")
        if not image:
            pytest.skip("Set MSGFLUX_TEST_DOCKER_IMAGE to a trusted local image ID")
        workspace = await AgentWorkspace.open(
            DockerWorkspaceBackend(tmp_path, image=image),
            "http-docker",
            permissions=PermissionSet(
                [
                    "process.execute",
                    "process.workspace",
                    "filesystem.read",
                ]
            ),
            write_guarantee="cooperative_compare",
        )
        expected_cwd = "/workspace"
    else:
        workspace = AgentWorkspace.local(tmp_path)
        expected_cwd = str(tmp_path)
    calls = ToolCallAggregator()
    calls.process(
        0, "read-file", "read", '{"path":"note.txt","offset":null,"limit":null}'
    )
    calls.process(
        1, "bash-cmd", "bash", '{"command":"pwd; cat note.txt","timeout_ms":1000}'
    )
    tool = ModelResponse()
    tool.set_response_type("tool_call")
    tool.add(calls)
    responses = iter([tool, _response("done")])
    agent = _agent(
        lambda **_kwargs: next(responses), tools=[ReadFileTool(), BashTool()]
    )
    agent.workspace = workspace
    factory = lambda _thread: AgentSession(agent)
    try:
        async with _server(factory) as (service, url):
            client = AgentServiceClient(url, token=TOKEN)
            try:
                thread = await client.open_thread("main")
                async with client.watch(thread.thread_id) as observer:
                    receipt = await client.prompt(
                        thread.thread_id, "inspect", request_id="workspace"
                    )
                    events = await asyncio.wait_for(
                        _root_terminal(observer, receipt.run_id), 5
                    )
                assert (
                    await service.wait(thread.thread_id, "workspace")
                ).status == "completed"
                tool_events = [event for event in events if event.type == "tool.end"]
                assert len(tool_events) == 2
                assert "workspace-value" in str(tool_events)
                shell = next(
                    event for event in tool_events if event.data["tool_name"] == "bash"
                )
                assert isinstance(shell.data["result"], dict)
                assert expected_cwd in str(shell.data["result"])
            finally:
                await client.aclose()
    finally:
        await workspace.aclose()


@pytest.mark.asyncio
async def test_observer_overflow_reports_reconnect_without_canceling_run():
    agent = _agent(lambda **_kwargs: _response("buffered answer"))
    async with _server(lambda _thread: AgentSession(agent), event_buffer_limit=1) as (
        service,
        url,
    ):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main")
            async with client.watch(thread.thread_id) as observer:
                await client.prompt(thread.thread_id, "hello", request_id="overflow")
                with pytest.raises(AgentServiceHTTPError, match="reconnect") as raised:
                    await asyncio.wait_for(_root_terminal(observer, "any"), 3)
                assert raised.value.code == "observer_overflow"
                assert raised.value.status_code is None
            assert (
                await service.wait(thread.thread_id, "overflow")
            ).status == "completed"
            async with client.watch(thread.thread_id) as reattached:
                assert "buffered answer" in str(reattached.snapshot.messages)
            await asyncio.wait_for(_no_watchers(thread.thread_id), 3)
        finally:
            await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["blank", "whitespace", "timeout", "provider"])
async def test_run_failure_message_matches_event_result_and_reopened_journal(
    kind, tmp_path
):
    import httpx2

    from msgflux.exceptions import ModelProviderHTTPError

    error = {
        "blank": RuntimeError(),
        "whitespace": RuntimeError("   "),
        "timeout": httpx2.ReadTimeout(""),
        "provider": ModelProviderHTTPError(
            status_code=429,
            description="Rate limit reached",
            provider="openai-codex",
            model_id="test-model",
            code="rate_limit_exceeded",
            request_id="request-123",
            response={"private": "raw-response-marker"},
        ),
    }[kind]
    expected = {
        "blank": "RuntimeError",
        "whitespace": "RuntimeError",
        "timeout": "ReadTimeout",
        "provider": str(error),
    }[kind]

    async def failure(**_kwargs):
        raise error

    journal_path = tmp_path / "failure-journal.sqlite3"
    agent = _agent(failure)
    async with _server(
        lambda _thread: AgentSession(agent), journal_path=journal_path
    ) as (service, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main")
            async with client.watch(thread.thread_id) as watcher:
                receipt = await client.prompt(
                    thread.thread_id, "fail", request_id="failed"
                )
                events = await asyncio.wait_for(
                    _root_terminal(watcher, receipt.run_id), 5
                )
            settled = await asyncio.wait_for(
                service.wait(thread.thread_id, "failed"), 5
            )
            assert events[-1].type == "run.error"
            assert events[-1].data["error"] == expected
            assert settled.status == "failed"
            assert settled.error == expected
            assert (await client.receipt(thread.thread_id, "failed")).error == expected
            result = await client.run_result(thread.thread_id, receipt.run_id)
            assert result.status == "failed"
            assert result.error == expected
            assert result.output is None
            assert (await client.thread_result(thread.thread_id)) == result
            assert (
                await client.inspect_run(thread.thread_id, receipt.run_id)
            ).checkpoint_status == "failed"
            assert "raw-response-marker" not in str(events)
            assert "raw-response-marker" not in str(result)
        finally:
            await client.aclose()

    reopened = SQLiteServiceStore(journal_path)
    try:
        assert reopened.get(thread.thread_id, "failed").receipt.error == expected
    finally:
        reopened.close()


@pytest.mark.asyncio
async def test_thread_extensions_include_factory_registrations_and_live_changes():
    from msgflux.nn.extensions import AgentExtension

    agent = _agent(lambda **_kwargs: _response("answer"))
    defaults = tuple(sorted(agent.extensions))
    agent.register_extension("factory_only", AgentExtension("factory_only"))
    async with _server(lambda _thread: AgentSession(agent)) as (_, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            thread = await client.open_thread("main")
            assert (await client.inspect_agent("main")).configuration is None
            assert await client.thread_extensions(thread.thread_id) == tuple(
                sorted((*defaults, "factory_only"))
            )
            await agent.aremove_extension("factory_only")
            assert await client.thread_extensions(thread.thread_id) == defaults
        finally:
            await client.aclose()


@pytest.mark.asyncio
async def test_http_thread_listing_can_order_by_latest_admission():
    async with _server(
        lambda _thread: AgentSession(_agent(lambda **_: _response("ok")))
    ) as (_, url):
        client = AgentServiceClient(url, token=TOKEN)
        try:
            for name in ("aaa", "zzz"):
                await client.open_thread("main", thread_id=name)
            await client.prompt("zzz", "first prompt", request_id="first")
            assert [
                thread.thread_id for thread in await client.threads(recent=True)
            ] == [
                "zzz",
                "aaa",
            ]
            assert [thread.thread_id for thread in await client.threads()] == [
                "aaa",
                "zzz",
            ]
        finally:
            await client.aclose()
