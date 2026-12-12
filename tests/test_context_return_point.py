import json

import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.runtime import ContextScopeController, ExecutionScope
from tests.test_agent_scope_resume import scope_agent, scope_response, text_response


def test_parent_is_a_detached_snapshot():
    m = ChatMessages()
    m.add_user("main")
    m[0]["metadata"] = {"nested": [1]}
    ctl = ContextScopeController()
    ctl.open(m, "work")
    m[0]["metadata"]["nested"].append(2)
    m.add_user("private note")
    ctl.close(m, summary="back")
    assert m[0]["metadata"]["nested"] == [1]
    assert "private note" not in str(m._to_state())


@pytest.mark.asyncio
async def test_sqlite_reopen_preserves_scope_pairs_only(tmp_path):
    path = tmp_path / "state.sqlite"
    views = []

    async def execute(run, prompt, results):
        checkpoints = SQLiteCheckpointStore(path)
        agent = scope_agent(checkpoints, results)

        def reply(**kwargs):
            views.append(kwargs["messages"]._to_state())
            return results.pop(0)

        agent.generator.aforward.side_effect = reply
        scope = ExecutionScope(namespace="scopes", thread_id="t", run_id=run)
        try:
            await agent.acall(prompt, scope=scope)
            return checkpoints.load_state("scopes", "t", run)
        finally:
            await agent.aclose()
            checkpoints.close()

    first = await execute(
        "a",
        "primary task",
        [
            scope_response(
                "open_context_scope",
                {"name": "work", "summary": "Verify the cause"},
                False,
            ),
            text_response("PRIVATE_TRANSCRIPT"),
        ],
    )
    assert first["runtime"]["branch_id"] == "work"
    assert "primary task" in str(views[1]["items"])
    second = await execute(
        "b",
        "Bring back the result",
        [
            scope_response(
                "close_context_scope",
                {"name": "work", "summary": "Found the cause"},
                False,
            ),
            text_response("done"),
        ],
    )
    assert "PRIVATE_TRANSCRIPT" in str(views[2]["items"])
    for state in [second["messages"], views[-1]]:
        assert "PRIVATE_TRANSCRIPT" not in str(state)
        assert "primary task" in str(state["items"])
        assert "Bring back the result" in str(state["items"])
        boundary = [item for item in state["items"] if item.get("call_id")]
        assert [(item["type"], item["call_id"]) for item in boundary] == [
            ("function_call", "open_context_scope"),
            ("function_call_output", "open_context_scope"),
            ("function_call", "close_context_scope"),
            ("function_call_output", "close_context_scope"),
        ]
        assert json.loads(boundary[2]["arguments"])["summary"] == "Found the cause"
        assert "Found the cause" in str(boundary[3]["output"])
    assert second["runtime"]["branch_id"] == "root"
    checkpoints = SQLiteCheckpointStore(path)
    try:
        assert checkpoints.load_latest_run("scopes", "t") == second
        assert checkpoints.load_state("scopes", "t", "a") == first
    finally:
        checkpoints.close()


def _opened():
    messages = ChatMessages()
    for index in range(130):
        messages.add_user(f"original {index}")
    messages[0]["metadata"] = {"nested": [0]}
    ContextScopeController().open(messages, "work")
    messages.add_user("private")
    return messages


def _root(state):
    return state["metadata"]["runtime"]["context_scopes"]["branches"]["root"]


def test_checkpoint_references_only_the_matching_prefix():
    messages = _opened()
    state = messages._to_state()
    root = _root(state)
    assert root["items_count"] == 130
    assert "prefix_sha256_v1" in root
    assert "items_pages" not in root and "items" not in root
    assert "original 0" not in str(root)
    restored = ChatMessages()
    restored._hydrate_state(state)
    restored[0]["metadata"]["nested"].append(9)
    ContextScopeController.restore(restored).close(restored, summary="result")
    assert restored[0]["metadata"]["nested"] == [0]
    assert "private" not in str(restored._to_state())
    assert "items_pages" not in _root(restored._to_state())
    assert state == messages._to_state()


@pytest.mark.parametrize("change", ["edit", "truncate", "legacy", "non_json"])
def test_return_preserves_suspended_main_on_divergence(change):
    messages = _opened()
    if change == "edit":
        messages[0]["metadata"]["nested"][0] = False
    if change == "truncate":
        messages._items = messages._items[:30]
    if change == "non_json":
        messages[0]["metadata"]["nested"] = (0,)
    if change == "legacy":
        messages.metadata["runtime"]["context_scopes"] = (
            ContextScopeController.durable_state(messages)
        )
    state = messages._to_state()
    assert "prefix_sha256_v1" not in _root(state)
    restored = ChatMessages()
    restored._hydrate_state(state)
    ContextScopeController.restore(restored).close(restored, summary="complete")
    assert len(restored) == 131
    assert type(restored[0]["metadata"]["nested"][0]) is int
    assert restored[129]["content"] == "original 129"
    assert restored[130]["content"] == "complete"


@pytest.mark.parametrize("tamper", ["edit", "truncate", "digest", "length"])
def test_bad_prefix_is_rejected_before_publishing(tamper):
    state = _opened()._to_state()
    if tamper == "edit":
        state["items"][64]["content"] = "different"
    elif tamper == "truncate":
        del state["items"][3:]
    elif tamper == "digest":
        _root(state)["prefix_sha256_v1"] = "0" * 64
    else:
        _root(state)["items_count"] = -1
    target = ChatMessages(thread_id="kept")
    target.add_user("before")
    before = target._to_state()
    with pytest.raises(ValueError, match="Context parent prefix"):
        target._hydrate_state(state)
    assert target._to_state() == before


def test_nested_returns_keep_independent_parents_across_restores():
    ctl = ContextScopeController()
    messages = _opened()
    messages[0]["metadata"]["nested"].append(1)
    ctl.open(messages, "inner")
    state = messages._to_state()
    branches = state["metadata"]["runtime"]["context_scopes"]["branches"]
    assert "items_pages" in branches["root"]
    assert "prefix_sha256_v1" in branches["work"]
    restored = ChatMessages()
    restored._hydrate_state(state)
    ctl.close(restored, "inner", summary="inner result")
    assert restored[0]["metadata"]["nested"] == [0, 1]
    ctl.close(restored, "work", summary="returned")
    assert restored[0]["metadata"]["nested"] == [0]
    assert "inner result" not in str(restored._to_state())


def test_non_json_parent_uses_detached_list():
    messages = ChatMessages()
    messages.add_user("before")
    messages[0]["metadata"] = {"nested": ([1],)}
    ctl = ContextScopeController()
    ctl.open(messages, "work")
    messages[0]["metadata"]["nested"][0].append(2)
    assert "items" in _root(messages._to_state())
    ctl.close(messages)
    assert messages[0]["metadata"]["nested"] == ([1],)


def test_native_close_projection_drops_provider_metadata_and_rejects_wrong_output():
    from types import SimpleNamespace

    from msgflux.nn import Agent

    outcome = SimpleNamespace(intent_id="close", tool_name="close_context_scope")
    call = {
        "type": "function_call",
        "name": outcome.tool_name,
        "arguments": "{}",
        "call_id": "close",
        "provider_state": {"reasoning": "private"},
    }
    output = {
        "type": "function_call_output",
        "output": "ok",
        "call_id": "close",
        "metadata": {"secret": "private"},
    }
    exchange = Agent._scope_close_exchange([call, output], outcome)
    assert "private" not in str(exchange)
    assert [item["call_id"] for item in exchange] == ["close", "close"]
    with pytest.raises(ValueError, match="matching tool call"):
        Agent._scope_close_exchange([call, {**output, "call_id": "different"}], outcome)
