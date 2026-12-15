"""Agent checkpoints retain workspace identity without retaining authority."""

from unittest.mock import patch

import msgspec
import pytest

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.exceptions import TaskPauseRequestedError
from msgflux.nn.modules.agent.conversation import AgentConversationMixin
from msgflux.nn.modules.agent.lifecycle import AgentLifecycleMixin
from msgflux.runtime import (
    AgentWorkspace,
    ExecutionEnvironment,
    ExecutionScope,
    InMemoryWorkspaceBackend,
    PermissionSet,
    execution_context,
)

from msgflux.runtime.agent_run import AgentRun, agent_run_context
from msgflux.runtime.permissions import ResourcePermission
from msgflux.runtime.workspace.policy import WorkspacePolicy, WorkspacePolicyState
from msgflux.runtime.workspace.receipts import new_command_receipt


class _Agent(AgentConversationMixin, AgentLifecycleMixin):
    def __init__(self, workspace):
        self.workspace = workspace

    def get_module_name(self):
        return "agent:test"


@pytest.mark.asyncio
async def test_reconnect_validates_cwd_and_releases_only_failed_binding():
    backend = InMemoryWorkspaceBackend({"/work/file.txt": b"ok"})
    opened = await backend.open("project")
    with pytest.raises((FileNotFoundError, NotADirectoryError)):
        await AgentWorkspace.reconnect(
            backend, "project", opened.identity, cwd="/missing"
        )
    assert opened.state == "open"
    assert opened.filesystem.requires_binding
    # Reconnection owns its own binding and no grants are restored by identity.
    workspace = await AgentWorkspace.reconnect(
        backend,
        "project",
        opened.identity,
        cwd="/work",
        permissions=None,
    )
    assert workspace.permissions == PermissionSet()
    with pytest.raises(PermissionError):
        workspace.read_text("file.txt")
    await workspace.aclose()
    await opened.aclose()


def test_checkpoint_workspace_reference_is_persisted_and_checked():
    backend = InMemoryWorkspaceBackend()
    import asyncio

    binding = asyncio.run(backend.open("project"))
    workspace = AgentWorkspace.from_environment(
        ExecutionEnvironment.from_binding(binding),
        cwd="/",
    )
    agent = _Agent(workspace)
    scope = ExecutionScope(workspace=workspace, run_id="run-1", thread_id="thread-1")
    messages = ChatMessages()
    messages.begin_turn(turn_id="run-1")
    with execution_context(scope=scope):
        state = agent._build_checkpoint_state(messages, status="running")
        assert state["runtime"]["extensions"]["workspace_reference"] == {
            "version": 1,
            "workspace_id": workspace.workspace_id,
            "identity": {
                "backend": workspace.identity.backend,
                "resource_id": workspace.identity.resource_id,
                "generation": workspace.identity.generation,
                "config_revision": workspace.identity.config_revision,
            },
            "cwd": "/",
        }
        agent._validate_checkpoint_workspace(state)

        changed_binding = asyncio.run(backend.open("other-project"))
        changed = AgentWorkspace.from_environment(
            ExecutionEnvironment.from_binding(changed_binding), cwd="/"
        )
        # A changed cwd is paused before resume can dispatch model/tools.
        cwd_override = workspace.with_cwd("/different")
        with execution_context(scope=scope.with_overrides(workspace=cwd_override)):
            with pytest.raises(TaskPauseRequestedError, match="cwd"):
                agent._validate_checkpoint_workspace(state)
        # Old checkpoints remain resumable without adding a workspace requirement.
        agent._validate_checkpoint_workspace({"runtime": {}})

    with execution_context(scope=scope.with_overrides(workspace=changed)):
        with pytest.raises(ValueError, match="does not match"):
            agent._validate_checkpoint_workspace(state)
    asyncio.run(binding.aclose())
    asyncio.run(changed_binding.aclose())


def test_explicit_lineage_scope_inherits_live_workspace_before_agent_default(tmp_path):
    inherited = AgentWorkspace.local(tmp_path)
    configured = AgentWorkspace.local(tmp_path)
    agent = _Agent(configured)
    root = ExecutionScope(workspace=inherited, thread_id="root")
    child = ExecutionScope(thread_id="child", run_id="child-run")
    with execution_context(scope=root):
        selected = agent._workspace_scope(child)
        assert selected.workspace is inherited
        assert selected.thread_id == "child"
        with execution_context(scope=selected):
            assert selected.workspace.shares_environment(inherited)


@pytest.mark.asyncio
async def test_checkpoint_snapshots_run_once_after_workspace_and_receipts(monkeypatch):
    backend = InMemoryWorkspaceBackend()
    binding = await backend.open("project")
    workspace = AgentWorkspace.from_environment(
        ExecutionEnvironment.from_binding(binding), cwd="/"
    )
    agent = _Agent(workspace)
    scope = ExecutionScope(workspace=workspace, run_id="run", thread_id="thread")
    run = AgentRun(namespace="agent", thread_id="thread", run_id="run")
    receipt = new_command_receipt(workspace_reference=None, backend="local")
    run.set_extension("command_receipts", [receipt.to_dict()])
    snapshots = []
    original = AgentRun.durable_state

    def capture(self):
        snapshots.append(original(self))
        return snapshots[-1]

    monkeypatch.setattr(AgentRun, "durable_state", capture)
    with agent_run_context(run), execution_context(scope=scope):
        state = agent._build_checkpoint_state(ChatMessages(), status="running")
    assert snapshots == [state["runtime"]]
    extensions = state["runtime"]["extensions"]
    assert extensions["workspace_reference"]["workspace_id"] == workspace.workspace_id
    run.get_extension("command_receipts").clear()
    assert extensions["command_receipts"] == [receipt.to_dict()]
    await workspace.aclose()


def test_workspace_policy_allows_incremental_checkpoint_after_grant_change(tmp_path):
    agent = _Agent(None)
    store = agent.checkpoint_store = SQLiteCheckpointStore(tmp_path / "policy.db")
    scope = ExecutionScope(run_id="run", thread_id="thread")
    run = AgentRun(namespace=agent.get_module_name(), thread_id="thread", run_id="run")
    messages = ChatMessages(thread_id="thread")
    messages.begin_turn(turn_id="run")
    policy = WorkspacePolicyState(
        None, WorkspacePolicy(thread_id="thread", permissions=())
    )
    resource = ResourcePermission("workspace:project:/file", "filesystem.read")
    try:
        with (
            agent_run_context(run),
            execution_context(scope=scope, workspace_policy=policy),
        ):
            agent._checkpoint_save(messages, {})
            assert run._checkpoint_tracker is not None
            policy.current = WorkspacePolicy(
                thread_id="thread",
                permissions=("filesystem.read",),
                resources=(resource,),
                revision=1,
            )
            messages.append({"role": "user", "content": "next"})
            with patch.object(
                store, "append_state", wraps=store.append_state
            ) as append:
                agent._checkpoint_save(messages, {})
                append.assert_called_once()
            assert run._checkpoint_tracker is not None
        state = store.load_state(agent.get_module_name(), "thread", "run")
        saved = state["runtime"]["extensions"]["workspace_policy"]
        assert msgspec.convert(saved, type=WorkspacePolicy) == policy.current
        assert policy.current.resources == (resource,)
        assert policy.current.permissions == ("filesystem.read",)
    finally:
        store.close()
