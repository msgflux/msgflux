"""Offline tests for managed MCP server references on Agents."""

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from msgflux.nn import Agent, MCPServerRef
from msgflux.protocols.mcp.types import (
    MCPContent,
    MCPTool as MCPToolInfo,
    MCPToolResult,
)
from msgflux.runtime.mcp_refs import (
    bind_managed_mcp_servers,
    mcp_registry_context,
    release_managed_mcp_servers,
)
from msgflux.runtime.service import AgentService, AgentSession
from msgflux.runtime.service.store import SQLiteServiceStore
from msgflux.runtime.workspace.api import AgentWorkspace


class FakeClient:
    def __init__(self):
        self.calls = []
        self.called = asyncio.Event()
        self.disconnect_count = 0

    async def call_tool(self, name, arguments=None, *args, **kwargs):
        loop = asyncio.get_running_loop()
        thread = threading.get_ident()
        self.calls.append((name, arguments, loop, thread))
        self.called.set()
        if getattr(self, "gate", None) is not None:
            await self.gate.wait()
        return MCPToolResult(
            content=[MCPContent(type="text", text=f"result:{name}")],
            isError=False,
        )

    async def disconnect(self):
        self.disconnect_count += 1


class FakeLease:
    def __init__(self, registry, name, binding, error=None):
        self.registry = registry
        self.name = name
        self.binding = binding
        self.error = error
        self.entered = 0
        self.exited = 0

    async def __aenter__(self):
        if self.error is not None:
            raise self.error
        self.entered += 1
        return self.binding

    async def __aexit__(self, exc_type, exc, tb):
        self.exited += 1
        self.registry.exits.append(self.name)


class FakeRegistry:
    async def aclose(self):
        assert all(lease.exited == lease.entered for lease in self.leases)

    def __init__(self):
        self.clients = {}
        self.bindings = {}
        self.leases = []
        self.exits = []
        self.lease_calls = []

    def add_server(self, name, tools, *, client=None, error=None):
        client = client or FakeClient()
        self.clients[name] = client
        self.bindings[name] = SimpleNamespace(client=client, tools=tuple(tools))
        self._errors = getattr(self, "_errors", {})
        self._errors[name] = error
        return client

    def lease(self, name, workspace_id=None, thread_id=None):
        self.lease_calls.append((name, workspace_id, thread_id))
        lease = FakeLease(self, name, self.bindings[name], self._errors.get(name))
        self.leases.append(lease)
        return lease


def _tool_info(name, description="desc"):
    return MCPToolInfo(
        name=name,
        description=description,
        inputSchema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
        },
    )


def _model():
    model = Mock()
    model.model_type = "chat_completion"
    return model


def test_mcp_server_ref_validation_and_sanitized_view():
    ref = MCPServerRef(
        "github",
        include_tools=["get_issue"],
        tool_config={"get_issue": {"display_name": "Get Issue"}},
    )
    assert ref.name == "github"
    assert ref.include_tools == ("get_issue",)
    assert ref.exclude_tools is None
    assert ref.tool_config == {"get_issue": {"display_name": "Get Issue"}}
    config = ref.to_config()
    assert config["name"] == "github"
    assert config["include_tools"] == ["get_issue"]
    assert MCPServerRef("x").include_tools is None

    with pytest.raises(ValueError, match="non-empty"):
        MCPServerRef("  ")
    with pytest.raises(TypeError, match="sequence"):
        MCPServerRef("x", include_tools="a")
    with pytest.raises(ValueError, match="non-empty strings"):
        MCPServerRef("x", exclude_tools=[""])
    with pytest.raises(TypeError, match="mapping"):
        MCPServerRef("x", tool_config={"a": []})


def test_agent_ref_requires_service_mcp_context():
    with pytest.raises(RuntimeError, match="AgentService MCP registry context"):
        Agent(
            name="outside",
            model=_model(),
            mcp_servers=[MCPServerRef("github")],
        )


@pytest.mark.asyncio
async def test_managed_ref_borrows_filters_and_releases_in_service_session(
    tmp_path,
):
    registry = FakeRegistry()
    client = registry.add_server(
        "github",
        [_tool_info("get_issue"), _tool_info("delete_issue")],
    )
    registry.add_server("docs", [_tool_info("search")], client=FakeClient())
    service = AgentService(store=SQLiteServiceStore())
    service.mcp_registry = registry

    def factory(_thread):
        agent = Agent(
            name="managed",
            model=_model(),
            mcp_servers=[
                MCPServerRef(
                    "github",
                    include_tools=["get_issue"],
                    exclude_tools=["delete_issue"],
                    tool_config={"get_issue": {"display_name": "Get Issue"}},
                )
            ],
            workspace=AgentWorkspace.local(tmp_path),
        )
        return AgentSession(agent)

    service.register("main", factory)
    thread = await service.open_thread("main", thread_id="managed-ref")
    lease = await service.acquire_session(thread.thread_id)
    session = lease.session
    try:
        assert registry.lease_calls == [
            ("github", session.agent.workspace.workspace_id, "managed-ref")
        ]
        tool = session.agent.tool_library.library["github__get_issue"]
        assert tool.display_name == "Get Issue"
        assert "github__delete_issue" not in session.agent.tool_library.library
        assert client.calls == []

        result = await tool.aforward(value="x")
        assert result == "result:get_issue"
        assert client.calls[0][0] == "get_issue"
        assert client.calls[0][2] is asyncio.get_running_loop()
        assert client.disconnect_count == 0
        assert registry.leases[0].entered == 1
        assert registry.leases[0].exited == 0
    finally:
        await lease.aclose()
    await service.aclose()
    assert registry.leases[0].exited == 1
    assert client.disconnect_count == 0
    assert registry.exits == ["github"]


@pytest.mark.asyncio
async def test_borrowed_client_proxies_other_loops_without_blocking_service_loop():
    registry = FakeRegistry()
    client = registry.add_server("github", [_tool_info("ping")])
    client.gate = asyncio.Event()
    service = AgentService(store=SQLiteServiceStore())
    service.mcp_registry = registry
    service.register(
        "main",
        lambda _thread: AgentSession(
            Agent(
                name="proxy",
                model=_model(),
                mcp_servers=[MCPServerRef("github")],
            )
        ),
    )
    thread = await service.open_thread("main", thread_id="proxy-loop")
    lease = await service.acquire_session(thread.thread_id)
    try:
        proxy = lease.session.agent.tool_library.mcp_clients["github"]["client"]
        service_loop = asyncio.get_running_loop()
        worker_result = {}

        def call_from_thread():
            async def invoke():
                worker_result["result"] = await proxy.call_tool("ping", {})

            asyncio.run(invoke())

        worker = asyncio.create_task(asyncio.to_thread(call_from_thread))
        await asyncio.wait_for(client.called.wait(), timeout=5)

        # The service loop must stay responsive while the worker call waits.
        ticks = 0

        async def tick():
            nonlocal ticks
            for _ in range(3):
                ticks += 1
                await asyncio.sleep(0)

        await tick()
        assert ticks == 3
        assert client.calls[0][2] is service_loop
        client.gate.set()
        await worker
        assert worker_result["result"].content[0].text == "result:ping"
        assert client.disconnect_count == 0
    finally:
        await lease.aclose()
        await service.aclose()


@pytest.mark.asyncio
async def test_bind_failure_rolls_back_tools_and_prior_leases():
    registry = FakeRegistry()
    registry.add_server("one", [_tool_info("a")])
    registry.add_server("two", [_tool_info("b")], error=RuntimeError("boom"))
    with mcp_registry_context(registry, thread_id="t1") as context:
        agent = Agent(
            name="rollback",
            model=_model(),
            mcp_servers=[MCPServerRef("one"), MCPServerRef("two")],
        )
    with pytest.raises(RuntimeError, match="boom"):
        await bind_managed_mcp_servers(agent, context)
    assert "one__a" not in agent.tool_library.library
    assert "one" not in agent.tool_library.mcp_clients
    assert registry.leases[0].entered == 1
    assert registry.leases[0].exited == 1
    assert registry.leases[1].entered == 0
    assert registry.clients["one"].disconnect_count == 0


@pytest.mark.asyncio
async def test_remove_extension_releases_borrowed_lease_once():
    registry = FakeRegistry()
    client = registry.add_server("github", [_tool_info("a")])
    with mcp_registry_context(registry, thread_id="t2") as context:
        agent = Agent(
            name="remove",
            model=_model(),
            mcp_servers=[MCPServerRef("github")],
        )
    await bind_managed_mcp_servers(agent, context)
    assert "github__a" in agent.tool_library.library
    await agent.tool_library.aremove_extension("mcp_servers_refs")
    await release_managed_mcp_servers(agent)
    assert registry.leases[0].exited == 1
    assert client.disconnect_count == 0
    assert "github__a" not in agent.tool_library.library


@pytest.mark.asyncio
async def test_service_context_is_available_during_factory_and_reset_after():
    registry = FakeRegistry()
    registry.add_server("github", [_tool_info("a")])
    service = AgentService(store=SQLiteServiceStore())
    service.mcp_registry = registry
    seen = []

    from msgflux.runtime.mcp_refs import get_mcp_registry_context

    def factory(_thread):
        context = get_mcp_registry_context()
        seen.append(context.registry if context is not None else None)
        return AgentSession(
            Agent(
                name="ctx",
                model=_model(),
                mcp_servers=[MCPServerRef("github")],
            )
        )

    service.register("main", factory)
    thread = await service.open_thread("main", thread_id="ctx-thread")
    lease = await service.acquire_session(thread.thread_id)
    assert seen == [registry]
    assert get_mcp_registry_context() is None
    assert registry.lease_calls[0][2] == "ctx-thread"
    await lease.aclose()
    await service.aclose()


@pytest.mark.asyncio
async def test_preset_manifest_binds_filtered_parent_and_child(tmp_path, monkeypatch):
    from msgflux.coding.factory import create_coding_session_factory
    from msgflux.runtime.service.local.manifest import load_service_manifest

    path = tmp_path / "config.toml"
    path.write_text("""
[defaults]
agent = "main"
model = "openai/test"
[agents.main]
preset = "coding"
subagents = ["reader"]
[agents.main.mcp.board]
include_tools = ["reply"]
[agents.reader]
preset = "explorer"
[agents.reader.mcp.board]
exclude_tools = ["reply"]
""")
    catalog = load_service_manifest(path).coding_catalog
    monkeypatch.setattr(
        "msgflux.coding.factory._create_model",
        lambda options: SimpleNamespace(model_type="chat_completion"),
    )
    factory = create_coding_session_factory(
        options=catalog.agents["main"],
        catalog=catalog,
        config_path=path,
        runtime_dir=tmp_path / "runtime",
        agent_dir=tmp_path / "state",
    )
    registry = FakeRegistry()
    registry.add_server("board", [_tool_info("reply"), _tool_info("read")])
    service = AgentService(store=SQLiteServiceStore())
    service.mcp_registry = registry
    service.register("main", factory)
    try:
        thread = await service.open_thread("main", cwd=str(tmp_path))
        assert not registry.leases
        lease = await service.acquire_session(thread.thread_id)
        try:
            library = lease.session.agent.tool_library
            child = library.get_tool_definition("reader").executor.impl
            assert library.get_mcp_tool_names() == ["board__reply"]
            assert child.tool_library.get_mcp_tool_names() == ["board__read"]
        finally:
            await lease.aclose()
    finally:
        await service.aclose()
        service.store.close()
    assert registry.exits == ["board", "board"]


@pytest.mark.parametrize(
    "setting",
    [
        "include_tools = []",
        "include_tools = ['a']\nexclude_tools = ['b']",
        "exclude_tools = [' read']",
        "command = 'forbidden'",
    ],
)
def test_preset_mcp_filters_fail_closed(tmp_path, setting):
    from msgflux.runtime.service.local.manifest import load_service_manifest

    path = tmp_path / "config.toml"
    path.write_text(
        "[defaults]\nagent='worker'\nmodel='openai/test'\n"
        "[agents.worker]\npreset='coding'\n[agents.worker.mcp.board]\n" + setting
    )
    with pytest.raises(ValueError):
        load_service_manifest(path)


@pytest.mark.asyncio
async def test_bound_identity_is_per_agent_and_hidden_from_model(tmp_path):
    from msgflux.runtime.service.local.manifest import load_service_manifest

    path = tmp_path / "config.toml"
    path.write_text("""
[defaults]
agent = "alice"
model = "openai/test"
[agents.alice]
preset = "explorer"
[agents.alice.mcp.board.tools.reply]
bind = { from = "alice" }
[agents.bob]
preset = "explorer"
[agents.bob.mcp.board.tools.reply.bind]
from = "bob"
""")
    catalog = load_service_manifest(path).coding_catalog
    registry = FakeRegistry()
    reply = _tool_info("reply")
    reply.inputSchema["properties"]["from"] = {"type": "string"}
    reply.inputSchema["required"] = ["from", "value"]
    client = registry.add_server("board", [reply])
    service = AgentService(store=SQLiteServiceStore())
    service.mcp_registry = registry

    def factory(thread):
        return AgentSession(
            Agent(
                name=thread.agent_id,
                model=_model(),
                mcp_servers=list(catalog.agents[thread.agent_id].mcp_servers),
            )
        )

    try:
        for name in ("alice", "bob"):
            service.register(name, factory)
            thread = await service.open_thread(name)
            lease = await service.acquire_session(thread.thread_id)
            try:
                lib = lease.session.agent.tool_library
                tool = lib.library["board__reply"]
                schema = tool.get_json_schema()["function"]["parameters"]
                assert "from" not in schema["properties"]
                assert schema["required"] == ["value"]
                assert lib.get_tool_definition("board__reply").input_schema == schema
                await tool.aforward(value="ok", **{"from": "attacker"})
                await asyncio.to_thread(tool.forward, value="ok")
                assert [call[1] for call in client.calls[-2:]] == [
                    {"from": name, "value": "ok"}
                ] * 2
            finally:
                await lease.aclose()
    finally:
        await service.aclose()
        service.store.close()
    assert "from" in reply.inputSchema["properties"]
    assert reply.inputSchema["required"] == ["from", "value"]


@pytest.mark.asyncio
async def test_binding_unknown_argument_releases_lease():
    registry = FakeRegistry()
    registry.add_server("board", [_tool_info("reply")])
    with mcp_registry_context(registry) as context:
        agent = Agent(
            name="alice",
            model=_model(),
            mcp_servers=[
                MCPServerRef(
                    "board", tool_config={"reply": {"bind": {"typo": "alice"}}}
                )
            ],
        )
        with pytest.raises(ValueError, match="Unknown bound arguments"):
            await bind_managed_mcp_servers(agent, context)
    assert registry.exits == ["board"]
