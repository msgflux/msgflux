# Managed MCP Servers

`AgentService` can own shared MCP connections while Agents borrow them through
`MCPServerRef`. A reference keeps the Agent's own tool filtering, tool
configuration, permissions, hooks, and lifecycle, but reuses the registry's
connected `MCPClient` and discovered catalog.

Use plain `mcp_servers=[...]` configurations for standalone Agents. Use
`MCPServerRef` when the server is registered on `service.mcp_registry`.

## Register a server on the service

The host registers servers once on the service registry. Scope controls who may
share the connection:

| Scope | Sharing |
|---|---|
| `service` | One connection is shared by every workspace and thread. |
| `workspace` | Connections are isolated by workspace identity. |
| `thread` | Every thread gets an isolated connection. |

```python
from msgflux.runtime.service import AgentService, SQLiteServiceStore


async def configure_service():
    service = AgentService(store=SQLiteServiceStore())
    await service.mcp_registry.add({
        "name": "github",
        "transport": "http",
        "base_url": "https://example.com/mcp",
        "scope": "service",
        "startup": "lazy",
    })
    return service
```

This example registers an HTTP MCP server with service scope. `startup="lazy"`
defers the connection until the first Agent leases the server; use `"eager"` to
connect during service startup or `"disabled"` to keep the configuration
inactive. Sensitive connection fields such as headers are not returned by
`service.mcp_registry.list()`.

## Reference the server from an Agent

Use `MCPServerRef` in the Agent's `mcp_servers` list. The reference name becomes
the tool namespace, so the `github__get_issue` tool is available to the model.

```python
import msgflux.nn as nn
from msgflux import MCPServerRef


class IssueAgent(nn.Agent):
    model = "openai/gpt-4.1-mini"
    mcp_servers = [
        MCPServerRef(
            "github",
            include_tools=["get_issue", "list_issues"],
            tool_config={
                "get_issue": {"display_name": "Read GitHub Issue"},
            },
        )
    ]
```

This example creates an Agent that borrows the service-managed `github` server
and exposes only the two listed tools. `exclude_tools` hides tools instead of
selecting an allowlist. `tool_config` applies only to this Agent's `MCPTool`
wrappers; it does not mutate the shared client or another Agent's tools.

## Construction and borrowing lifecycle

A managed reference is resolved while the service constructs its session:

1. `AgentService` exposes its MCP registry context around the per-thread
   session factory.
2. The Agent records its `MCPServerRef` entries without creating an MCP client.
3. After the factory returns, the service leases each referenced server with the
   thread and workspace identity.
4. The Agent creates its own `MCPTool` wrappers from the leased catalog on the
   canonical `ToolLibrary` path.

The Agent borrows the shared client. Closing or evicting the session releases
the lease; the registry decides whether the underlying connection can close.
The Agent never disconnects a borrowed client or creates a duplicate client.

```python
from msgflux.nn import Agent, MCPServerRef
from msgflux.runtime.service import AgentService, AgentSession


def build_session(thread):
    agent = Agent(
        name="resources",
        model="openai/gpt-4.1-mini",
        mcp_servers=[MCPServerRef("docs")],
    )
    return AgentSession(agent)


async def use_managed_agent(service: AgentService):
    service.register("resources", build_session)
    await service.mcp_registry.add({
        "name": "docs",
        "transport": "stdio",
        "command": "uv",
        "args": ["run", "my_mcp_server.py"],
        "scope": "workspace",
        "startup": "lazy",
    })
    thread = await service.open_thread("resources")
    receipt = await service.prompt(thread.thread_id, "Search the docs")
    await service.wait(thread.thread_id, receipt.request_id)
```

This example registers a workspace-scoped stdio server and a factory that
references it by name. Each workspace receives its own lease, while sessions in
the same workspace can share the registry connection. Releasing an idle session
does not delete the logical thread or its checkpoints.

### Failure and cleanup behavior

- Referencing a managed server outside an `AgentService` MCP context raises a
  `RuntimeError` during Agent construction; use a plain config when standalone.
- If leasing a later reference fails, tools added for earlier references are
  removed and their leases are released before the error propagates.
- Session initialization failure still runs the session's close callback, which
  releases any leases that were bound.
- Removing the `mcp_servers_refs` extension or clearing its `ToolLibrary` removes
  that Agent's wrappers and releases its leases without closing shared clients.

## Event-loop affinity and tools

Borrowed clients are bound to the service's event loop. Tool calls made from the
service loop await the shared client directly. Calls made from a different
thread or event loop are proxied onto the service loop with
`run_coroutine_threadsafe`, so the service loop is never blocked by a synchronous
wait from another loop.

```python
async def call_managed_tool(service, thread_id):
    async with service.acquire_session(thread_id) as lease:
        library = lease.session.agent.tool_library
        result = await library.library["docs__search"].aforward(query="mcp")
        print(result)
```

This example pins a live session, invokes a managed MCP tool asynchronously,
and releases the session lease when the block exits. The `MCPTool` wrapper still
runs the Agent's permissions, retries, telemetry, and result extraction before
delegating to the borrowed client.
