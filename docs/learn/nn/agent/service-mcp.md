# MCP Servers On AgentService

An `AgentService` can own a shared `MCPRegistry` so authenticated clients can
inspect configured MCP servers, connect or disconnect them, and read the tools
each server exposes. The registry owns one `MCPClient` per server; HTTP routes
borrow clients through `registry.lease(...)` for a single request instead of
starting another connection. Configuration mutations (`add` and `remove`) are
disabled by default and require an explicit trusted-host opt-in.

## HTTP Routes And Client

The native service client exposes the registry contract through authenticated
JSON routes:

| Client method | Route | Result |
| --- | --- | --- |
| `mcp_servers()` / `list_mcp_servers()` | `GET /v1/mcp/servers` | Sanitized records with `name`, `scope`, `startup`, `transport`, `status`, and `tool_count`. |
| `mcp_server(name)` | `GET /v1/mcp/servers/{name}` | One sanitized status record, or `404`. |
| `mcp_server_tools(name, workspace_id=..., thread_id=...)` | `GET /v1/mcp/servers/{name}/tools` | Tool metadata from a short-lived registry lease. |
| `connect_mcp_server(name)` | `POST /v1/mcp/servers/{name}/connect` | Connects the configured server; returns `None`. |
| `disconnect_mcp_server(name)` | `POST /v1/mcp/servers/{name}/disconnect` | Disconnects the server; returns `None`. |
| `add_mcp_server(config)` | `POST /v1/mcp/servers` | Adds a server when admin is enabled; returns `None`. |
| `remove_mcp_server(name)` | `DELETE /v1/mcp/servers/{name}` | Removes a server when admin is enabled; returns `None`. |

All routes keep the normal `Authorization: Bearer <token>` requirement.
Configuration mutations return `403` when the host has not enabled MCP administration, and
all responses omit server commands, arguments, URLs, headers, and environment
variables. The routes require the host to attach `service.mcp_registry`; when
it is absent they return `503 mcp_unavailable`.

```python
import asyncio

from msgflux.runtime.service.http.client import AgentServiceClient


async def show_servers(base_url: str, token: str):
    client = AgentServiceClient(base_url, token=token)
    try:
        for server in await client.mcp_servers():
            print(server["name"], server["status"], server["tool_count"])
        tools = await client.mcp_server_tools("filesystem")
        print([tool["name"] for tool in tools])
    finally:
        await client.aclose()


# The client carries the service bearer token and closes its HTTP pool.
# mcp_server_tools leases the configured server, reads tool metadata, and
# releases the lease before returning.
asyncio.run(show_servers("http://127.0.0.1:8765", "replace-with-token"))
```

## Enable Trusted Administration

Adding a stdio server stores a command that the service can launch, so
`add`/`remove` are not exposed by default. Enable them only in a trusted host
application that owns the service configuration:

```python
from msgflux.runtime.service.http import create_service_app


# Pass the registry already wired onto the service and explicitly enable admin.
app = create_service_app(
    service,
    token="replace-with-token",
    mcp_admin=True,
)
```

For the local manifest runner, opt in with the top-level setting below. It is
still served only on the authenticated local daemon, and the default remains
disabled when omitted.

```toml
[mcp]
admin = true
```

## CLI

The `msgflux mcp` commands talk to the running local `AgentService` recorded in
the runtime directory. They do not start a daemon, print the service token, or
accept remote URLs, keeping command-launching operations on the trusted local
host.

```bash
# Add a trusted stdio server (requires admin enabled on the daemon).
msgflux mcp add filesystem --transport stdio \
  --command npx --arg=-y --arg @modelcontextprotocol/server-filesystem --arg /tmp

# Add an HTTP server (requires admin enabled on the daemon).
msgflux mcp add docs --transport http --base-url https://mcp.example.test/mcp

# Inspect sanitized state and tool metadata.
msgflux mcp list
msgflux mcp status filesystem
msgflux mcp tools filesystem --workspace-id my-workspace --thread-id thread-1

# Manage the configured connection lifecycle.
msgflux mcp connect filesystem
msgflux mcp disconnect filesystem
msgflux mcp remove filesystem
```

`add` accepts `--transport stdio|http`, `--scope service|workspace|thread`,
`--startup lazy|eager|disabled`, and the transport-specific options
`--command`/`--arg`/`--args` or `--base-url`. Every command accepts
`--runtime-dir PATH` and `--json`; JSON output is machine-readable and contains
only sanitized server or tool metadata. `add` and `remove` fail with a
permission error when `[mcp] admin` is not enabled, while list, status, connect,
disconnect, and tools work with the normal authenticated service.
