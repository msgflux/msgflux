# MCP

The `mcp_servers` configuration is implemented by `MCPServersExtension`, which
owns connection setup, discovered `MCPTool` proxies, and cleanup. Direct
configuration remains the convenient Agent API; use a
[`ToolLibraryExtension`](tool-library-extensions.md) when composing a library
outside an Agent.

The **Model Context Protocol (MCP)** allows agents to connect to external tool servers. MCP servers expose tools that can be called by the agent, enabling integration with filesystems, databases, APIs, and other services.

The client supports MCP `2026-07-28` over stdio and Streamable HTTP. It probes
`server/discover` when connecting and falls back to the legacy initialization
flow for older servers. In the modern revision, every request carries protocol
metadata; HTTP requests also include the required MCP headers. The client
collects paginated tool, resource, and prompt lists and follows server cache
freshness hints.

Configure MCP servers using the `mcp_servers` attribute:

???+ example

    === "Stdio Transport"

        Connect to an MCP server via standard I/O:

        ```python
        # pip install msgflux
        import msgflux as mf
        import msgflux.nn as nn

        # mf.set_envs(OPENAI_API_KEY="...")

        class FileAgent(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            mcp_servers = [{
                "name": "filesystem",
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
            }]
            config = {"verbose": True}

        agent = FileAgent()
        response = agent("List all files in the current directory")
        ```

    === "HTTP Transport"

        Connect to an MCP server via HTTP:

        ```python
        # pip install msgflux
        import msgflux as mf
        import msgflux.nn as nn

        # mf.set_envs(OPENAI_API_KEY="...")

        class APIAgent(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            mcp_servers = [{
                "name": "api",
                "transport": "http",
                "base_url": "http://localhost:8000",
                "headers": {"Authorization": "Bearer token"}
            }]

        agent = APIAgent()
        ```

    === "With Tool Configuration"

        Apply `tool_config` options to MCP tools:

        ```python
        # pip install msgflux
        import msgflux as mf
        import msgflux.nn as nn

        # mf.set_envs(OPENAI_API_KEY="...")

        class ConfiguredAgent(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            mcp_servers = [{
                "name": "filesystem",
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
                "include_tools": ["read_file", "write_file"],
                "tool_config": {
                    "read_file": {"runtime_inputs": ["vars"]}
                }
            }]

        agent = ConfiguredAgent()
        ```

    === "Build Your Own (FastMCP)"

        Build a Python MCP server with [FastMCP](https://github.com/jlowin/fastmcp) and
        connect it to an Agent — no Node.js required.

        **1. Create the server** (`my_server.py`):

        ```python
        # /// script
        # requires-python = ">=3.11"
        # dependencies = ["fastmcp"]
        # ///
        """MCP server — launch with: uv run my_server.py"""
        from fastmcp import FastMCP

        mcp = FastMCP("my-server")

        @mcp.tool()
        def add(a: int, b: int) -> int:
            """Add two numbers together."""
            return a + b

        @mcp.tool()
        def get_weather(city: str) -> str:
            """Return the current weather for a city."""
            # replace with a real API call
            return f"It's sunny in {city}, 24°C"

        if __name__ == "__main__":
            mcp.run()
        ```

        The `# /// script` block is [uv inline script metadata](https://docs.astral.sh/uv/guides/scripts/).
        `uv run my_server.py` installs `fastmcp` automatically in an isolated environment —
        no `pip install` or `pyproject.toml` changes needed.

        **2. Connect via Agent** (`main.py`):

        ```python
        # pip install msgflux
        import msgflux as mf
        import msgflux.nn as nn

        # mf.set_envs(OPENAI_API_KEY="...")

        class MyAgent(nn.Agent):
            model = mf.Model.chat_completion("openai/gpt-4.1-mini")
            system_prompt = "You are a helpful assistant."
            mcp_servers = [{
                "name": "my",
                "transport": "stdio",
                "command": "uv",
                "args": ["run", "my_server.py"],
            }]

        agent = MyAgent()
        response = agent("What is 3 + 4? Also, what's the weather in São Paulo?")
        print(response)
        # The agent has access to my__add and my__get_weather.
        ```

        !!! tip "Tool namespacing"
            Tools are prefixed with the server `name`: `my__add`, `my__get_weather`.
            Use `include_tools` / `exclude_tools` to control which tools are exposed.

**Server Configuration Options:**

| Option | Description |
|--------|-------------|
| `name` | Namespace for tools from this server |
| `transport` | `"stdio"` or `"http"` |
| `command` | Command to start the server (stdio only) |
| `args` | Command arguments (stdio only) |
| `cwd` | Working directory (stdio only) |
| `env` | Environment variables (stdio only) |
| `base_url` | Server URL (http only) |
| `headers` | Additional HTTP headers (http only) |
| `auth` | Authentication provider — `BearerTokenAuth`, `APIKeyAuth`, etc. (http only) |
| `include_tools` | Allowlist of tools to expose |
| `exclude_tools` | Blocklist of tools to hide |
| `tool_config` | Per-tool configuration options such as `display_name`, `usage_guidance`, retry, and injection behavior |

## Using the MCP client directly

Use `MCPClient` when the application needs the full MCP response instead of an
Agent tool's text result:

```python
import asyncio

from msgflux.protocols.mcp import MCPClient


async def main():
    async with MCPClient.from_http("http://127.0.0.1:8000/mcp") as client:
        print(client.protocol_version)
        tools = await client.list_tools()
        print([tool.name for tool in tools])
        result = await client.call_tool("add", {"a": 3, "b": 4})
        print(result.structuredContent, result.content)


asyncio.run(main())
```

This example negotiates the server's protocol revision, fetches every page of
tools, then prints both the structured result and content blocks returned by
`add`. For modern servers, `MCPToolResult` also exposes `resultType`. A result
with `resultType == "input_required"` contains `inputRequests` and an opaque
`requestState`; the application must collect the requested input and repeat the
original call with `input_responses` and `request_state`:

```python
async def confirm_with_user(client):
    first = await client.call_tool("confirm_action")
    if first.resultType == "input_required":
        # After the application presents first.inputRequests to the user:
        answer = {"confirm": {"action": "accept", "content": {"answer": "yes"}}}
        return await client.call_tool(
            "confirm_action",
            input_responses=answer,
            request_state=first.requestState,
        )
    return first
```

The second example shows the wire response shape for a form elicitation. The
application should build `answer` from the user's actual response. Agent tool
proxies raise `MCPInputRequiredError` if a tool needs input, so an intermediate
result is never treated as a completed tool call.

### Connection failures

`max_retries` and `retry_delay` control connection attempts. A timeout or
connection failure during protocol discovery follows this retry policy instead
of triggering a legacy handshake. Each failed attempt
clears local session state and closes the transport before retrying. If transport
cleanup also fails, connection attempts stop: `MCPConnectionError.__cause__`
preserves the connection failure, with the cleanup failure attached as an
exception note. The client does not retry a transport whose cleanup failed.

Explicit `disconnect()` also clears local session state and caches when transport
cleanup raises; the cleanup exception still propagates to the caller.

Concurrent cold calls made on the client's event loop and explicit `connect()`
calls share a single connection attempt. `disconnect()` waits for an in-progress
connection negotiation before closing that transport. If a connection attempt is
cancelled, the client clears its session state and closes the transport before
propagating cancellation; stdio subprocesses are reaped as part of that cleanup.

For stdio servers, closing stdout fails pending requests with
`MCPConnectionError`. Canceling a request removes its local tracking; it does not
confirm that a remote tool stopped executing.

## Subscribe to MCP events

The [MCP Events extension](https://modelcontextprotocol.io/extensions/events/overview)
is in beta. On a connected MCP `2026-07-28` client, `supports_events` tells you
whether the server advertised the extension. MsgFlux can discover all event
types and consume push or poll events over stdio and Streamable HTTP.
Both `subscribe_event()` and `event_pages()` default to `delivery="auto"`.
They prefer push and fall back to poll if push is unavailable or fails before
activation and the descriptor offers poll. Set `delivery="push"` or
`delivery="poll"` to require a particular mode. Webhook-only event types
raise `MCPError` on the first read.

???+ example

    This example inspects a server's event catalog and waits for one matching
    order. Replace the URL, event name and arguments with values from your server.
    The server defines the argument schema in `inputSchema` and the event data
    schema in `payloadSchema`.

    ```python
    from msgflux.protocols.mcp import MCPClient


    async def next_order():
        async with MCPClient.from_http("https://example.org/mcp") as client:
            if not client.supports_events:
                return
            for descriptor in await client.list_events():
                print(descriptor.name, descriptor.delivery, descriptor.inputSchema)

            async with client.subscribe_event(
                "order.created", arguments={"region": "eu"}
            ) as events:
                event = await anext(events)
                print(event.eventId, event.timestamp, event.data)
    ```

Overlapping `list_events()` calls on one connected client share discovery,
including pagination. Each caller receives independent descriptors. Once
discovery finishes, the next call queries the server again. Cancelling one
caller leaves other callers running. Subscriptions keep separate streams
and cursors.

Two overlapping polls can share one request when they use the same client,
an explicit cursor and identical serialized parameters, including arguments,
page size and maximum event age. Each reader receives its own mutable page
and follows its own polling interval. Initial reads without a cursor, push
streams and later replays run independently. HTTP clients with an auth
provider skip sharing for both discovery and polling because credentials
can depend on the caller. Use a separate client for each identity when
implementing a custom transport.

The subscription starts on the first read. Leaving the context closes the iterator.
The standalone client runs no background worker and stores no durable state.
Without a cursor, polling starts from now.

???+ example

    Use `event_pages()` when you need recovery. This function passes a saved
    cursor to the server, requests up to 50 events per page and limits replay
    to five minutes. The application provides the asynchronous callbacks.
    Record event IDs per subscription so a replay can be processed safely.

    ```python
    async def consume(client, cursor, process, save_cursor):
        async for page in client.event_pages(
            "order.created", delivery="poll", cursor=cursor,
            max_events=50, max_age_ms=300_000
        ):
            if page.truncated:
                print("Possible gap in order history")
            for event in page.events:
                await process(event.eventId, event.data)
            await save_cursor(page.cursor)
    ```

Save the cursor only after handling the entire page, including empty pages.
A missing or null cursor means the server provides no replay position.
A truncated page can require reconciliation with upstream state. Polling
respects the server's suggested interval with a default `min_poll_ms` of
1,000 milliseconds and drains advancing backlogs immediately. On failure,
restart the iterator with the last saved cursor.

In push mode, activation and heartbeat pages can carry new cursors even
without events. Each occurrence produces a page containing one event.
A missing heartbeat for three negotiated intervals, a terminated stream, or
a backlog exceeding 64 queued frames ends the stream with an error. After
activation the client leaves recovery to the caller. Close page iterators
with `contextlib.aclosing` if you stop reading early. Closing a subscription
cancels its stdio request or closes its HTTP stream without disconnecting
other subscriptions.
