# Service MCP registry

An [AgentService](service.md) owns one registry. Register a trusted server once
and share its connection and discovered tools across sessions in the service.

```python
from msgflux.runtime.service import AgentService, SQLiteServiceStore

async def inspect_tools():
    store = SQLiteServiceStore()
    service = AgentService(store=store)
    try:
        registry = service.mcp_registry
        await registry.add({
            "name": "drive",
            "transport": "http",
            "base_url": "https://example.org/mcp",
        })
        print(registry.list())
        async with registry.lease("drive") as binding:
            print([tool.name for tool in binding.tools])
    finally:
        await service.aclose()
        store.close()
```

Replace the example URL with your server. Listing configurations does no
network I/O. The first lease connects and discovers tools. Concurrent leases
share that discovery. Use the client only inside the lease. To warm a
service-scoped connection explicitly, call `await registry.connect("drive")`.
Disconnect or remove it after all leases have ended.

| Scope | Required lease argument | Connection lifetime |
| --- | --- | --- |
| `service` (default) | None | Until disconnect, removal or shutdown |
| `workspace` | `workspace_id` | Until the last lease for that workspace ends |
| `thread` | `thread_id` | Until the last lease for that thread ends |

Choose shared scope only when consumers may use the same credentials and
server state. Scope separates processes and clients. It does not sandbox
commands or grant filesystem access. Configure the working directory and
permissions separately.

The default startup mode is `lazy`. Use `disabled` to reject leases or
`eager` for a service-scoped server that should connect on registration and
restart. ASGI lifespan calls `await service.start()` automatically. Embedded
hosts should call it after registering their factories.

!!! warning "Trusted configuration"
    A file-backed SQLite store persists server definitions, including command
    arguments, environment and headers, in plaintext. Protect this database
    like the executable configuration of the service. Prefer credentials
    resolved by the server process. Never load a journal from an untrusted user.

An eager registration persists before connecting. If connection fails, the
caller receives the error and the definition stays registered. During restart
a failed connection appears as `failed` in the status list. Other servers
remain available. Retry with `connect` or remove the failed definition.
