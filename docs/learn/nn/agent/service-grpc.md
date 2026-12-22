# Agent Service Over gRPC

The native gRPC adapter serves an existing [AgentService](service.md) with unary
RPCs and one server-streaming observation method. It uses the same `msgspec`
records as the HTTP/SSE adapter, encoded as compact JSON bytes inside gRPC
messages. A separate application can prompt an Agent, observe its progress,
detach, and reconnect while execution remains owned by the service.

The adapter is an alternative to [HTTP/SSE](service-http.md), not a translation
layer. Both adapters borrow the same `AgentService`; gRPC does not carry
`text/event-stream` frames. Clients receive the initial snapshot as the first
message of the `Watch` stream and one `EventRecord` message per subsequent event.

Install the optional server and client dependencies:

```bash
uv add "msgflux[service]"
```

In a repository checkout, use `uv run --extra service ...`. The service extra
includes `grpcio`. Request and response payloads use the transport-neutral
contracts in `runtime/service/contracts.py` and `runtime/service/grpc/records.py`
with strict JSON decoding. Unknown fields are rejected. There is no generated
protobuf message schema or code generation step.

## Run A Server

Save this as `server.py` and set `MSGFLUX_SERVICE_TOKEN` to a secret shared with
authorized clients. This example reads provider credentials from a local
managed account bundle and serves one configured Agent.

```python
import asyncio
import os

import msgflux as mf
from msgflux.accounts import Accounts
from msgflux.coding import CodingCheckpointExtension
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime import AgentSession, AgentWorkspace
from msgflux.runtime.service import AgentService, SQLiteServiceStore
from msgflux.runtime.service.grpc import create_service_server
from msgflux.tools.builtin import ReadFileTool


async def main():
    journal = SQLiteServiceStore()
    accounts = Accounts()
    service = AgentService(
        store=journal,
        default_account="default",
        default_agent="main",
    )

    def create_session(thread):
        if thread.cwd is None:
            raise ValueError("This coding service requires a project cwd")
        model = mf.Model.chat_completion(
            "openai/gpt-6-luna",
            reasoning_effort="medium",
            credential_resolver=accounts.resolver("openai"),
        )
        workspace = AgentWorkspace.local(thread.cwd)
        agent = Agent(
            name="main",
            model=model,
            workspace=workspace,
            checkpoint_store=InMemoryCheckpointStore(),
            tools=[ReadFileTool()],
            config={"stream": True},
        )
        agent.register_extension("coding_checkpoints", CodingCheckpointExtension())

        async def close():
            await model.aclose()
            await workspace.aclose()

        return AgentSession(agent, on_close=close)

    service.register("main", create_session)
    token = os.environ["MSGFLUX_SERVICE_TOKEN"]
    server = create_service_server(
        service,
        token=token,
        address="127.0.0.1:8765",
        instance_id="local-dev",
    )
    await server.start()
    print(f"AgentService gRPC ready at {server.address}")
    try:
        await server.wait_for_termination()
    finally:
        await server.stop(grace=2.0)
        await service.aclose()
        journal.close()


asyncio.run(main())
```

The factory creates a distinct Agent for each thread, attaches the model and
workspace credentials, and returns an `AgentSession`. The server factory does
not construct an Agent by itself.

The server borrows the service by default. Set `close_service=True` when
`stop()` should also call `service.aclose()`. `address="127.0.0.1:0"` asks the
operating system for an ephemeral port; read the assigned port from
`server.port` or the full target from `server.address` before clients connect.

The built-in server binds loopback hosts only (`127.0.0.1`, `::1`, or
`localhost`) and rejects any other address because its listener is plaintext.
Remote deployments must terminate TLS in front of a loopback listener, for
example through a TLS reverse proxy or tunnel on the same host, and must not
expose this plaintext listener on a public interface.

Pass `config=ServiceGrpcConfig(max_message_bytes=...)` to raise or lower the
send and receive frame limit. The default is 64 MiB, which accommodates large
initial thread snapshots. Pass the same `config` to `AgentServiceGrpcClient`
when it owns its channel, or configure the limit on a caller-injected channel.

An authenticated client can request graceful shutdown when the host provides an
`on_shutdown` callback:

```python
from msgflux.runtime.service.grpc import create_service_server


def request_shutdown():
    # Schedule the host's own graceful stop, for example via an asyncio.Event.
    ...


server = create_service_server(
    service,
    token=token,
    instance_id="local-dev",
    on_shutdown=request_shutdown,
)
```

The `Shutdown` RPC validates `expected_instance_id`, runs the callback after
accepting the request, and is absent (`UNIMPLEMENTED`) when `on_shutdown` is not
provided. It does not authenticate users beyond the shared bearer token.

## Connect And Observe

Save this as `client.py` and run it with the same service token. The client
creates and owns a gRPC channel by default.

```python
import asyncio
import os

from msgflux.runtime.service.grpc import AgentServiceGrpcClient


async def main():
    client = AgentServiceGrpcClient(
        "grpc://127.0.0.1:8765",
        token=os.environ["MSGFLUX_SERVICE_TOKEN"],
    )
    try:
        thread = await client.open_thread("main")
        async with client.watch(thread.thread_id) as observer:
            print("Existing history:", observer.snapshot.messages)
            receipt = await client.prompt(
                thread.thread_id,
                "Read pyproject.toml and explain the project",
                request_id="explain-project-1",
            )
            async for event in observer:
                if event.type == "message.delta":
                    print(event.data.get("delta", ""), end="", flush=True)
                if (
                    event.run_id == receipt.run_id
                    and len(event.source_path) == 1
                    and event.type in {"run.end", "run.error", "run.paused"}
                ):
                    break
        print("\nAdmitted run:", receipt.run_id)
    finally:
        await client.aclose()


asyncio.run(main())
```

`AgentServiceGrpcClient` accepts either a standard gRPC target such as
`127.0.0.1:8765` or a `grpc://` URL. `client.base_url` exposes the normalized
target. An injected `grpc.aio.Channel` remains owned by the caller and stays
open after `client.aclose()`.

The default client only opens a plaintext channel to loopback targets, so the
bearer token is never sent unencrypted to another host. For a remote endpoint
pass `credentials=grpc.ssl_channel_credentials(...)` (or composite credentials
for mTLS) or inject a caller-owned secure `grpc.aio.Channel`; a non-loopback
target without either raises `ValueError`.

The client mirrors the HTTP client API: `health()`, `agents()`,
`open_thread()`, `snapshot()`, `prompt()`, `receipt()`, `watch()`,
`interrupt()`, `steer_thread()`, `steer()`, `runs()`, `result`/`run_result()`,
`inspect_run()`, `run_activity()`, `run_tool_calls()`, `approval_reviews()`,
`decide_approval()`, `resume_checkpoint()`, workspace-policy operations,
reasoning-effort operations, model-account operations and `compact()`.
`prompt(..., run_id=...)` forwards an optional caller-owned execution identity
through the shared prompt contract; omitting it keeps generated run IDs and the
same duplicate/conflict admission rules as HTTP and local sessions.
`AgentSessionClient.open(client, ...)` accepts this client just like the HTTP
client, so thread-bound facades and CodingSession workflows do not depend on
the transport.

## Stream Contract

`watch(thread_id, limit=...)` calls the `Watch` server-streaming RPC. Connection
and stream semantics match the HTTP/SSE contract:

- the server resolves the thread and trusted session before sending the first
  message;
- the client `timeout` bounds the wait for the first snapshot; once received,
  the observation stream stays open without a deadline until the caller closes
  it or the server terminates it;
- the first message decodes to `SnapshotRecord`; every following message
  decodes to `EventRecord`;
- each message body is `msgspec` JSON bytes. Snapshot messages use the same
  bounded projection as HTTP, including `at_item_id` paging metadata;
- closing or cancelling the stream detaches only the observer. The admitted run
  continues under service ownership;
- reconnection is caller-controlled and begins with a fresh snapshot; there is
  no `Last-Event-ID` replay cursor;
- an observer buffer overflow ends the stream with gRPC status
  `RESOURCE_EXHAUSTED` and trailing metadata
  `msgflux-error-code: observer_overflow`. Reconnect to obtain a fresh
  snapshot;
- if the initial snapshot does not arrive within the client timeout, `watch()`
  cancels the RPC and raises `AgentServiceGrpcError` with code `timeout` and
  status `DEADLINE_EXCEEDED`.

`limit` applies to the snapshot history window; the server validates the same
bounds as the HTTP snapshot and watch endpoints. Event frames are sent one per
gRPC message so clients can process deltas incrementally without parsing SSE
framing.

## Errors And Security

Authentication uses the `authorization: Bearer <token>` metadata entry. Missing
or incorrect credentials fail with `UNAUTHENTICATED` before request decoding.
Duplicate credential entries are rejected the same way as in HTTP.

Domain errors use the same public codes as the HTTP adapter and include the
code in trailing metadata under `msgflux-error-code`:

| gRPC status | `msgflux-error-code` | SDK exception |
| --- | --- | --- |
| `UNAUTHENTICATED` | `unauthorized` | `AgentServiceGrpcError` |
| `NOT_FOUND` | `not_found` / `agent_not_found` | `AgentServiceGrpcError` |
| `INVALID_ARGUMENT` | `invalid_request` | `AgentServiceGrpcError` |
| `PERMISSION_DENIED` | `forbidden` | `PermissionError` |
| `FAILED_PRECONDITION` | `service_busy`, `recovery_required`, `instance_mismatch` | domain exception or `AgentServiceGrpcError` |
| `ABORTED` | `service_conflict`, `approval_conflict` | domain exception |
| `RESOURCE_EXHAUSTED` | `observer_overflow` (explicit trailer) or `resource_exhausted` fallback | `AgentServiceGrpcError` |
| `INTERNAL` | `internal_error` | `AgentServiceGrpcError` |

The client raises `AgentServiceGrpcError` with `.code` for ordinary remote
failures and `.grpc_status` for the numeric gRPC status. Domain exceptions such
as `ServiceBusyError` keep the remote `AgentServiceGrpcError` as their Python
cause, matching the HTTP client contract. Generic permission and internal
failures use neutral public messages and never include private server details.

`observer_overflow` is reserved for the server's explicit trailing metadata on
an observation stream. A message rejected by the gRPC size limit, including a
unary response, uses the generic `resource_exhausted` fallback code and is not
an instruction to reconnect the watch stream.

Malformed successful payloads, invalid event records and a stream that ends
before its snapshot raise `AgentServiceProtocolError` with code
`protocol_error`.

## Wire Contract

The gRPC service name is `msgflux.service.v1.AgentService`. RPC methods mirror
the service operations (`Health`, `OpenThread`, `Prompt`, `GetReceipt`, `Watch`,
`UpdateWorkspacePolicy`, `ApprovalReviews`, `DecideApproval`, `Shutdown`, and
others). Unary requests and responses are JSON bytes encoded with `msgspec`;
strict record decoding rejects unknown fields. The server and client share
method names and request records from `runtime/service/grpc/protocol.py` and
`runtime/service/grpc/records.py`, so a mismatch is a transport protocol error
rather than a silent field drift.

This wire format is intentionally optimized for the msgflux SDK. It keeps the
portable service records as the single source of truth and avoids generated
protobuf classes. External consumers that require a published `.proto` schema
should use a compatibility layer or wait for a versioned schema contract.
