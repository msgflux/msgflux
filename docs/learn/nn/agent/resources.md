# Durable Runtime Resources

## Managed Agent Setup

For factory-backed `AgentService` applications, the default cache policy keeps
at most 64 live bindings loaded and releases safely idle bindings after 300
seconds. Configure those limits when creating the service:

```python
import asyncio

from msgflux.runtime.service import AgentService, SessionCachePolicy, SQLiteServiceStore


async def main():
    journal = SQLiteServiceStore("service.sqlite3")
    service = AgentService(
        store=journal,
        cache_policy=SessionCachePolicy(max_loaded=64, idle_timeout=300.0),
    )
    try:
        print(service.agents())
    finally:
        await service.aclose()
        journal.close()


asyncio.run(main())
```

Set either policy field to `None` to disable only that limit, or pass
`cache_policy=None` to turn off both automatic release mechanisms. A zero
timeout releases a binding as soon as it is safely idle. Unfinished stream
finalizers prevent release. Cache release preserves the thread's persisted
data; model and workspace objects remain host-owned
unless the factory explicitly releases resources it owns in the session cleanup
callback. An embedded `CodingSession(agent)` keeps its supplied Agent and does
not use automatic cache release.

For the usual durable Agent setup, pass one stable `agent_dir` and reuse the
same Agent name and thread ID across restarts. Creating the Agent and session is
lazy; the first admitted prompt creates the private runtime directories:

```text
~/.msgflux/
  runtime/
    service.sqlite3
    backend-layout.lock            # serializes legacy/shared layout initialization
    backend/
      layout.json
      checkpoints.sqlite3
      tasks.sqlite3
      inbox.sqlite3
      approvals.sqlite3
  threads/project-thread-1/
    tool-results/                  # created only when a result is offloaded
      res_<id>/content
      res_<id>/metadata.json
```

```python
import asyncio
from pathlib import Path

import msgflux as mf
from msgflux.coding import CodingSession
from msgflux.nn import Agent
from msgflux.runtime import AgentWorkspace, ToolOutputOffloadConfig
from msgflux.nn.extensions import ManagedToolOutputOffloadExtension
from msgflux.tools.builtin import ReadFileTool


async def main():
    model = mf.Model.chat_completion("openai-codex/gpt-6-luna")
    workspace = AgentWorkspace.local(
        Path.cwd(),
        read_only=True,
        approval_policy="on-request",
    )
    agent = Agent(
        name="assistant",
        model=model,
        agent_dir=Path.home() / ".msgflux",
        workspace=workspace,
        extensions=[ManagedToolOutputOffloadExtension()],
        tools=[ReadFileTool()],
    )
    session = CodingSession(agent, thread_id="project-thread-1")
    try:
        async with session.watch() as observer:
            print(observer.snapshot.messages)
            receipt = await session.prompt("Remember the marker silver fern. Reply only ok.")
            async for event in observer:
                print(event.type)
                if event.type in {"run.end", "run.error"}:
                    break
        settled = await session.wait(receipt.request_id)
        print(settled.status)
    finally:
        await session.aclose()
        model.close()


asyncio.run(main())
```

On a new root, `Agent(agent_dir=...)` lazily creates one shared checkpoint,
task, inbox, and approval database set for the process. Every Agent using the
same resolved path shares those four SQLite connections across its threads.
An embedded `CodingSession` also stores its admission journal at
`agent_dir/runtime/service.sqlite3` on the first prompt. Restart with the same
Agent name, `agent_dir`, and thread ID to reopen history and receipts.
`session.aclose()` settles managed background work and releases its Agent
reference without deleting persisted data.

The built-in local coding service preserves this layout with its default
`runtime_dir=~/.msgflux/runtime` and `agent_dir=~/.msgflux`. If you choose another
daemon runtime directory, configure an explicit coding state root with
`defaults.agent_dir`; see [Coding Agent State Directory](service-local.md#coding-agent-state-directory)
for configuration, Python factory, and legacy-thread recovery examples.

Cancelling the coroutine awaiting `session.aclose()` leaves shutdown running.
Await it again before closing borrowed models or workspaces. Managed journals
and thread stores stay open while admitted work and its cleanup drain.
An abrupt process exit bypasses cleanup entirely; reopening the same thread
recovers committed state, and unfinished commands still require host
reconciliation before replay.

If a factory cleanup callback fails, `AgentService` continues closing its
other session bindings and reports an aggregated error. The affected binding's
thread stores remain open for host diagnosis and safe cleanup. Its borrowed
journal and model are not closed by the service. Resolve the failed cleanup
before releasing those resources.

Register `ManagedToolOutputOffloadExtension()` through `Agent.extensions` to
opt into durable storage
for large supported tool outputs. The per-thread `tool-results/` directory is
created only when an output crosses the inline threshold. Offloaded text and
JSON references include the real `content` file path; use the existing `read`
tool with `offset` and `limit` to page through that path. Shell references can
be read under the same thread directory using their result ID. The preview is
only an excerpt. The default inline threshold is 32 KiB, preview is 2 KiB, and
these limits can be changed through `ToolOutputOffloadConfig`. Include
`ReadFileTool` in the Agent's tools to let the model retrieve saved content.
Its bounded excerpts stay inline, and existing references are preserved when
background results are retrieved. Subagents inherit the parent's offload limits
and thread store; they cannot replace that configuration.

Offload also bounds shell capture and has per-result and total store quotas.
Other tools produce their full result before transformation, so offload does
not bound their own allocations. `ReadFileTool` rejects pages above its configurable `max_text_bytes` budget
(default 32 KiB) with pagination instructions and no content. A single text
line above that budget requires another available tool, such as Bash, to
extract a smaller portion; `read` does not offer byte pagination. Storage failures
report an output-processing error and warn against automatically retrying a
tool whose effects may already have happened.

`AgentWorkspace.local` defaults to `approval_policy="never"`. Use
`approval_policy="on-request"` to review protected workspace changes; this
derived policy requires the managed approval store provided by `agent_dir`.
The policy's selected permissions cannot exceed `workspace.permissions`, and
read-only child scopes remain limited by their inherited permissions. A host
can update a live thread's selected policy and persist the change:

```python
from msgflux.runtime import PermissionSet

current = await session.workspace_policy()
updated = await session.update_workspace_policy(
    permissions=PermissionSet({"filesystem.read", "filesystem.list"}),
    approval_policy="never",
    expected_revision=current.revision,
)
```

The `read-only` and `full-access` presets are also accepted. `full-access` means
the workspace's existing host ceiling; it does not add permissions to that
ceiling. Independent tool capabilities remain controlled by the host's execution
scope; a workspace override cannot grant them. Updates take effect at permission
checks during a live operation and are stored with a new revision. Supplying `expected_revision` rejects stale
concurrent updates. `workspace.policy_updated` reports the selected policy and
whether a safe pending approval batch resumed; `resume_error` explains why a
batch remained paused. If the change occurs while approval preparation is still
running, reevaluation waits until that worker has durably paused and released its
Agent context.

When a managed service changes from `on-request` to `never`, it may automatically
resume only an approval batch owned by that live service instance after checking
the current tool implementation, invocation, workspace identity, and
permissions. An expired, claimed, uncertain, changed, or otherwise unverifiable
request remains paused for explicit recovery. `AgentWorkspace.local()` creates
a fresh workspace identity when reconstructed, so do not expect pending approval
resume across process restarts when rebuilding it with that factory. Use a
backend reconnect with the saved workspace identity when approval recovery must
survive restarts.

Generic `AgentService` applications also get managed stores automatically
when their trusted session factory returns an Agent configured with `agent_dir`.
The service owns those loaded thread handles and closes them during shutdown.
For a shared long-lived service, the host can release one idle live binding with
`await service.release_session(thread_id)`. This releases its thread lease
(and closes the shared pool only when the last Agent releases it) and invokes
the factory cleanup callback while preserving the thread directory,
checkpoints, tasks, inbox, approvals, tool results, and admission journal. A
later prompt or cold snapshot reloads a fresh Agent for the same durable thread.
Watch attachment briefly loads the binding to capture history and subscribe
atomically, then drops its Agent and store references. An open watcher can drain
queued events and continue receiving events after the thread reloads; it does
not prevent release. Release is refused while a foreground worker, acquired
session lease, or delegated task still uses the resources; cleanup failure
leaves the binding quarantined for diagnosis. A generic service's admission
journal remains separately configured by its host; the embedded `CodingSession`
setup above places its journal under `agent_dir`.

`agent_dir` is private host state, not a workspace mount. Managed offload gives
the existing `read` tool a narrow read path to published `content` files in the
active thread's result store; it does not expose the rest of `agent_dir`, other
threads, metadata, or staging files. This read checks the live
`filesystem.read` permission and works with Local and Docker project workspaces
without mounting the host result directory into a container. Project files
still require a separately configured `AgentWorkspace`. Offload is opt-in and
requires `agent_dir`, a shared `backend`, or managed resources inherited
from its parent. The approval journal provides storage; workspace review is enabled by
the workspace's `approval_policy`, and the reviewer identity remains
host-configured. Do not combine `agent_dir` with manually supplied checkpoint,
task, inbox, or approval stores.

## Shared SQLite Backend

`Agent(agent_dir=...)` automatically shares a process-wide backend among Agents
using the same resolved directory. A host can also explicitly construct one
`SQLiteAgentBackend` and pass it with `backend=` when it needs direct lifecycle
control:

```python
import asyncio
from pathlib import Path

import msgflux as mf
from msgflux.nn import Agent
from msgflux.runtime import SQLiteAgentBackend


async def main():
    backend = SQLiteAgentBackend(Path.home() / ".msgflux-shared")
    model = mf.Model.chat_completion("openai/gpt-4.1-mini")
    agents = [
        Agent(name="assistant", model=model, backend=backend)
        for _ in range(2)
    ]
    try:
        await asyncio.gather(
            agents[0].acall(
                "Remember the marker silver fern.",
                scope=mf.ExecutionScope(thread_id="project-thread-1"),
            ),
            agents[1].acall(
                "Remember the marker copper pine.",
                scope=mf.ExecutionScope(thread_id="project-thread-2"),
            ),
        )
    finally:
        for agent in agents:
            await agent.aclose()
        backend.close()
        model.close()


asyncio.run(main())
```

This example creates one explicitly owned backend, two independent Agents, and
two durable threads. Both Agents borrow the same four backend stores while
retaining their own thread bindings. The host still owns the model; neither the
backend nor `Agent.aclose()` closes it. For the automatic `agent_dir=` mode,
the process registry performs this sharing and closes the pool after the last
Agent releases it.

The first call that binds a thread creates the shared layout and that thread's
private artifact directory. Constructing the backend and calling `has_thread()`
do not create directories. The resulting layout is:

```text
~/.msgflux-shared/
  runtime/
    backend/
      layout.json                  # versioned shared-layout marker
      checkpoints.sqlite3
      tasks.sqlite3
      inbox.sqlite3
      approvals.sqlite3
    backend-layout.lock
  threads/
    project-thread-1/
      tool-results/                # created only when a result is offloaded
    project-thread-2/
      tool-results/
```

The service journal is not one of the four backend stores. It remains a
separate host-owned database, such as `runtime/service.sqlite3` in the managed
setup above or another path chosen by the host.

### Backend API and Ownership

| Member | Behavior |
| --- | --- |
| `SQLiteAgentBackend(agent_dir, *, cache_bytes=2 * 1024 * 1024)` | Creates a lazy backend rooted at `agent_dir`. A filesystem root is rejected. |
| `bind(thread_id, *, namespace, verbose=False)` | Borrows the shared stores for one safe thread ID and creates its artifact directory. Returns `BoundAgentResources`. |
| `has_thread(thread_id)` | Passively reports whether that thread's artifact directory exists under a valid shared layout. It does not create or load anything. |
| `active_bindings` | Number of live binding leases. |
| `connection_count` | Open pooled adapters: zero before the first bind and after a successful close, normally four while open. |
| `close()` / `await aclose()` | Closes the four pooled adapters after every binding lease is released. `aclose()` is the async shutdown alias. |

`bind()` is normally an implementation detail used by `Agent(backend=...)`. An
Agent creates a binding on first use and owns its lease; do not close the
borrowed `checkpoint_store`, `task_store`, `inbox_store`, or `approval_store`
directly. Close the Agent or service first, then close the backend:

```python
backend = SQLiteAgentBackend("./agent-state")
agent = Agent(name="assistant", model=model, backend=backend)
try:
    await agent.acall(
        "Use this thread.",
        scope=mf.ExecutionScope(thread_id="thread-a"),
    )
finally:
    await agent.aclose()   # releases this Agent's binding leases
    backend.close()        # closes the four shared connections
```

`backend.close()` refuses while any binding lease is active and raises
`RuntimeError`; that refusal does not poison the backend or its live bindings.
A genuine adapter close failure quarantines new binds until a retry closes the
remaining handles. Handles that already closed are not closed twice. Closing
the backend releases its connections; it does not delete the shared databases,
thread directories, tool results, or history.

The backend owns store resources, not execution state. A
`CheckpointStore` persists execution snapshots keyed by namespace, thread ID,
and run ID. Every binding borrows the same shared checkpoint store, but
different thread IDs still have separate histories. The backend does not own
Agents, models, workspaces, the service journal, or the processes that use
them. A nested Agent inherits its parent's binding and cannot replace the
backend.

`Agent(backend=...)` cannot be combined with `agent_dir` or with explicit
`checkpoint_store`, `agent_inbox`, or `approvals` configuration. The backend is
the managed persistence configuration for that Agent.

### Task Isolation and Recovery

Each binding gets a thread-scoped task view over the shared task table.
A thread index lets scoped listings select that thread before decoding task
payloads.
`create()` stamps the binding's `thread_id` into task metadata and rejects a
conflicting value. Reads and mutations through that view only see tasks for the
bound thread; a task ID owned by another thread behaves as missing. Approval
operations and inbox records remain keyed by namespace, thread, and run as
before.

Task IDs are globally unique within one backend, not merely within one thread.
Creating the same ID in another thread raises `TaskIdCollisionError`; the
background dispatcher retries a generated ID when that happens.
`list_summaries()` and `has_unfinished_for_thread()` also reject an explicit
thread ID that does not match the binding. Use a distinct `thread_id` for each
logical Agent conversation; the namespace does not partition the shared task
table.

`threads/<thread_id>/` is the durable thread identity. `has_thread()` is true
for a task-only or approval-only thread before its first checkpoint, because
the directory was created when the binding was first used. Observation of an
unknown thread therefore does not create an empty thread. After a process
restart, construct a new backend for the same root and bind the same thread ID
to reopen checkpoints, queued tasks, inbox delivery, and pending approvals.
`has_thread()` returns false after the backend is closed; reopen the backend
before checking durable threads again.

The backend does not schedule background work, hibernate or automatically
unload bindings, compress or vacuum SQLite files, deduplicate history, or run
garbage collection. A binding remains a lease until its Agent or service
releases it, even when idle. `AgentService` cache policy, host shutdown, and
explicit `release_session()` control binding lifetimes; see
[Embedded Agent Service](service.md#automatic-session-cache-policy).

### Cache Budget and Concurrency

`cache_bytes` is a SQLite page-cache target split evenly across the four
connections. It is configuration, not a hard bound on process RSS. WAL frames,
temporary files, Python objects, and offloaded tool-result bytes are outside
that target, and SQLite may still exceed it. Configure the value before the
first bind; changing the attribute later does not reapply it to open
connections.

`bind()` is thread-safe, and the four stores serialize access to their shared
connections with their own locks. SQLite writes across threads still serialize
at the database level. Checkpoint, task, inbox, and approval commits are
separate transactions; a crash can leave them at different revisions. The
backend adds no separate cross-process lease service or distributed
coordinator; task leases remain SQLite-backed. `AgentService` continues to
allow one foreground execution per thread and one Agent per service thread.

### Layout Compatibility

The shared layout is marked by `runtime/backend/layout.json` with format
`msgflux-agent-backend`, layout `shared-sqlite`, and version `1`. Legacy
`agent_dir` state stores its databases under
`threads/<thread_id>/checkpoints.sqlite3`, `tasks.sqlite3`, `inbox.sqlite3`,
and `approvals.sqlite3`.

The two layouts cannot be mixed:

- `Agent(agent_dir=...)` preserves an existing legacy root with
  `threads/<thread_id>/*.sqlite3` databases and continues opening per-thread
  stores there; no migration is attempted.
- New or empty roots use the shared layout. Explicitly constructing a shared
  backend refuses a root containing legacy per-thread databases.
- Direct `AgentResources` use remains the legacy per-thread API and refuses a
  root containing the shared marker. `RuntimeResources.checkpoint_store()`
  opens the shared checkpoint database when that marker is present.
- There is no automatic migration, adoption, or in-place conversion. Stop all
  writers and migrate through application-owned export/import into a fresh
  root or explicit adapters.
- A malformed, unsupported, symlinked, or foreign-owned layout marker fails
  closed. A partial initialization may leave a marker, temporary file, or
  database for diagnosis; the backend has no automatic repair command.

The managed `Agent(agent_dir=...)` selector recognizes both layouts lazily.
The advanced `RuntimeResources.checkpoint_store()` helper uses the shared
checkpoint database for a marked shared root; the returned adapter is caller
owned and closing it does not close an Agent's pooled connection.

## Advanced: Explicit Resource Helpers

`RuntimeResources` is for hosts that need to manage individual stores or tool
result storage directly. Constructing it does not create directories:

```text
~/.msgflux/
  runtime/backend-layout.lock      # created when opening a checkpoint
  tool-results/
    res_<uuid>/
      content
      metadata.json
  threads/
    thd_<id>/
      checkpoint.sqlite
```

This explicit layout is host-side infrastructure, not a filesystem mount or
permission grant to a model. For a standard Agent, prefer the managed setup
above, which shares stores under `agent_dir/runtime/backend/` for new roots
and preserves per-thread storage for existing legacy roots.

### Configure the Local Layout

```python
from msgflux.runtime import RuntimeResources

resources = RuntimeResources("~/.msgflux").initialize()
checkpoints = resources.checkpoint_store("thd_example")
results = resources.tool_result_store(max_result_bytes=64 * 1024 * 1024)

try:
    checkpoints.save_state(
        "main", "thd_example", "run_example", {"status": "running"},
    )
finally:
    checkpoints.close()
```

This example creates the directories explicitly and opens the existing
`SQLiteCheckpointStore` adapter at `threads/thd_example/checkpoint.sqlite`.
The caller owns the connection lifecycle. `resources.plans_path` exposes the
host directory for application-managed plans; no plan tool, automatic context
loading or concurrent-edit protocol is installed.

`initialize()` creates only `threads` and `tool-results` by default. Opening a
checkpoint also creates `runtime/backend-layout.lock` to prevent mixing legacy
and shared backend layouts. Add optional top-level directories when initializing
the layout:

```python
resources.initialize(extra_dirs=("plans", "skills"))
```

This explicitly creates the two additional directories. Initialization is
idempotent and does not remove existing directories. All extra names are checked
before creating anything: use single components such as `skills`, not absolute
paths, `..`, or nested paths. `plans_path` remains a convenience for locating an
optional plans directory; accessing the property does not create it. Creating
`skills` does not automatically configure or load Agent skills.

Pass the checkpoint adapter to your Agent's `checkpoint_store` configuration and
use the same thread ID in its execution scope. The factory does not inject scope
or restrict SQLite to a single thread. Nested `AgentTool` calls normally inherit
the parent's thread and checkpoint store, with separate namespaces/run IDs;
they do not require a separate SQLite file. An explicitly configured child store
overrides inheritance. Durable background scheduling additionally needs a durable
task store; this layout alone does not restore in-memory task records.

### Checkpoint Durability and Group Commit

```python
from msgflux.data.stores import SQLiteCheckpointStore

checkpoints = SQLiteCheckpointStore(
    "./runtime-data/checkpoints.sqlite3",
    synchronous="FULL",
    group_commit=True,
)
try:
    checkpoints.commit_state(
        "main", "thd_example", "run_example", {"status": "running"},
        expected_revision=0,
    )
finally:
    checkpoints.close()
```

This opens a WAL database with the default `FULL` synchronization and group
commit enabled. Concurrent appends share a writer and can commit in one
transaction, while each append retains its own validation and conflict result.
`close()` stops new submissions, drains accepted appends, and closes the
connection. Finish active Agent runs before shutting down their stores.

Choose `synchronous="NORMAL"` explicitly when process-crash recovery is enough
and losing recent commits after an OS crash or power loss is acceptable. Set
`group_commit=False` to publish appends directly in the calling thread.
Incremental appends reuse stored payloads, but validate the existing archive;
their validation cost still grows with history length. Agent checkpoint
selection detects edits to existing mutable messages, including nested edits,
and uses a full commit when the saved prefix changed.

### Choosing the SQLite Message Format

`SQLiteCheckpointStore` writes new message payloads as MessagePack by
default. This also applies to stores created through `Agent(agent_dir=...)`,
`SQLiteAgentBackend`, `AgentResources` and `RuntimeResources.checkpoint_store()`.
Run records and events stay in JSON.

To keep message payloads readable as text in SQLite tools, pass
`item_codec="json"` when you open the store.

```python
from msgflux.data.stores import SQLiteCheckpointStore

store = SQLiteCheckpointStore("./runtime-data/chat.sqlite3", item_codec="json")
try:
    store.commit_state(
        "main",
        "thread",
        "run",
        {
            "status": "completed",
            "messages": {
                "items": [{"item_id": "first", "role": "user", "content": "Olá"}]
            },
        },
        expected_revision=0,
    )
finally:
    store.close()
```

This example saves a new run with a JSON message. Omit `item_codec` or
pass `item_codec="msgpack"` to use MessagePack. Both settings read mixed
histories. The setting affects new payloads on that connection. Reopening
the database or reusing a stored message leaves its encoding unchanged.
Values that require JSON conversion, including integers outside the
MessagePack range, still use JSON.

### Direct SQLite Adapter Files

The built-in SQLite checkpoint, task, inbox, approval, admission, and workspace
registry adapters also create databases privately at previously absent paths.
On POSIX, those new files use mode `0600`, including when the process umask removes
owner access; SQLite's new WAL and shared-memory sidecars inherit the database
permissions.

Opening an existing database preserves its permissions, contents, and inode.
Existing links are passed through to SQLite, including dangling links; their
targets do not receive this creation policy. The adapters do not change
parent-directory permissions. Applications that
manage existing shared databases retain responsibility for their access modes;
`AgentResources` continues to apply its stricter private-directory and file
checks to managed Agent state.

## Store Results Incrementally

```python
from msgflux.runtime import RuntimeResources

results = RuntimeResources("./runtime-data").tool_result_store()
reference = results.put(
    (chunk for chunk in (b"first part\n", b"second part\n")),
    media_type="text/plain; charset=utf-8",
)
descriptor = reference.to_dict()
```

`put()` consumes an iterable of byte chunks without joining the entire content.
It returns a frozen `msgspec.Struct` containing `result_id`, `size_bytes`,
`sha256` and `media_type`. `reference.uri` is a logical address such as
`tool-result://res_...`, not a host path or an authorization token. UUID4 follows
the existing runtime ID convention and works on Python 3.11 without a new
dependency. IDs avoid collisions; identical content is **not** deduplicated.

The local store stages the complete result, syncs its files and directory, then
publishes it with an atomic directory rename and syncs the store directory. It
rejects symlink/special result entries and never overwrites a published result.
The implementation requires POSIX filesystem APIs. Filesystem/device durability
guarantees still apply; this is not an OS sandbox against hostile local writers.

`max_result_bytes` defaults to 64 MiB **per stored result** and is host-configurable.
`max_store_bytes` additionally defaults to 1 GiB for the entire local store.
It counts content and metadata bytes, including interrupted staging writes,
not filesystem blocks, inode overhead or shell-capture temporary files.
The per-result ceiling is not a model-token limit or UI preview size. Exceeding
that ceiling raises `ToolResultTooLargeError`; producer failures propagate without returning
a partial reference. A process crash may leave a `.pending-*` directory, but it
is not a published result. Storage failures are not retried automatically.

## Read Ranges and Transmit Chunks

```python
preview = results.read(reference, offset=0, limit=4096)

for chunk in results.iter_bytes(reference, offset=4096, chunk_size=65536):
    send_bytes(chunk)  # application callback; consume before requesting the next

results.verify(reference)
```

`read()` materializes at most `limit` bytes (64 KiB by default). `iter_bytes()`
reads bounded chunks, with an optional total `limit`, suitable for incremental
transmission. Close an abandoned iterator to release its file descriptors.
Offsets and limits are **bytes**, so UTF-8 ranges can split a character; use an
incremental decoder when transmitting text. These synchronous APIs perform local
I/O; async applications should use worker execution with bounded handoff, not
block the event loop or materialize all chunks in a list.

Range reads validate descriptor identity and file size. `verify()` additionally
streams the complete content to check SHA256; range reads do not hash the entire
file. Missing content raises `FileNotFoundError`, while malformed metadata,
size mismatches and failed checksum verification raise `ToolResultIntegrityError`.
No missing result is silently replaced with empty text.

## Persist References and Relocate Storage

```python
import msgspec
from msgflux.runtime import ToolResultRef

state = {"tool_call_id": "call_example", "result": reference.to_dict()}
# Store state using the existing checkpoint adapter.

restored = msgspec.convert(state["result"], type=ToolResultRef)
results.verify(restored)
```

The plain descriptor is compatible with the current JSON checkpoint adapters.
The checkpoint owns the association with the tool call; the result store does not
maintain a duplicate per-thread call index. Save the checkpoint only after `put()`
returns successfully. File publication and SQLite commits are not one transaction:
a crash between them can leave an unreferenced complete result, not a checkpoint
pointing to an unfinished published write.

For a quiescent application, copy the closed checkpoint databases and their
referenced result directories to the new root. Reopen `RuntimeResources` there;
reference IDs and checksums remain unchanged. Copying a live SQLite file without
coordinating its WAL is not a supported backup procedure. Automated export/import,
reference-closure discovery and shared-plan permissions are
not implemented by this layout. Explicit offline garbage collection is described
below. Never delete results merely because one thread
was removed: other trajectories may still reference them.

## Opt-in Tool Output Offload

### Aggregate quota and offline maintenance

```python
results = resources.tool_result_store(
    max_result_bytes=64 * 1024 * 1024,
    max_store_bytes=1024 * 1024 * 1024,
)
usage = results.usage()  # size_bytes, results, pending
```

This bounds stored content/metadata across successful results and abandoned
staging directories. `put()` raises `ToolResultQuotaError` before crossing the
budget and removes its own incomplete write. It never evicts previous results.
Writers using this API serialize through a local POSIX advisory directory lock,
including independent processes. Configure the same quota for all writers;
unmediated filesystem writes and remote/distributed filesystems are outside this
guarantee. A slow producer holds the lock until its write completes or fails.

```python
# Stop ALL checkpoint/result writers and readers sharing this store first.
# Supply every live ToolResultRef from ALL threads, forks, historical records,
# exported checkpoints and other consumers, not only each latest state.
retained = application_reference_inventory
preview = results.collect_garbage(retained, quiescent=True)  # dry-run default

# After reviewing preview, while the application is still stopped:
removed = results.collect_garbage(retained, quiescent=True, dry_run=False)
```

The host owns the complete inventory and quiescence assertion; this API cannot
discover external checkpoints or stop application writers. Do not run it with
an incomplete inventory. It verifies retained references before deleting any
unreferenced results or interrupted staging directories. Missing/corrupt retained
references and unexpected store entries fail closed. Deletions are permanent
and not transactional as a batch; a maintenance interruption may remove only
some candidates. Normal Agent execution never invokes maintenance automatically.

### Configure offload

```python
from msgflux.nn import ToolLibrary
from msgflux.nn.extensions import ToolOutputOffloadExtension
from msgflux.runtime import RuntimeResources

def report() -> dict:
    """Return a structured report."""
    return {"rows": [{"text": "example" * 10000}]}

results = RuntimeResources("./runtime-data").tool_result_store()
library = ToolLibrary(
    "reports", [report],
    extensions=[ToolOutputOffloadExtension(
        results, max_inline_bytes=32768, preview_bytes=2048,
    )],
)
response = library([("call_report", "report", {})])
descriptor = response.tool_calls[0].result
```

This extension runs after ordinary `after_tool` handlers, before `tool.end` and
normal tool feedback serialization. Register it on an existing Agent with
`agent.tool_library.register_extension(extension.name, extension)`; remove it
with the returned handle. For managed Agents, `ManagedToolOutputOffloadExtension()` in `Agent.extensions`
installs this behavior automatically; do not combine both configurations.

Successful large results become a JSON-compatible dictionary:

```json
{
  "type": "tool_result_reference",
  "reference": {
    "result_id": "res_0123456789abcdef0123456789abcdef",
    "size_bytes": 70022,
    "sha256": "<SHA256 of stored bytes>",
    "media_type": "application/json"
  },
  "preview": "<bounded text excerpt>",
  "truncated": true
}
```

The descriptor is illustrative; size and checksum are computed from actual
stored bytes. Dict/list outputs are stored as complete JSON, not `str(dict)`.
Plain strings, including text returned by an Agent used as a tool, are stored as
`text/plain; charset=utf-8`. Strings are not guessed to be JSON and reparsed.
Small supported outputs retain their original object and type. Shell results
also support offload while preserving their native type, as described below.
Binary and other unsupported provider-native typed outputs remain unchanged.

The default inline threshold is 32 KiB of serialized UTF-8 and the preview is
2 KiB. Both are host policy settings, not extra tool arguments. Preview size can
be zero and cannot exceed the inline threshold. These are starting values for
an opt-in policy, not universal model token or UI memory limits. The descriptor
itself has overhead beyond the preview budget. A JSON preview is a **text
excerpt**, not necessarily valid standalone JSON; only the stored file is the
complete document.

Encoding is incremental, including large JSON string values and keys. The probe
retains at most the inline threshold plus a bounded encoded chunk. Supported
JSON containers require string keys and JSON primitives; cycles, nonfinite
numbers, unsupported nested values and nesting deeper than 64 levels fail
explicitly rather than silently stringify data. Storage/encoding failures clear
the output and report a bounded processing error. They do not restore the original
large payload. The tool may already have performed side effects: do not retry
automatically. Async execution uses the existing hook worker-thread path; an
in-flight write may complete after cancellation and leave an unreferenced result.

Except for the incremental builtin Bash path below, offload is not a bound on
memory allocated inside the tool. It does not bound ordinary hook inputs,
tool-emitted custom events or the main Agent's streamed answer. Later custom
policies can also replace outcomes; extension composition remains host-owned.
This extension does not grant model access to shared results. `ReadFileTool`
does not yet resolve result URIs: the application must authorize and implement
result retrieval before asking the model to depend on offloaded content. UI code
can resolve the descriptor with `ToolResultRef` and use bounded store reads after
authorization. No shared root mount or prompt change is installed automatically.

`ArtifactRegistry` remains the existing in-memory presentation mechanism; durable
results are not automatically expanded into it. Authorized model-facing resource
reads remain a separate integration.

## Shell Results

The same extension handles `ShellResult` returned by `BashTool`. When the complete
serialized batch exceeds `max_inline_bytes`, it stores one JSON document with
every command's complete `stdout`, `stderr`, status and return code. The returned
`ShellResult` keeps all command statuses/return codes and gains a typed
`output_reference: ToolResultRef`. Its stdout/stderr fields contain UTF-8-safe
previews. The total `preview_bytes` budget is divided equally across both fields
of every command, so a noisy stdout cannot consume the stderr preview allocation.
Very small budgets may produce empty previews. This text budget excludes status
metadata and reference overhead.

Normal small Shell results omit `output_reference` when serialized, preserving
their previous shape. Already-offloaded Shell results are not offloaded again.
In native Responses history the reference is retained in internal metadata;
projection to function-call history preserves it as `output_reference`.

For a managed thread, the `read` tool can page the original shell streams.
For example, given the thread's `tool_results` directory and a shell result ID,
`read(path="<tool_results>/<result_id>/1/stdout", offset=101, limit=50)`
reads up to 50 stdout lines starting at line 101 of the first command.
Use `/2/stderr` for the second command's stderr. These are virtual read-only
paths. The store still exposes the canonical JSON byte-for-byte at `/content`.
The channel paths also work for previously stored shell results.

The [OpenAI shell protocol](https://developers.openai.com/api/docs/guides/tools-shell)
uses stdout/stderr strings and per-command outcomes. The adapter retains that
wire shape, with a compact JSON offload notice in the first stdout for the model.
Internal metadata is stripped before sending the API request. UI consumers use
the structured reference, not that notice. Custom tools returning `ShellResult`
are transformed after execution. The builtin Bash tool additionally supports the
incremental path below. Offload cannot recover bytes discarded by a backend.

### Incremental Bash Capture

`BashTool` accepts one command string or an ordered array of command strings.
For example, `["cat README.md", "sed -n '1,20p' README.md"]` runs two
independent Bash invocations and returns both outcomes in order. The tool also
accepts a JSON-encoded array when a model supplies the batch as a string.

```python
from msgflux.nn import ToolLibrary
from msgflux.nn.extensions import ToolOutputOffloadExtension
from msgflux.tools.builtin import BashTool

library = ToolLibrary(
    "workspace", [BashTool()],
    extensions=[ToolOutputOffloadExtension(
        results,
        max_inline_bytes=32 * 1024,
        preview_bytes=2048,
        max_capture_bytes=8 * 1024 * 1024,
    )],
)
```

This sets an 8 MiB raw stdout/stderr budget for the entire Bash batch. The
extension supplies an optional hidden `shell_capture` dependency through the tool
context registry; it is never a model argument. Removing the extension restores
the ordinary buffered path. An authorized environment with a compatible executor
is still required: this installs no host shell executor or process permission.

Each command's streams go to two private temporary files shared by the batch,
with byte ranges preserving command boundaries. After execution, the
complete JSON batch is encoded incrementally into the result store. Large
results retain previews and a reference; small results return inline. Temporary
files close on success, failure and cancellation. Timeouts preserve bytes already
received. Commands after an exhausted batch budget are `not_executed`; exceeding
the current command's budget fails instead of reporting a complete result.

`max_capture_bytes` defaults to 1,000,000 raw bytes across the Bash batch when
incremental capture is active. The executor's `ProcessRequest.max_output_bytes`
is the remaining raw byte budget for each command. The default inline threshold
of 32 KiB is a separate host policy for how much serialized JSON goes directly
to the model. Raise `max_inline_bytes` to keep larger results inline.
`preview_bytes` sets the shared excerpt budget after offload and must fit within
the inline threshold. The shell preview reserves up to 64 bytes for the first
skipped command's stderr, then shares the remaining bytes among nonempty
channels in command order. A channel may have stored output even when its
preview is empty. `max_result_bytes` limits a stored artifact after encoding.
JSON escaping can expand content. Budget separately for per-call temporary
capture and the store's aggregate quota.

For bounded executor memory, implement
`ProcessExecutor.execute_stream(..., on_output=...)`. Await
`on_output("stdout", chunk)` or `on_output("stderr", chunk)` with byte chunks no
larger than 64 KiB, then return `ProcessResult(returncode)` with empty buffers.
The environment retains its permission, binding, isolation, abort and deadline
checks. The callback applies backpressure: adapters must not enqueue unbounded
pending callbacks. `execute_stream` is the required backend method; the base
`execute()` method is only a bounded collecting adapter for callers that need a
buffered `ProcessResult`.

Disk operations are awaited in workers. Cancellation joins an in-flight operation
before closing its files; it can wait for storage and leave a complete orphaned
result if publication completed. No reference is returned before publication.
Process adapters must terminate and reap children on cancellation and failures;
capture does not implement sandboxing.

For an asyncio-based backend, the helper `msgflux.runtime.drain_subprocess`
drains an **already launched and authorized** process:

```python
from msgflux.runtime import ProcessResult, drain_subprocess

async def collect_authorized_process(process, request, on_output, abort_signal):
    code = await drain_subprocess(
        process, on_output,
        max_output_bytes=request.max_output_bytes,
        timeout_seconds=request.timeout_seconds,
        abort_signal=abort_signal,
    )
    return ProcessResult(code)  # output was delivered through the callback
```

The backend must launch with stdout/stderr pipes and enforce its declared
workspace/network policies **before** this helper runs. Draining is concurrent
and bounded; timeout, cancellation, quota and sink failures trigger child cleanup.
On POSIX, `owns_process_group=True` additionally signals the process's group:
use it only when the backend launched that process with `start_new_session=True`.
Without it, only the direct child is signalled. Descendants escaping their group
require backend-level containment; neither this helper nor a local directory
workspace provides an OS sandbox. Invalid helper arguments are rejected before
taking cleanup ownership, so the launcher still owns the child in that case.

## Retrieve Complete Output from an Event

```python
from contextlib import closing
from msgflux.runtime import get_tool_result_reference

# Run this synchronous delivery function outside an async event loop.
def transmit_complete_output(event, results, authorize_result, send_chunk):
    if event.type != "tool.end":
        return
    reference = get_tool_result_reference(event.data.get("result"))
    if reference is None:
        return  # ordinary inline output
    authorize_result(reference.result_id)  # application check; raises on denial
    offset = 0
    with closing(results.iter_bytes(reference, chunk_size=65536)) as chunks:
        for chunk in chunks:
            send_chunk(reference.result_id, offset, chunk)
            offset += len(chunk)
```

`get_tool_result_reference()` accepts the generic offload descriptor, a typed
result or dictionary with `output_reference`, or a stored native/function tool
output item. Function outputs also retain the reference in internal metadata,
independently of their serialized model-facing text. Metadata is not sent as an
extra provider wire field.
It returns the validated `ToolResultRef`, or `None` for ordinary outputs, and
rejects malformed structured references. It does not parse free text, perform
I/O or authorize access. No host path needs to be sent to a client: the configured
store resolves the ID independently of its physical location.

The example uses application callbacks for authorization and transmission.
`send_chunk` must consume or await bounded delivery before the next chunk is read;
do not enqueue all chunks or join the complete content first. A remote UI asks
its authorized backend for this result, rather than opening a server-local path.
The backend can serve a file download, ranged reads or a separate chunk stream.
Chunk offsets are byte offsets, and the media type describes the stored document:
a Shell result is complete JSON, not raw stdout. Closing the iterator releases
file descriptors even when transmission fails.

These extra deliveries are owned by the application, not automatically published
as Agent execution events. `tool.end`, normal model feedback and checkpoints
remain compact. Reinserting a whole result into the Agent event queue would
defeat offload's retention benefit. References provide location-independent
identity, not a public download URL or a bearer permission.
