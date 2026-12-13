# Runtime

Runtime is the layer used to identify, resume, interrupt, and feed an agent
while it is executing.

The core pieces are:

| Piece | Purpose |
|-------|---------|
| `ExecutionScope` | Identifies the active execution with `thread_id`, `run_id`, and `namespace`. |
| `AbortSignal` | Carries local cancellation requests to the active runtime before safe interruption points. |
| `CheckpointStore` | Persists the agent snapshot so a run can resume. |
| `TaskStore` | Persists background task records, activity, outputs, and routing metadata. |
| `AgentInbox` | Holds pending messages, notifications, and control signals for the agent loop. |
| `AgentInboxStore` | Optional persistence boundary for the inbox. Without one, the inbox is in memory. |
| `SQLiteAgentBackend` | Shares four SQLite store connections across many durable Agent thread bindings. |

For a host that runs many durable Agents in one process, use the same
`agent_dir` for each Agent: new roots automatically share one process-wide
`SQLiteAgentBackend` and its four SQLite connections. Each Agent releases its
own registry reference at shutdown; the pool closes after the last Agent.
Alternatively, construct `SQLiteAgentBackend` explicitly and pass it through
`backend=` when the host needs direct lifecycle control. See
[Shared SQLite Backend](resources.md#shared-sqlite-backend) for the layout,
legacy compatibility, task isolation, cache target, and ownership rules.

## Workspace

An `AgentWorkspace` gives tools explicit access to files and command execution in the
same project. The local factory requires no context manager:

```python
import msgflux as mf
from msgflux.nn import Agent
from msgflux.tools.builtin import BashTool, ReadFileTool, ApplyPatchTool

workspace = mf.AgentWorkspace.local(".")
agent = Agent(
    name="main",
    model="openai/gpt-4.1-mini",
    workspace=workspace,
    tools=[ReadFileTool(), BashTool(), ApplyPatchTool()],
)
result = agent("Inspect README.md and propose a small improvement")
```

The factory uses the selected directory as virtual `/`. File paths and command
working directories share that mapping. Tools always use the injected workspace cwd. `workspace.with_cwd("src")` creates an independent
view without changing the original object. Local commands execute on the host;
the project mapping is not an operating-system sandbox.

To select a workspace for one invocation, pass it through an execution scope:

```python
scope = mf.ExecutionScope(
    workspace=mf.AgentWorkspace.local(".", read_only=True),
)
result = agent("Review the project without changing files", scope=scope)
```

An explicitly supplied scope workspace takes precedence over the Agent default.
The read-only factory permits reads and listings, rejects mutations, and has no
command executor. A workspace owns the maximum filesystem and process authority
for its backend; a live execution scope can narrow those grants. Scope permissions
for unrelated tools, such as `catalog.write`, remain independent. Nested runs
inherit the workspace driver and cannot replace it or expand its authority.

Pass a `PermissionSet` to `local()` to reduce its default authority, or to
`from_environment()` to configure an advanced workspace. An advanced workspace
with no explicit permissions has an empty ceiling:

```python
permissions = mf.PermissionSet(["filesystem.read"])
workspace = mf.AgentWorkspace.local(".", permissions=permissions)
```

This workspace permits reads while writes, listings, and process execution
remain unavailable even if a live scope requests them.

To give a child agent a narrower view of an existing workspace, use
`with_permissions()`. The child keeps the same workspace identity, cwd, and
environment, while its requested permissions are intersected with the parent's
permissions:

```python
parent_workspace = mf.AgentWorkspace.local(".")
child_workspace = parent_workspace.with_permissions(
    mf.PermissionSet(["filesystem.read"])
)
child_agent = Agent(
    name="reviewer",
    model="openai/gpt-4.1-mini",
    workspace=child_workspace,
    tools=[ReadFileTool()],
)
```

The child can read through the shared workspace and cannot add permissions the
parent does not have. A permission view borrows the parent's environment, so
closing it does not close the parent's connection. Permission limits govern
msgflux workspace operations; local commands still run on the host, and this
view does not create an operating-system sandbox.

For an invocation that may read only one file, restrict the scope using an exact
resource permission constructed by the workspace:

```python
workspace = mf.AgentWorkspace.local(".")
scope = mf.ExecutionScope(
    workspace=workspace,
    permissions=mf.PermissionSet(resources=[
        workspace.permission("README.md", "filesystem.read"),
    ]),
)
result = agent("Review README.md", scope=scope)
```

`permission()` resolves relative paths against the workspace cwd and describes a
resource grant; it does not grant access by itself. The workspace ceiling and
parent execution restrictions still apply.

### Explicit tool dependencies

Declare only the workspace dependency a tool needs:

```python
from msgflux import Hidden, AgentWorkspace, tool_config

@tool_config(runtime_inputs=["workspace"])
async def inspect_readme(*, workspace: Hidden[AgentWorkspace]) -> str:
    text = await workspace.aread_text("README.md")
    result = await workspace.arun(["git", "status", "--short"], timeout=10)
    return text + "\n" + result.stdout.decode()
```

The runtime injects the live workspace instance; the model does not see or fill
that parameter. Injection also propagates to background tools. Register this
function in the Agent's `tools` list to let the model inspect the README and Git
status using that project's workspace.

### Preparing a reviewed edit

The workspace owns an editor that resolves paths using the same cwd:

```python
proposal = workspace.editor.prepare_write("notes.txt", "Reviewed notes\n")
print(proposal.diff)
workspace.editor.apply(proposal)
```

This application example previews and explicitly applies an edit. Applying
rechecks the live permissions, resource identity and original file contents.
Builtin tools use the same editor during Agent approval and recovery. During an
active approval batch, the editor accepts only the exact reviewed proposal whose
approval was consumed; custom tools cannot apply an unrelated proposal.

The same object can be used directly by application code:

```python
workspace.write_text("notes.txt", "Initial notes\n")
workspace.edit_text("notes.txt", "Initial", "Updated")
print(workspace.read_text("notes.txt"))
result = workspace.run("git status --short", timeout=10)
```

These operations use one filesystem and executor. A string command runs through
Bash; a list or tuple runs as argv without shell parsing. Nonzero process exits
are returned in `result.returncode`; permission and validation failures raise.

| Methods | Purpose |
|---------|---------|
| `read_text`, `read_bytes` | Read a complete file with a byte limit (default: 1 MB). |
| `read_prefix`, `read_lines` | Read bounded prefixes or paginated text bytes. |
| `listdir`, `scandir` | List directory names or bounded entry metadata. |
| `write_text`, `edit_text`, `delete`, `mkdir` | Modify files or create/remove empty directories. |
| `supports_execution` | Reports whether a process executor is configured, independently of live permissions. |
| `run` | Execute a command with a deadline and bounded output. |
| `with_cwd`, `resolve` | Select a virtual working directory or resolve a path. |

`resolve(path)` keeps its default virtual-path behavior, resolving relative paths
under the workspace cwd. Pass `host_paths=True` only when translating a
host-absolute path from a model argument. Builtin workspace tools and queries do
this at their input boundary. For a local backend, an absolute path beneath its
host root becomes the corresponding virtual path; a path outside that root stays
a virtual path and never reads from elsewhere on the host. Memory and Docker
backends keep their existing virtual-path behavior. Filesystem and editor
operations already use virtual paths, so do not translate them a second time.

```python
from pathlib import Path
from msgflux import AgentWorkspace

root = Path("/project")
workspace = AgentWorkspace.local(root)
path = workspace.resolve(str(root / "notes.txt"), host_paths=True)
# path is "/notes.txt"
```

This maps the host-absolute alias under the local workspace root to its virtual
path; it does not create the file or grant access to it.

Each I/O method also has an async form prefixed with `a`, such as `aread_text`,
`awrite_text` and `arun`. File writes use cooperative comparison against the
reviewed contents; this does not provide a transaction against other host
processes. Paths reject traversal through `..`; local file access retains the
existing backend's symlink and hardlink restrictions.

Builtin mutation tools retain the approval preview and recovery mechanism
[described below](#write-edit-and-delete-tools-with-agent-previews). Custom tools
calling mutation methods during an active approval batch are rejected without a
reviewed proposal; use the builtin mutation tools for approval-managed changes.
Application calls outside such a batch do not create a confirmation UI.

For advanced setup, `AgentWorkspace.from_environment(environment, permissions=...)`
wraps an existing `ExecutionEnvironment` while keeping its backend and permission
checks. Its permission ceiling defaults to empty. The scope stores only
`workspace`; the environment is its internal execution driver. Tools declare
`workspace` for file and command access. Workspace handles are live runtime
resources and are not stored in checkpoints; supply the workspace again when
constructing an Agent after a process restart.


### Reconnecting after a process restart

Use an explicit registry when a local or Docker workspace must keep its resource
identity across application restarts. The registry belongs to the application;
store it outside the project that tools can edit:

```python
from pathlib import Path

from msgflux.runtime import (
    AgentWorkspace,
    LocalWorkspaceBackend,
    PermissionSet,
    SQLiteWorkspaceRegistry,
)

state_dir = Path.home() / ".msgflux"
root = Path(".").resolve()
registry = SQLiteWorkspaceRegistry(state_dir / "workspaces.sqlite3")
backend = LocalWorkspaceBackend(root, registry=registry)
workspace = await AgentWorkspace.open(
    backend,
    "project",
    permissions=PermissionSet(["filesystem.read", "filesystem.write"]),
    write_guarantee="cooperative_compare",
)
workspace.write_text("notes.txt", "Saved before restart\n")
await workspace.aclose()
registry.close()
```

This registers the selected root and retains its generation. Closing detaches
this binding; it leaves the files and registry entry available. Without a
registry, `LocalWorkspaceBackend` retains identities only during the lifetime of
that backend instance. `AgentWorkspace.local()` remains a convenient ephemeral
factory. The local backend in this example provides files; it does not add a
command executor.

After restarting the application, reconstruct the dependencies and request the
registered identity explicitly:

```python
registry = SQLiteWorkspaceRegistry(state_dir / "workspaces.sqlite3")
identity = registry.get("project")
workspace = await AgentWorkspace.reconnect(
    LocalWorkspaceBackend(root, registry=registry),
    "project",
    identity,
    permissions=PermissionSet(["filesystem.read"]),
    write_guarantee="cooperative_compare",
)
print(workspace.read_text("notes.txt"))
await workspace.aclose()
registry.close()
```

The new backend verifies the registered root and configuration before binding.
The permissions are supplied again by the application: the second example
allows reads and denies writes. Omitting `permissions` produces an empty
permission ceiling. The registry and checkpoint reference contain no credentials
or grants. The application owns the registry connection and closes it separately
from workspace bindings.

`reconnect()` also validates the selected cwd as an existing directory. Missing
resources, changed roots or configuration, unknown schemas and mismatched
identities fail without adopting a replacement. A directory fingerprint uses
POSIX device and inode information; it detects ordinary directory replacement
but does not establish protection against every inode-reuse or copied-filesystem
scenario. This remains host-trusted storage, not an operating-system sandbox.

Replacing an existing registration is an explicit host operation. Inspect its
immutable record with `registry.get_record(workspace_id)` and use
`registry.replace(..., expected_revision=record.revision)` with the verified new
resource fields. Replacement creates a new generation and rejects stale
revisions; old approval references do not authorize the new generation. Drain
commands and close all old bindings first: updating registry metadata does not
revoke live handles or stop processes. Reconstruct the backend after replacement.

Agent checkpoints record a versioned workspace reference with its identity and
cwd. Resuming the same nonterminal run requires a matching live workspace;
reconstruct it before calling the Agent with the saved thread/run IDs. This
check does not grant permissions or resume an external command. Starting a new
run can use a different workspace while retaining conversation history.

For Docker, pass the registry to `DockerWorkspaceBackend(root, image=..., registry=...)`
and use the same explicit `open()` / `reconnect()` lifecycle. Persistent Docker
workspaces require an immutable image ID (`sha256:` followed by the full hash)
or an image reference pinned by digest. Resolve a trusted, locally installed
image before registering; images are not pulled automatically. The configuration
fingerprint also includes the daemon socket identity, user, isolation policy and
limits. Replacing the daemon socket invalidates reconnection deliberately.

Workspace reconnection recovers files and compatible bindings. Docker commands
still use per-command containers, and local subprocess handles remain in memory.
An expired task lease does not prove an old command stopped. Reconcile uncertain
external work before replaying it; neither reconnection nor checkpoints promise
exactly-once command execution.

### Durable command evidence

When an Agent has a persistent checkpoint store, workspace commands record an
intent before launch and a receipt as the executor advances. Foreground receipts
live in the checkpoint's `runtime.extensions.command_receipts`. Background
commands use the existing task activity store as their canonical journal; they
do not create another queue or database. A receipt contains a host-generated
execution ID, workspace reference, run/task/tool ownership and backend resource
identity. Inherited environment variables and credentials are not serialized.

A persistent local workspace can explicitly enable host commands:

```python
from msgflux.runtime import SandboxRequirements

backend = LocalWorkspaceBackend(
    root, registry=registry, allow_processes=True,
)
workspace = await AgentWorkspace.open(
    backend,
    "local-commands",
    permissions=PermissionSet(["process.execute"]),
    requirements=SandboxRequirements(),
    write_guarantee="cooperative_compare",
)
```

This selects ordinary host process execution, without an operating-system
sandbox. The explicit process option participates in the workspace configuration
identity. Use the same option, requirements and current permissions when
reconnecting. The files-only default remains available.

Load a foreground receipt from host-controlled checkpoint storage and inspect
its resource through the reconnected workspace:

```python
from msgflux.runtime.workspace.receipts import decode_command_receipt

state = checkpoints.load_state("main", thread_id, run_id)
records = state["runtime"]["extensions"].get("command_receipts", [])
for record in records:
    receipt = decode_command_receipt(record)
    observation = await workspace.ainspect_command(receipt)
    print(receipt.execution_id, observation.classification, observation.reasons)
```

The example observes existing evidence; it does not launch the saved command.
Inspection reports `running`, `completed`, `unknown` or `blocked`. A local PID
requires matching boot and process-start identity. Missing local exit status
remains unknown, even when the PID has disappeared. Docker inspection checks the
exact container ID and ownership on the selected daemon; names and labels alone
do not authorize adopting or removing another container.

The host can request termination explicitly:

```python
observation = await workspace.aterminate_command(receipt)
```

Termination requires current process permissions and verified resource
ownership. Local termination additionally requires Python/kernel pidfd support;
without it, the executor reports blocked rather than signaling by PID alone.
It targets the recorded process leader. Descendants may remain alive, including
members of its original process group. An `unknown` result with a `missing`
resource means the leader is absent; it does not prove the command tree stopped.
Establish quiescence of any other external work before resuming an
interrupted Agent. Inspection and termination do not themselves append a tool
result to the saved conversation or make an unknown result safe to replay.

After inspecting effects and ensuring the worker **and its commands** have
stopped, commit host-confirmed tool output with a checkpoint revision check:

```python
from msgflux.runtime.workspace.reconciliation import reconcile_command_results

state = checkpoints.load_state("main", thread_id, run_id)
report = reconcile_command_results(
    checkpoints, "main", thread_id, run_id,
    expected_revision=state["_checkpoint"]["revision"],
    decision_id="review-command-1",
    decided_by="application-host",
    reason="Reviewed command outcome and confirmed quiescence",
    worker_stopped=True,
    results={receipt.tool_call_id: confirmed_tool_output},
    workspace=workspace,
)
```

`confirmed_tool_output` is the application's verified output in the original
tool's format; a truncated receipt excerpt is not automatically a complete
result. The function adds confirmed outputs and records an audited decision
without invoking tools or the model. Cover the unfinished tool batch required
by the saved checkpoint. Reusing a decision ID with the same inputs is
idempotent; changed inputs or stale revisions are rejected.

For a background Agent, additionally pass its `task_store` and `task_id`.
The checkpoint retains the host decision bound to exact execution IDs while
the task activity journal remains canonical command evidence. These databases
are not one transaction. For an executing protected batch, use the existing
`Agent.reconcile_approvals()` API to preserve its approval decisions and native
call/output pairs. For a background protected batch, follow approval reconciliation
with `reconcile_command_results()` to record the decision for its task execution
IDs. Reconciliation records observations; it never restores
permission grants.

Receipts keep bounded output excerpts. Foreground retention preserves unresolved
records and up to 64 resolved terminal records; background activities follow the
application's task-store retention policy. Recorded Docker commands use bounded
container logs and commit terminal evidence before routine container removal.
After a controller crash, surviving resources require explicit host cleanup.
Commands outside a durable Agent/task context retain their ordinary ephemeral
execution behavior.

A command intent and an external effect are not one transaction. Recovery
refuses unresolved command evidence, including a terminal receipt whose tool
output has not reached the conversation checkpoint. Reconcile the saved result
before resuming; there is no automatic command retry or live pipe attachment.

## Execution Scope

Use `ExecutionScope` when you need stable runtime identity.

```python
import msgflux as mf
import msgflux.nn as nn

agent = nn.Agent(
    name="incident_analyst",
    model=mf.Model.chat_completion("openai/gpt-4.1-mini"),
)

scope = mf.ExecutionScope(
    thread_id="warehouse_incident_42",
    run_id="initial_analysis",
)

incident_log = """
09:02 - Scanner A stopped sending inventory updates.
09:07 - Orders continued to reserve stock from the last known snapshot.
09:18 - Operations restarted Scanner A; queued updates began arriving.
09:23 - Two orders were found with overlapping reservations for SKU-1842.
09:31 - New reservations were paused for SKU-1842.
"""

result = agent(
    "Identify the likely failure sequence, customer impact, and next actions "
    f"from this incident log:\n{incident_log}",
    scope=scope,
)
```

- `thread_id`: identifies the conversation thread. In a chat UI, this is the
  conversation id. In a workflow, it is the root workflow id. Every execution
  that should share history and durable context should keep the same
  `thread_id`.
- `namespace`: identifies the component that owns runtime state. For agents,
  msgFlux uses the agent module name as the effective namespace.
- `run_id`: identifies one resumable execution inside that thread. For a root
  agent this usually means one turn, command, or workflow step. For a
  background subagent, it is the task id. Reusing the same `run_id` means "try
  to resume this execution"; using a new `run_id` means "start new work in the
  same conversation". A subagent uses its own `thread_id`; parent/root lineage
  is carried separately by `parent_run_id` and `root_run_id`.

If no scope is passed, msgFlux generates runtime identifiers:

```text
thread_id = generated thd_<uuid>
namespace = default_namespace
run_id = generated run_<uuid>
```

These generated IDs are convenient local fallbacks. They are correct for
one-off calls, but they are not enough for recovery after a process restart. If
you need durability, provide the same `thread_id` and `run_id` again when
re-dispatching the work.

Resolution prefers explicit values, then existing message state, then inherited
runtime context, and only then generates a fallback. Omit an ID when you want
msgFlux to inherit it from the current context; pass an ID when you want to
force a specific execution identity.

## Checkpointing

Use a checkpoint store when a run should resume after a pause, interruption,
process restart, or tool-driven continuation. `ExecutionScope` provides the
checkpoint identity; `CheckpointStore` persists the execution state associated
with that identity.

You can bind the store directly to the agent:

```python
import msgflux as mf
import msgflux.nn as nn

checkpoint_store = mf.Store.checkpoint(
    "sqlite",
    path=".msgflux/checkpoints.sqlite3",
)

agent = nn.Agent(
    name="incident_analyst",
    model=mf.Model.chat_completion("openai/gpt-4.1-mini"),
    checkpoint_store=checkpoint_store,
)

scope = mf.ExecutionScope(
    thread_id="warehouse_incident_42",
    run_id="initial_analysis",
)

incident_log = """
09:02 - Scanner A stopped sending inventory updates.
09:07 - Orders continued to reserve stock from the last known snapshot.
09:18 - Operations restarted Scanner A; queued updates began arriving.
09:23 - Two orders were found with overlapping reservations for SKU-1842.
09:31 - New reservations were paused for SKU-1842.
"""

result = agent(
    "Identify the likely failure sequence, customer impact, and next actions "
    f"from this incident log:\n{incident_log}",
    scope=scope,
)
```

Alternatively, provide the same store through `execution_context(...)`. The
task and identity values remain the same; the context supplies the scope to the
agent call:

```python
import msgflux as mf
import msgflux.nn as nn

checkpoint_store = mf.Store.checkpoint(
    "sqlite",
    path=".msgflux/checkpoints.sqlite3",
)

agent = nn.Agent(
    name="incident_analyst",
    model=mf.Model.chat_completion("openai/gpt-4.1-mini"),
)

scope = mf.ExecutionScope(
    thread_id="warehouse_incident_42",
    run_id="initial_analysis",
)

incident_log = """
09:02 - Scanner A stopped sending inventory updates.
09:07 - Orders continued to reserve stock from the last known snapshot.
09:18 - Operations restarted Scanner A; queued updates began arriving.
09:23 - Two orders were found with overlapping reservations for SKU-1842.
09:31 - New reservations were paused for SKU-1842.
"""

with mf.execution_context(scope=scope, checkpoint_store=checkpoint_store):
    result = agent(
        "Identify the likely failure sequence, customer impact, and next actions "
        f"from this incident log:\n{incident_log}"
    )
```

`ExecutionScope` carries identity; it does not store runtime resources. The
context manager propagates both the scope and resources such as
`checkpoint_store`, `task_store`, and `agent_inbox` to nested runtime calls.

`Agent(checkpoint_store=...)` and
`execution_context(checkpoint_store=...)` accept the same `CheckpointStore`
abstraction. If both are provided, the store bound directly to the agent takes
precedence over the store inherited from the execution context.

Revisioned stores keep a `_checkpoint` envelope with a schema version,
monotonic revision, branch identity, active head item, and extension state.
Commits may provide `expected_revision`; stale writers are rejected atomically
and their state and event are not persisted. Existing snapshots without this
envelope remain readable and acquire revision `0` on their next revisioned
commit. Forks start a new root branch and retain the source namespace, run,
branch, and head in `_checkpoint.fork_of` for provenance.

Inside the call, the agent resolves the effective scope first. It then uses the
active checkpoint store to load or save state under the effective
`(namespace, thread_id, run_id)` key.

??? tip "Available checkpoint stores"

    - `mf.Store.checkpoint("in_memory")`
    - `mf.Store.checkpoint("sqlite", path=".msgflux/checkpoints.sqlite3")`

When you call an agent with a `scope.run_id`, msgFlux first checks whether a
checkpoint already exists for `(namespace, thread_id, run_id)`.

Resume behavior:

- `running`: resumed from the saved snapshot.
- `paused`: resumed from the saved snapshot.
- `failed`: resumed from the saved snapshot. This is the primary recovery path
  after a provider, tool, process, or infrastructure failure.
- `completed`: not resumed.
- `interrupted`: not resumed.

On resume, the new task input is ignored and the saved interaction timeline
continues from the checkpointed state. `vars` is deliberately not part of
`ChatMessages` or the checkpoint: the current call supplies it as an ordinary
dictionary. This is intentional—the retry restores the same execution instead
of adding another user message. Use the same `thread_id` with a new `run_id`
when you want to continue the conversation with fresh input.

With checkpointing enabled, the Agent publishes a completed turn to its
in-memory history after the final checkpoint succeeds. If that write is
rejected and failure settlement succeeds, the saved turn is `failed` and can
resume with the same `run_id`. Tool results
already saved in that snapshot remain available on resume; the Agent does not
replay those tool calls. A tool effect that happened without a saved result
still requires reconciliation, as described above.

Checkpoint conversation history is stored as a mapping whose `items` value is
a list of message-item mappings. Missing or empty history remains valid, but an
explicitly malformed history is rejected before the Agent resumes or continues
the thread, so it cannot silently replace the saved timeline with an empty one.

### Interaction timeline

`ChatMessages` persists one provider-neutral timeline. Messages, reasoning,
tool calls, tool results, and turn lifecycle events are all ordered items in
that timeline; there is no second copy of turn inputs, assistant output, vars,
or response type.

Each model response may also annotate its final generated item with model audit
metadata produced by the LM: `provider`, `model_id`, `api_mode`, and
`reasoning_effort` when it was used. The same item retains the minimal usage
counters `input_tokens`, `output_tokens`, and `cached_input_tokens` when the
provider reports them. Derived totals, cache percentages, costs, and the raw
provider payload are not checkpointed. These metadata annotations are for
inspection and are not sent back to the model provider.

To change reasoning effort during a conversation, publish an inbox update before
the next model request:

```python
agent.agent_inbox.set_reasoning_effort("high")
answer = agent("Analyze the failure modes.", messages=history, scope=scope)
print(agent.get_reasoning_effort(messages=history))  # "high"
```

The inbox keeps the latest pending effort update. The Agent records it as a
`model_configuration` item in `ChatMessages`, and the checkpoint persists that
item at the point where the update takes effect. Before a new turn's first
model request, it precedes that turn's user message; during a turn, it follows
the model output already produced. The update is not rendered as a user or
system message. The model response's audit metadata records the effective
effort alongside its provider and model ID. Restoring the checkpoint preserves
the update for later turns.

For supported OpenAI Responses models in the GPT-6 family, the provider sends
the item as `configuration_update` and keeps the original request-level effort
stable. An update before the first response sets the request-level baseline
instead. Other models that accept reasoning effort use the updated request
parameter. Each later round reads the latest update from the restored history,
so it continues using that value until another update arrives. The model's
constructor setting remains the default for histories without an update.
Changing the request parameter may reduce prompt cache reuse. Cache reuse
also depends on the shared prompt prefix and provider caching rules.

`agent.get_reasoning_effort(messages=history)` reads the latest durable update
in that conversation. After a checkpointed run, use
`agent.get_reasoning_effort(scope=scope)` to read its saved state; omitting both
arguments uses the thread currently bound to the Agent inbox when available.
With no update, the method returns the model's constructor setting, or `None`
when the model does not support reasoning effort. An inbox signal remains pending
until the Agent drains it before a model request.

### Recover the last model used

The checkpoint store can report the identity of the model that produced the
latest recorded response. This is useful when showing a model choice before
continuing a thread:

```python
model = checkpoint_store.get_last_model_metadata(namespace, thread_id)
# Example: {"provider": "openai", "model_id": "gpt-5.4", "api_mode": "responses"}

if model is not None:
    alias = gateway.find_model_name(**model)
    # Present `alias` to the user; pass their selection as `model_preference`.
    if alias is not None:
        next_scope = mf.ExecutionScope(thread_id=thread_id, run_id="follow_up")
        answer = agent("Continue", scope=next_scope, model_preference=alias)
```

Pass `run_id` as the third argument to inspect a specific run. An Agent with a
checkpoint store also exposes `agent.get_last_model_metadata(scope=scope)`.
The result contains `provider`, `model_id`, and `api_mode` when recorded; it
returns `None` for a missing or unaudited latest response. `find_model_name`
returns `None` if that identity is absent from the gateway and raises
`ValueError` if multiple deployments match. The user chooses the alias to
resume with; the Agent does not change the gateway selection automatically.
An explicit `model_preference` also takes precedence when resuming the same
run. The checkpointed `model_configuration` items remain the source of effort
updates for subsequent requests.

Turn events are `start`, `pause`, `resume`, `complete`, `fail`, and
`interrupt`. The `messages.turns` property is a calculated view of those
events, not additional persisted state. This means a failed or paused turn can
resume without duplicating its messages.

An unfinished `ModelStreamResponse` temporarily owns the `ChatMessages`
instance supplied to that run. Finish or abort the stream before starting a
second run with the same object. msgFlux rejects overlapping use instead of
allowing an older stream finalizer to overwrite newer messages. If application
code mutates the history directly while the stream is open, the completed
stream can still be saved to its own checkpoint, but it will not replace the
newer in-memory timeline.

Every occurrence has a stable `item_id`, even when two items have identical
content. Use that identity to create an append-only branch at an exact history
boundary. For example, fork immediately after the first completed turn:

```python
state = checkpoint_store.load_state(namespace, thread_id, run_id)
first_complete = next(
    item
    for item in state["messages"]["items"]
    if item.get("type") == "turn" and item.get("event") == "complete"
)

forked = checkpoint_store.fork_run(
    namespace,
    source_thread_id=thread_id,
    source_run_id=run_id,
    target_thread_id=f"{thread_id}_review",
    target_run_id=f"{run_id}_review",
    at_item_id=first_complete["item_id"],
    position="at",
    status="paused",
)
```

Use `position="before"` to exclude the selected item itself. The store rejects
a boundary inside an active turn or between a tool call and its output. History
alternatives use explicit forks. Conversation compaction also remains
append-only: it records a complete model-visible view at a completed-turn
boundary without rewriting existing items. See
[Conversation Compaction](compaction.md) for configuration and replay behavior.

For background subagents, the task id is used as the subagent `run_id`. Reusing
that task id resumes or continues the same subagent. Creating a new task id
starts a separate subagent execution with its own conversation identity.

The checkpoint store can also be used directly when you need to inspect or
manage durable runs outside the agent loop. The lookup key is always
`(namespace, thread_id, run_id)`. For an agent, `namespace` is normally the
agent name:

```python
namespace = "incident_analyst"
thread_id = "warehouse_incident_42"
run_id = "initial_analysis"

state = checkpoint_store.load_state(namespace, thread_id, run_id)
print(state["status"] if state else "missing")
```

List recent runs for a thread:

```python
runs = checkpoint_store.list_runs(namespace, thread_id, limit=10)
for run in runs:
    print(run["run_id"], run["status"], run["updated_at"])
```

Find runs that may still need recovery:

```python
incomplete = checkpoint_store.find_incomplete_runs(namespace, thread_id)
```

Load the newest checkpointed run in a thread. This is useful when the caller
has a `thread_id` but did not persist the latest `run_id` separately:

```python
latest = checkpoint_store.load_latest_run(namespace, thread_id)
```

Fork a complete checkpoint into a new thread/run. Omitting `at_item_id` copies
the whole state while preserving the original run:

```python
state = checkpoint_store.load_state(
    namespace,
    "warehouse_incident_42",
    "initial_analysis",
)
second_turn_start = next(
    item
    for item in state["messages"]["items"]
    if item.get("type") == "turn"
    and item.get("event") == "start"
    and item.get("index") == 1
)

forked = checkpoint_store.fork_run(
    namespace,
    source_thread_id="warehouse_incident_42",
    source_run_id="initial_analysis",
    target_thread_id="warehouse_incident_42_review",
    target_run_id="initial_analysis_review",
    status="paused",
)
```

To fork a prefix instead, pass the stable `item_id` and choose whether that
occurrence is included:

```python
forked = checkpoint_store.fork_run(
    namespace,
    source_thread_id="warehouse_incident_42",
    source_run_id="initial_analysis",
    target_thread_id="warehouse_incident_42_review",
    target_run_id="before_second_turn",
    at_item_id=second_turn_start["item_id"],
    position="before",
)
```

Delete a single run when it is no longer needed:

```python
deleted = checkpoint_store.delete_run(namespace, thread_id, run_id)
```

Clear a broader set of checkpoints:

```python
removed = checkpoint_store.clear(namespace=namespace, thread_id=thread_id)
```

Stores also expose low-level event methods for append-only audit entries:

```python
checkpoint_store.append_event(
    namespace,
    thread_id,
    run_id,
    {"type": "operator_note", "message": "Reviewed by support lead."},
)

events = checkpoint_store.load_events(namespace, thread_id, run_id)
```

## Agent Inbox

`Agent` creates a memory-backed inbox by default:

```python
agent = nn.Agent(
    name="policy_assistant",
    model=mf.Model.chat_completion("openai/gpt-4.1-mini"),
)

agent.agent_inbox.store
# InMemoryAgentInboxStore(...)
```

When you instantiate `AgentInbox` directly, pass a store. Direct inbox creation
without a store raises an error, because the inbox needs a persistence boundary
to queue and drain notifications. Use an explicit store when pending messages
and control signals should survive process restarts or be shared by inbox
handles created in different places:

```python
inbox_store = mf.Store.agent_inbox(
    "sqlite",
    path=".msgflux/inbox.sqlite3",
)
agent_inbox = mf.AgentInbox(store=inbox_store)

agent = nn.Agent(
    name="policy_assistant",
    model=mf.Model.chat_completion("openai/gpt-4.1-mini"),
    agent_inbox=agent_inbox,
)
```

You can also provide the inbox through runtime context instead of binding it to
the agent instance:

```python
scope = mf.ExecutionScope(
    thread_id="refund_conversation_42",
    run_id="refund_summary_01",
)
agent_inbox.bind_scope(scope, namespace="policy_assistant")

with mf.execution_context(scope=scope, agent_inbox=agent_inbox):
    agent("Summarize this policy: Returns are accepted within 30 days.")
```

Use a stable `thread_id` for any workflow that expects inbox delivery across
multiple turns, tools, or background tasks. If no scope is provided, msgFlux
generates fallback `thread_id` and `run_id` values for local execution. Those
generated identifiers are valid runtime keys, but another producer cannot
reliably target the same inbox unless it uses the same scope.

??? tip "Available inbox stores"

    - `mf.Store.agent_inbox("in_memory")`
    - `mf.Store.agent_inbox("sqlite", path=".msgflux/inbox.sqlite3")`

You can also instantiate concrete classes directly, but the `Store` factory is
the preferred public interface for application code.

Bind an inbox to a runtime identity when you want to write to the same pending
message queue that an agent will drain:

```python
scope = mf.ExecutionScope(thread_id="refund_conversation_42", run_id="refund_summary_01")

agent_inbox = mf.AgentInbox(store=inbox_store)
agent_inbox.bind_scope(scope, namespace="policy_assistant")

agent("Summarize this policy: Returns are accepted within 30 days.", scope=scope)
```

Binding an inbox to another run on the same thread moves its pending notifications
to that run. Notifications under an active lease stay in their source run.
Notifications without a dedupe key are carried forward. When both
scopes contain the same dedupe key, the destination notification is retained, so
an older queued update cannot replace a value already set for the new run.

Use `fork(...)` to create another handle over the same store with a different
runtime key. This is useful when a root agent launches child work but you still
want a shared store:

```python
child_inbox = agent_inbox.fork(
    owner="research_agent",
    namespace="research_agent",
    run_id="task_123",
)
```

### Inspecting And Rendering Inbox Items

The Agent acknowledges delivered notifications only after their checkpoint is
saved. If checkpoint persistence fails, it releases the notification leases for
retry. An ordinary failure while releasing those leases is attached as a note
to the checkpoint error; it does not hide a revision conflict or trigger another
checkpoint write. A failed release leaves the notification pending under its
existing lease until release is retried or that lease expires.

With checkpointing enabled, a pause or interrupt receipt and its terminal turn
event are published to the caller's history only after persistence succeeds.
If that write fails, retrying with the same `ChatMessages` still observes the
pending control; an uncommitted receipt cannot silently consume it.
If a pre-end hook propagates a control signal or cancellation before that write,
the Agent releases the notification lease so an immediate retry can receive it.

`peek()` reads pending notifications without removing them:

```python
pending = agent_inbox.peek()
```

`drain()` reads and clears the pending notifications for the current inbox key.
The key includes the agent namespace and `thread_id`, so notifications for one
conversation are not drained by another conversation:

```python
notifications = agent_inbox.drain()
```

If you used `peek()` and processed only some items, acknowledge them explicitly
by id:

```python
agent_inbox.ack([notification.notification_id for notification in notifications])
```

`render_messages(...)` converts inbox items into provider-ready chat messages.
System notifications become a `system` message, while incoming user messages
become a `user` message:

```python
messages = agent_inbox.render_messages(notifications)
```

`render(...)` is a convenience wrapper: it returns `None` for an empty list, one
message dict for a single rendered message, or a list when multiple messages are
needed:

```python
rendered = agent_inbox.render(notifications)
```

### Sending Messages While The Agent Is Running

To feed a running agent, write an incoming user message to the same inbox. The
agent drains the inbox before each provider call and after tool calls. Before
normally completing a run, it also checks for accepted user content. If a message
arrived during the last generation, the Agent preserves that answer, delivers
the message through the ordinary checkpoint/receipt path, and requests another
response in the **same run**. It does not cancel the current generation or move
the message to another run.

Inbox publication and closure are atomic within the store. Once normal
finalization starts, `user_message()` and `message()` raise
`AgentInboxClosedError` from `msgflux.runtime.agent_inbox`; the service reports
that condition as `ServiceBusyError` (HTTP 409). Existing inbox forks and
independent SQLite connections observe the same gate. Task, control, and model
configuration notifications remain publishable but do not by themselves start
another generation.

Explicit pause, interruption, budgets, guards, direct tool results, and handoffs
retain their stopping behavior. They do not trigger extra generation merely
because input is pending. A failed final checkpoint preserves accepted input;
a validated same-run resume reopens the gate before continuing. If a notification
hook defers the pending input, or another consumer holds its claim, the Agent
pauses rather than repeatedly calling the model without delivering it.

Streaming consumers receive subsequent generations through the same response.
Event observers see each assistant message boundary, followed by a single
terminal `run.end`. When output hooks require buffering or transformation, the
observer retains the final presentation boundary without exposing unprocessed
intermediate answers. The final result is the last answer; preceding answers remain
in the checkpoint history. Run-end hooks execute only for final settlement.

Custom `AgentInboxStore` adapters must implement `open_user_messages()` and
`close_user_messages()` and coordinate the latter with incoming-content
publication using the same transaction or lock. The memory and SQLite stores
provide this guarantee; a separate read followed by a write is insufficient.

```python
inbox_store = mf.Store.agent_inbox("sqlite", path=".msgflux/inbox.sqlite3")
agent_inbox = mf.AgentInbox(store=inbox_store)
scope = mf.ExecutionScope(thread_id="refund_conversation_42", run_id="refund_summary_01")
agent_inbox.bind_scope(scope, namespace="policy_assistant")

agent = nn.Agent(
    name="policy_assistant",
    model=mf.Model.chat_completion("openai/gpt-4.1-mini"),
    agent_inbox=agent_inbox,
)

# In one thread/task:
agent(
    "Draft a two-sentence reply using this policy: Returns are accepted within 30 days.",
    scope=scope,
)

# In another thread/task while the agent is still processing:
agent_inbox.user_message("Keep the reply under 50 words.")
```

The model receives the message as a synthetic user block:

```xml
<incoming_user_message>
Keep the reply under 50 words.
</incoming_user_message>
```

If the writer does not have the `agent` object, create another inbox with the
same store and execution key:

```python
store = mf.Store.agent_inbox("sqlite", path=".msgflux/inbox.sqlite3")
scope = mf.ExecutionScope(thread_id="refund_conversation_42", run_id="refund_summary_01")

external_inbox = mf.AgentInbox(
    store=store,
    namespace="policy_assistant",
    thread_id=scope.thread_id,
    run_id=scope.run_id,
)

external_inbox.user_message("Ask for the latest invoice number before deciding.")
```

If the pending user messages become stale, clear only those messages while
preserving runtime notifications and control signals:

```python
removed = external_inbox.clear_user_messages()
print(f"Removed {removed} pending user message(s).")
```

To attach metadata to a new user message, use the dedicated method:

```python
external_inbox.user_message(
    "Keep the reply under 50 words.",
    metadata={"origin": "chat-ui"},
)
```

### Images and described conversation messages

`user_message()` also accepts a non-empty list of canonical text/image blocks.
Use `ChatBlock.image()` with an HTTP(S) URL or an image data URI:

```python
from msgflux.utils.chat import ChatBlock

external_inbox.user_message([
    ChatBlock.text("Please inspect this screenshot."),
    ChatBlock.image("https://example.com/screenshot.png", detail="low"),
])
```

This publishes an ordinary incoming user message containing both text and an
image. Image-only messages are supported too. The inbox stores and forwards
blocks; it does not download URLs, read host paths or decode images. To publish
local bytes already obtained through authorized access, the publisher can use
`Image(image_bytes)()` from `msgflux.data.types` to prepare an image block.
Only text and images are supported here, not audio, video or arbitrary provider
payloads. Actual image support depends on the selected model/provider.

Use `message()` for content that should arrive as role `user` without claiming
to be a new message from the human user:

```python
external_inbox.message(
    [ChatBlock.image("https://example.com/chart.png")],
    description="Image produced by the referenced tool call.",
    source="render_chart",
    ref="call_123",
)
```

The resulting message contains a short `incoming_message` text wrapper with
the source, reference and description, followed by the image and closing text.
It does not use `incoming_user_message`. Source and reference are also retained
in history metadata. These labels document provenance; they do not authenticate
publishers or grant authority. Descriptions and text are escaped, and role is
always `user`, never a publisher-controlled system role.

Inside a tool, the existing notification handle can publish the same content:

```python
from msgflux.tools import Hidden, ToolLibraryHandle
from msgflux.tools.config import tool_config

@tool_config(runtime_inputs=["handle"], retry=False)
def show_chart(*, handle: Hidden[ToolLibraryHandle]) -> str:
    """Attach a chart to the next model turn."""
    handle.get_notification().message(
        [ChatBlock.image("https://example.com/chart.png")],
        description="Chart attached by this tool call.",
    )
    return "The image follows as a user-role message."
```

The handle supplies its source and reference: a tool-call ID for foreground
calls, or the existing task reference for background tools. Foreground delivery
follows the tool results, before the next provider request. Multiple described
or multimodal conversation messages retain their relative inbox order; system
notifications retain their existing separate rendering. Background publication
is delivered at the next inbox drain, not synchronized with a future task result.
`clear_user_messages()` removes user-origin text/images but preserves described
messages and runtime signals.

Memory and SQLite stores use the existing claim/receipt/ack mechanism for these
messages. Checkpoints preserve the image blocks; URL references are not immutable
snapshots and data URIs increase storage size. This increment does not add an
artifact store or make publication atomic with external tool effects. It also
does not delegate to a vision model: the main agent/application must explicitly
choose delegation when needed. No native multimodal tool-output support is
required, but multimodal user-message support still is.

### Control Messages

Control messages interrupt execution at safe provider boundaries.

```python
agent_inbox.pause(reason="Wait for user approval.")
agent_inbox.interrupt(reason="Operator interrupted the run.")
```

Behavior:

- `pause` raises `TaskPauseRequestedError` and checkpoints the run as `paused`
  when a checkpoint store is configured.
- `interrupt` raises `TaskInterruptRequestedError` and checkpoints the run as
  `interrupted` when a checkpoint store is configured.
- A control published during the final model response is observed before normal
  completion, so it stops that run instead of carrying into a later run. The
  control does not start an additional generation.
- Unknown control commands remain normal system notifications.

For a persistent writer:

```python
external_inbox.pause(reason="Need human review before continuing.")
```

### Recoverable Inbox Delivery

Inbox delivery uses a short lease while an Agent transforms and persists a
notification. A claimed notification is acknowledged after the Agent
checkpoint succeeds. If a hook fails or the process stops before that point,
the lease expires and another execution can claim the notification again.

You can use the explicit operations when integrating a worker or external
consumer:

```python
claimed = agent_inbox.claim(lease_seconds=30)
try:
    # Process the notifications and persist the resulting Agent state.
    agent_inbox.ack(item.notification_id for item in claimed)
except BaseException:
    agent_inbox.release()
    raise
```

Claims coordinate separate inbox views and SQLite connections. Acknowledging
a notification is safe to repeat by its notification ID; external tools still
eed their own idempotency keys because the framework cannot make an external
side effect exactly once across a process crash.

### System Notifications

Non-user inbox items are delivered as compact system notifications:

```python
agent_inbox.publish(
    {
        "source": "policy",
        "status": "policy_update",
        "metadata": {"policy": "Returns are accepted within 30 days."},
    }
)
```

The model receives:

```xml
<notification source="policy" status="policy_update" policy="Returns are accepted within 30 days."/>
```

Use `user_message(...)` for new user turns. Use a machine-friendly source such
as `policy`, `task`, or `operator` for state that is not a direct user request.

### Copy task and inbox records

`TaskProgress`, `TaskActivity`, `TaskRecord`, `AgentNotification` and
`AgentControlMessage` are now `msgspec.Struct` types. Use
`msgspec.structs.replace` in place of `dataclasses.replace` and call
`to_dict()` for a detached snapshot. Control messages keep their fields
frozen. Task records and notifications remain mutable.

```python
from msgspec.structs import replace

from msgflux.runtime.agent_inbox import AgentNotification

event = AgentNotification("n1", "task", metadata={"steps": ["read"]})
completed = replace(event, status="completed")
snapshot = completed.to_dict()
snapshot["metadata"]["steps"].append("write")

assert event.status is None
assert completed.status == "completed"
assert completed.metadata["steps"] == ["read"]
```

The replacement shares nested metadata with the original notification.
Editing the snapshot's list leaves both notifications unchanged. A task
snapshot also expands its progress record into a dictionary.

## Live authority

`ExecutionScope` carries optional `principal` identity and immutable
`PermissionSet` grants. These belong to the generic runtime, not to the model's
messages or Agent variables.

```python
from msgflux.runtime import ExecutionScope, PermissionSet, execution_context

scope = ExecutionScope(
    principal="user:42",
    permissions=PermissionSet(["filesystem.read"]),
)
with execution_context(scope=scope):
    # Nested modules inherit filesystem.read, but cannot add filesystem.write.
    result = system(input_data)
```

This example grants an exact capability at the trusted application entry point.
An explicit child PermissionSet is intersected with the parent; an empty set
removes all grants. Nested executions cannot change principal. Omitted child
permissions inherit the parent's grants. Concurrent root executions are isolated.

`scope.to_dict()` serializes execution identity only, excluding principal and
grants. Restoring a checkpoint never restores authority: the application must
supply current grants on resume. Capability names have no wildcard semantics.
These grants are authorization metadata, not an operating-system sandbox.

## Approval journal (experimental)

`Store.approval(...)` records host-created approval requests and decisions. The
store alone does not pause or execute tools. To connect it to Agent checkpoints,
use [Agent approvals](#agent-approvals-experimental) below. Neither API adds
capabilities to the caller's live authority.

Available providers are `in_memory` (process-local) and `sqlite` (persistent,
including independent worker processes). Both use the same transition rules.

```python
import time
from uuid import uuid4

from msgflux.data.stores import Store
from msgflux.runtime import ApprovalBinding, ExecutionScope, PermissionSet, execution_context

store = Store.approval("sqlite", path=".msgflux/approvals.sqlite3")
request_id = uuid4().hex
binding = ApprovalBinding.from_call(
    namespace="catalog", thread_id="thread:42", run_id="run:1",
    principal="user:42", tool_call_id="call:1", tool_name="update_catalog",
    tool_revision="implementation:v1", policy_version="policy:v1",
    arguments={"sku": "ABC", "quantity": 3},
    resources={"catalog_id": "warehouse:1"},
    required_permissions=("catalog.write",),
)

try:
    requested = store.request(
        binding, request_id=request_id, expires_at=time.time() + 300,
    )
    pending = store.pending("catalog", "thread:42", "run:1")

    # Only after authenticating the reviewer and receiving their actual decision:
    decided = store.decide(
        "catalog", request_id, approved=True, decided_by="reviewer:7",
        feedback="Publish exactly this entry; I will review the result.",
    )

    # The host must recompute the binding from the current invocation and policy.
    # This example retains the same binding because neither has changed.
    with execution_context(scope=ExecutionScope(
        namespace="catalog", thread_id="thread:42", run_id="run:1",
        principal="user:42", permissions=PermissionSet(["catalog.write"]),
    )):
        receipt = store.consume(request_id, binding=binding)

    audit = store.events("catalog", request_id)
finally:
    store.close()
```

This example creates a five-minute request, records a host-authenticated decision,
and consumes it once. It deliberately performs no external action. The journal
contains the `pending`, `approved`, and `consumed` revisions. A second consumption
raises `ApprovalConflictError`, even from another process. `approved=False`
records a terminal denial. Both decisions accept optional
`feedback: str | None = None`: at most 4096 input characters, whitespace-trimmed;
empty or non-string values are invalid. The journal and its audit event persist
the normalized feedback, so treat comments as stored history/audit data—not as
redacted or nonsecret—and protect access to those stores. Reviewer identity
(`decided_by`) is host-controlled. Repeating the same request ID and
binding/deadline or the same decision/reviewer/normalized feedback is idempotent,
even with a stale expected revision; changed feedback after a decision settles
conflicts.

### Binding and authority

Bindings include execution identity, principal, tool-call identity, a host-owned
implementation revision, policy version, required capabilities, and SHA-256
digests of canonical public arguments and resource constraints. Any change needs
a new request; a request cannot be reused in another run or namespace. Argument
objects must contain JSON values with string keys: custom objects, tuples, and
non-finite numbers are rejected. Dictionary order does not change the digest.

The journal does not store original arguments, resource values, injected runtime
inputs, or a copy of the live grants. Keep invocation data in appropriately
protected application state when it is needed for review or resumption. Digests
are not encryption and may reveal low-entropy values through guessing; restrict
database access and avoid sensitive text in identifiers.

`consume` compares the supplied binding with the stored request and checks the
live principal, namespace, thread/run, and required capabilities. Approval alone
never widens authority. The host must recompute current arguments, resource
constraints and policy/implementation versions, authenticate reviewers, authorize
access to the journal, and enforce actual resource or sandbox restrictions.
Do not expose `decide` directly as a model tool or accept reviewer identity from
an unauthenticated request.

### Expiration, recovery, and async calls

Deadlines use absolute Unix seconds. `get`, `pending`, decision and consumption
operations record expiration when they encounter an elapsed pending/approved
request; no timer or background sweeper is installed. A recorded expiration
cannot be reversed by a clock rollback. The host owns clock correctness.
`ApprovalExpiredError` is a subclass of `ApprovalConflictError`.

SQLite commits the current record and its append-only audit revision in one
transaction. Reopening the database preserves decisions and used requests.
`pending` is a polling view, not a gap-free, atomic watcher snapshot; audit
revisions are per request, not cursors for the global execution stream. There is
no automatic journal retention or deletion policy in this API.

All operations have async counterparts: `arequest`, `aget`, `apending`, `adecide`,
`aconsume`, `aevents`, and `aclose`. They run storage operations in worker threads
and preserve execution context. For example, within the same live scope:

```python
receipt = await store.aconsume(request_id, binding=current_binding)
```

Use this **instead of** synchronous consumption for that request. It performs
the same binding and live-authority checks and does not execute the tool.

!!! warning "Consumption is not exactly-once execution"
    Cancelling an async wait does not undo an already committed transaction.
    A crash after consumption but before an external action leaves the request
    consumed. Do not automatically execute or retry an action merely because a
    record says `consumed`: external idempotency or reconciliation is still
    required. This API neither coordinates an Agent checkpoint transaction nor
    deduplicates every invocation across different approval request IDs.

## Agent approvals (experimental)

Pass `AgentApprovals` to an Agent to require host approval for named tools. The
`tools` mapping contains tool names and host-owned implementation revisions;
`policy_version` identifies your current approval policy. Increment these
versions when the implementation or policy changes. They are not inferred from
Python source code.

The following example assumes `model` is your configured chat-completion model.
The demonstration tool returns a string; it performs no external write.

```python
from msgflux.data.stores import Store
from msgflux.exceptions import TaskPauseRequestedError
from msgflux.nn import Agent
from msgflux.runtime import AgentApprovals, ExecutionScope, PermissionSet
from msgflux.tools.config import tool_config


@tool_config(required_permissions=["catalog.write"], retry=False)
def publish(sku: str) -> str:
    """Publish a catalog entry."""
    return f"Published {sku}"


checkpoints = Store.checkpoint("sqlite", path=".msgflux/checkpoints.sqlite3")
journal = Store.approval("sqlite", path=".msgflux/approvals.sqlite3")
agent = Agent(
    name="publisher", model=model, tools=[publish], checkpoint_store=checkpoints,
    approvals=AgentApprovals(
        store=journal, tools={"publish": "implementation:v1"},
        policy_version="policy:v1", ttl_seconds=300,
    ),
)
scope = ExecutionScope(
    namespace="publisher", thread_id="catalog:42", run_id="publication:1",
    principal="user:42", permissions=PermissionSet(["catalog.write"]),
)

try:
    result = agent("Publish SKU ABC", scope=scope)
except TaskPauseRequestedError:
    requests = journal.pending("publisher", "catalog:42", "publication:1")
    # Present these requests through your authenticated host UI.
```

When the model requests `publish`, the Agent checkpoints the pending tool-call
batch and raises `TaskPauseRequestedError`. No tool in that batch runs yet,
including siblings that do not require approval. The checkpoint retains the
original public arguments and call IDs; the journal retains their digests.
Protect both stores according to their contents.

After the host has authenticated the reviewer, authorized their access to the
request and received an actual decision, it can record that decision:

```python
agent.decide_approval(
    request_id, approved=True, decided_by=authenticated_reviewer_id,
    expected_revision=reviewed_request.revision,
    feedback="Proceed with these exact arguments; summarize the result next.",
)
result = agent("", scope=scope)
```

To change the proposed action, reject it instead and let the model propose anew:

```python
agent.decide_approval(
    request_id, approved=False, decided_by=authenticated_reviewer_id,
    expected_revision=reviewed_request.revision,
    feedback="Do not publish yet; propose the corrected entry first.",
)
result = agent("", scope=scope)
```

Here `reviewed_request` is the journal record shown to the reviewer. The optional
`expected_revision` compares its revision atomically before changing the decision.
A conflicting revision raises `ApprovalConflictError`. Repeating the same
decision by the same reviewer with the same normalized feedback returns the
existing decision without another revision, even if the response was lost; changed
feedback after settlement conflicts. A consumed approval cannot be decided
again. `adecide_approval()` and the journal's `decide()`/`adecide()` accept the
same `feedback: str | None = None` option (at most 4096 input characters, trimmed;
empty or non-string values are invalid). The
[native service client](service-http.md#review-tool-approvals) requires a
revision for remote decisions and also accepts `feedback`.

A positive decision executes the **exact original approved arguments**; its
comment is guidance for the *next* model turn, not a modification of the current
call. There is no conditional authorization and no automatic resume: to alter
the proposed action, reject with feedback and let the model propose anew. Actual
tool results, JSON/native schemas, and error messages are unchanged. After the
batch tool results, Agent adds a separate canonical `user` context message
labeled reviewer feedback—before the next inference—whose provenance identifies
the request, tool, call, reviewer, original decision, and journal status. An
approval that expires before execution retains the reviewer's positive decision
alongside `status="expired"`; its tool output still reports that execution was
blocked. A current tool filter can likewise block an approved call without
discarding its reviewer's comment. This is distinct from
`ToolOutcome.feedback`, which remains the `FeedbackSpec` continuation policy.
Batch settlement comments are persisted atomically with tool outcomes and
pending-batch clearing; partial interruption/reconciliation reuses the existing
checkpoint delivery receipt to avoid duplicate comments. This does not claim
exactly-once external effects.

Use the `request_id` returned in `requests` or a watcher snapshot. The second
call resumes the **same** namespace, thread and run; its message is ignored.
Pending calls are replayed before requesting another model response and without
duplicating the original call history. Repeated resumes while decisions remain
pending simply pause again. The model may request another protected call later,
so the host should handle subsequent pauses too.

An approval is consumed at foreground executor entry, after checking the final
public arguments and dispatch plan. Hooks cannot alter a call and reuse its old
approval. Declared capabilities and the live principal are checked again;
checkpoint restoration never restores grants. Supply live runtime inputs again
on resume, as for other Agent checkpoints.

### Choosing when to ask for approval

Approval is host policy, not a property of `BashTool` or its native transport.
For new runs that should execute without confirmation prompts, omit `approvals`
or pass `approvals=None`:

```python
from msgflux.nn import Agent
from msgflux.tools.builtin import BashTool

agent = Agent(
    name="workspace", model=model, tools=[BashTool()],
    checkpoint_store=checkpoints, approvals=None,
)
```

This disables approval prompts, not sandboxing or authorization. Supply an
`ExecutionScope` with an authorized `ExecutionEnvironment`, `process.execute`,
and the necessary resource grants. There is no implicit wildcard/full-access
grant. If your application's UI calls this mode “full access”, define its live
grants separately. For selective approval, configure `AgentApprovals.tools` with
only the names that need confirmation; omit `bash` to let it execute
without a prompt. An empty mapping is not accepted; use `approvals=None` instead.
An unprotected sibling still waits when another call in its batch needs approval.

### Overriding approvals per invocation

`forward`/`aforward` accept `approvals` as a keyword-only runtime override, also
available through `agent(...)`, `agent.acall(...)` and `agent.stream_events(...)`.
Omitting it uses the configured default; passing `None` explicitly disables
prompts for new batches. Passing an `AgentApprovals` instance replaces the default
for that invocation only, including when the constructor default is `None`.

```python
from msgflux.runtime import AgentApprovals

policy = AgentApprovals(
    store=journal, tools={"bash": "implementation:v1"},
    policy_version="interactive:v1",
)

# The workspace agent above has approvals=None by default.
try:
    result = await agent.acall("Run the checks", scope=scope, approvals=policy)
except TaskPauseRequestedError:
    # Display requests; wait for an authenticated user's decision.
    pass
```

This invocation requires approval for Bash without changing `agent.approvals`.
Use `approvals=None` explicitly for an invocation without prompts, or omit the
keyword to use the constructor default. The policy is held in execution-local
context, not shared mutable Agent state or model inputs. Concurrent calls may
use different policies. The override is not saved as a live object in checkpoints.

Pass the policy again when observing, deciding and resuming a runtime-only policy:

```python
async with agent.watch(scope.thread_id, approvals=policy) as watcher:
    requests = watcher.snapshot.approvals
    # Render these records and obtain a decision outside this example.

await agent.adecide_approval(
    request_id, approved=reviewer_approved, decided_by=authenticated_reviewer_id,
    approvals=policy, feedback="Use the exact approved arguments.",
)
result = await agent.acall("", scope=scope, approvals=policy)
```

The second example assumes the host has selected a request and authenticated the
reviewer. Synchronous applications use `decide_approval(..., approvals=policy)`
and `agent(..., approvals=policy)`. Watchers retain the policy selected when they
are created; changing the mode in the UI does not reconfigure an existing watcher.

The override is selected at invocation entry, not by mutating a running loop.
To change modes during a conversation, serialize the UI's operations and pass the
new policy on the next invocation or safe resume boundary. Permissions remain
separate: supply their current values in the live `ExecutionScope` on each call.
Do not remove a policy to bypass an already-pending approval. Pending requests
retain their binding and must be resolved under the original policy; uncertain
executing batches require host reconciliation.

### Async execution and observation

Use `agent.acall(...)` and `agent.adecide_approval(...)` for async applications.
They share the same approval state machine. `stream_events(...)` yields
`tool.approval_required` and `run.paused` before ending with
`TaskPauseRequestedError`; catch the
exception around the async iteration. The event identifies the request and tool
call without including its arguments.

Reconnect after a pause, including after recreating the Agent with the same
SQLite stores and policy:

```python
async with agent.watch("catalog:42") as watcher:
    requests = watcher.snapshot.approvals
    # Render request IDs, status, deadline and tool identity in the host UI.
```

`snapshot.approvals` contains journal records referenced by the latest run's
pending batch. They may be pending, decided, expired, or consumed-but-unsettled.
`decide_approval` emits `tool.approval_resolved` to live watchers in this process,
projecting the normalized `feedback` when present; direct `journal.decide` only
updates storage. A decision never automatically
restarts the Agent. Cross-process live events and an atomic snapshot spanning
the checkpoint and journal databases are not provided; reconnect or poll storage
to refresh external decisions.

### Connecting a TUI

Run event consumption in an async task so the UI stays responsive. For example,
with the approval-enabled `agent`, `journal`, and `scope` above:

```python
import asyncio

from msgflux.exceptions import TaskPauseRequestedError
from msgflux.runtime.approvals.agent import ApprovalReconciliationRequiredError


async def run_turn(message):
    try:
        async for event in agent.stream_events(message, scope=scope):
            render_event(event)
    except ApprovalReconciliationRequiredError:
        show_recovery_required()
    except TaskPauseRequestedError:
        requests = await asyncio.to_thread(
            journal.pending, scope.namespace, scope.thread_id, scope.run_id,
        )
        show_approval_requests(requests)


async def answer_request(request_id, approved, reviewer_id, feedback=None):
    await agent.adecide_approval(
        request_id, approved=approved, decided_by=reviewer_id, feedback=feedback,
    )
    await run_turn("")
```

`render_event`, `show_recovery_required`, and `show_approval_requests` are your
UI functions. Schedule `run_turn(prompt)` as a task in the TUI event loop. Call
`answer_request` only after that task has ended, from an explicit authenticated
user action; serialize submissions so only one worker resumes a run at a time.
Keep the same scope and re-supply live dependencies. A decision alone does not
resume execution. If other requests remain pending, the resumed call pauses again.

The approval event and journal intentionally omit raw arguments. To display the
exact command batch, the authorized host can read the checkpoint through
`await agent.ainspect_approval_batch(scope.thread_id, scope.run_id)` and correlate
its pending intents by tool-call ID. Treat those arguments as untrusted display
data, including terminal escape sequences. Use `agent.watch(...)` and its snapshot
when reconnecting; live events alone are not a durable approval queue. Other
extensions can also pause an Agent, so an empty approval list is not permission
to automatically resume it.

### Denial, timeout, and recovery

Denied or expired approvals become blocked tool observations on the next resume;
the model can continue without executing those calls. A denied decision's
feedback is delivered with that blocked output as the separate reviewer-feedback
context described above, so the model can propose a corrected action.
Deadline checks are lazy:
there is no timer that resumes a paused Agent automatically. Removing a pending
rule or changing its binding leaves the run paused for host reconciliation.

Before dispatch, the Agent atomically checkpoints the batch as `executing`.
Only a checkpoint containing the results clears that marker. A restart that
finds `executing`, or an already consumed approval without results, **does not
retry any tool in the batch**. The host must inspect external effects and
reconcile the run using the host API below. Starting a
new run is not a safe substitute unless the host has established that replaying
the action is safe. Existing tool retry settings still apply within a single
invocation; use explicit idempotency where external effects require it.

An `executing` batch raises `ApprovalReconciliationRequiredError`, a subclass
of `TaskPauseRequestedError`, without changing the checkpoint. The original
worker may still be active: wait for it before treating the state as a crash.
This prevents a competing resume from invalidating that worker's commit.

!!! warning "Supported boundary"
    This integration requires atomic checkpoints and canonical foreground
    ToolLibrary calls, including canonical Chat Completions and Responses tool
    responses. Detached/background approval dispatch, flow-control DSL tools,
    provider-hosted effects and resource-scoped sandbox policies are unsupported.
    Nested protected calls without their own approved batch are blocked.
    The Agent policy binds declared static resource requirements and, when an
    environment is present, its workspace ID and isolation requirements. Public
    arguments and host policy/tool versions remain part of the binding. It does
    not infer every resource accessed by arbitrary Python or a shell command.

    Policies, context injectors, dispatchers and raw Python implementations are
    trusted host code. Agent approval rules do not protect arbitrary direct
    Python or standalone ToolLibrary calls outside that Agent execution.
    Do not expose the decision method as a model tool. Keep the policy and stores
    configured throughout the run; they are live host dependencies, not objects
    reconstructed from the checkpoint.

### Host reconciliation

Recovery is covered by an offline process-level conformance gate: independent
workers pause for approval, restart, perform a test effect, die before saving its
result, refuse automatic replay, reconcile and reconnect a commit observer.
The suite also checks legacy checkpoint upgrades and transaction rollback after
abrupt process loss. These tests do not imply exactly-once external execution or
power-loss guarantees for the underlying filesystem.

Stop the old worker and verify external effects before reconciling. The runtime
cannot prove worker quiescence or undo an external write. These methods are
host-only: authenticate the operator and authorize access to the run yourself.
Never expose them as model tools.

```python
state = agent.inspect_approval_batch("catalog:42", "publication:1")
receipt = agent.reconcile_approval_batch(
    "catalog:42", "publication:1",
    expected_revision=state["_checkpoint"]["revision"],
    decision_id="incident:123", decided_by=authenticated_reviewer_id,
    reason="Verified the catalog entry in the external system",
    worker_stopped=True,
    results={"call_123": "Published ABC; verified by the operator"},
)
result = agent("", scope=scope)
```

Replace `call_123` with the pending call ID. Supply confirmed text observations
for **every** call in `state["runtime"]["extensions"]["pending_approvals"]["intents"]`,
including unprotected siblings. This atomically appends outputs, clears the
pending batch, saves a receipt and appends `approval.reconciled` to checkpoint
events. Resume requests the model without executing those tools again. This
initial API accepts text observations, not runtime commands or artifact objects.

To stop instead, omit `results` and pass `abandon=True`. The run becomes
`interrupted`; observations explicitly report unconfirmed effects, not success.
This does not undo effects or authorize replay in another run.

Reconciliation also retires every call ID in that batch for this run, whether
results were confirmed or the batch was abandoned. A later response that repeats
one of those IDs is blocked before a new approval request or tool dispatch,
including when the call was an unprotected sibling. A distinct run has its own
retirement state; a protected call there needs a new approval. This fence is
checkpoint state, not a journal status change or a transaction spanning both
stores.

An identical `decision_id` and payload returns the original receipt; a conflicting
reuse or stale revision raises `CheckpointConflictError`. Concurrent callers may
retry the identical decision after a conflict. Revision checks fence old
checkpoint writes, **not** external tool execution. Receipts include the reason
and confirmed results: protect checkpoint access accordingly. Approval journal
records remain unchanged, preserving their original execution evidence.

`ainspect_approval_batch` and `areconcile_approval_batch` are async mirrors. A
cancelled await may leave an already-started storage transaction committed;
retry the same decision ID to discover its outcome safely.

Cancellation has two distinct cases. An exception raised **inside** a SQLite
transaction rolls back before the connection is reused. Cancelling an async
caller while a worker thread is committing does not stop that thread: the write
may still succeed. After an uncertain outcome, inspect committed state and use
the original decision ID/revision instead of assuming rollback or replaying a
tool. A stale checkpoint revision must fail, not overwrite the winner.

## Workspaces and execution environments (experimental)

`ExecutionEnvironment` supplies live execution dependencies: a virtual filesystem
and an optional `ProcessExecutor`. `AgentWorkspace` owns the maximum filesystem
and process authority for that environment. `ExecutionScope.permissions` can
narrow those workspace grants while continuing to authorize unrelated tools.
Child executions inherit the same environment and may narrow permissions, but
cannot replace the environment. Checkpoint identity serialization omits both
environment and authority; supply them again on resume.

### Virtual files and live resource grants

`InMemoryWorkspace` implements `WorkspaceFilesystem` without accessing the host
filesystem. Its initial files are supplied by trusted host code. Runtime operations
require exact resource/action grants and an active scope bound to that filesystem.

```python
from msgflux.runtime import AgentWorkspace
from msgflux.runtime import (
    ExecutionEnvironment, ExecutionScope, InMemoryWorkspace, PermissionSet,
    execution_context,
)

filesystem = InMemoryWorkspace(
    "project-42", {"/workspace/report.txt": b"Quarterly report"},
)
environment = ExecutionEnvironment(filesystem)
workspace = AgentWorkspace.from_environment(
    environment, permissions=PermissionSet(resources=[
        filesystem.permission("/workspace/report.txt", "filesystem.read"),
        filesystem.permission("/workspace/output.txt", "filesystem.write"),
        filesystem.permission("/workspace", "filesystem.list"),
    ]),
)
scope = ExecutionScope(principal="user:42", workspace=workspace)

with execution_context(scope=scope):
    text = filesystem.read_text("/workspace/report.txt")
    filesystem.write_text("/workspace/output.txt", text.upper())
    names = filesystem.listdir("/workspace")
```

This reads one authorized file, writes another, and lists the directory. A write
grant does not imply read access. A directory-list grant exposes child names, not
child contents or recursive access. Resource IDs include the workspace ID and
canonical virtual path; keep workspace IDs unique and stable within your host.

Operations are `read_bytes`/`read_text`, `write_bytes`/`write_text`, `listdir`,
`mkdir` and `unlink`, with async counterparts prefixed by `a`. Grants use
`filesystem.read`, `filesystem.write`, `filesystem.list`, `filesystem.mkdir` and
`filesystem.delete`, respectively. Writes create or replace a file in an existing
parent directory. `mkdir` creates one directory; `unlink` deletes files only.
The host's initial file map creates the required parent directories.

Paths are absolute POSIX paths inside the workspace, independent of the host OS.
Dot/repeated-separator aliases are canonicalized; `..`, backslashes, control
characters and leading `//` are rejected. There are no symlinks, host mounts or
implicit path-containment grants. Use `filesystem.permission(...)` to construct
the same resource identity used by operations. Grants are checked on each
operation, including when an injected handle is reused under a narrower scope.

### Preparing file changes for review

`WorkspaceEditor` is the shared host backend for text writes, exact edits and
deletions. It prepares an immutable `PreparedFileChange` without modifying the
file. The proposal contains the workspace identity, canonical path, exact old and
new text (`None` means absent), a schema version, and computed `operation`,
`digest` and unified `diff` properties. All new contracts use `msgspec.Struct`.
An empty file is distinct from an absent file. Review diffs preserve newline
differences and mark missing final newlines; empty-file creation/deletion still
has source/target headers.

```python
from msgflux.runtime import AgentWorkspace
import time
from uuid import uuid4

import msgspec

from msgflux.runtime import (
    ExecutionEnvironment, ExecutionScope, InMemoryApprovalStore,
    InMemoryWorkspace, PermissionSet, WorkspaceEditor, execution_context,
)

filesystem = InMemoryWorkspace("project", {"/config.txt": b"mode=old\n"})
editor = WorkspaceEditor(filesystem)  # approval required by default
journal = InMemoryApprovalStore()
scope = ExecutionScope(
    namespace="editor", thread_id="thread:1", run_id="run:1", principal="user:1",
    workspace=AgentWorkspace.from_environment(
        ExecutionEnvironment(filesystem), permissions=PermissionSet(resources=[
            filesystem.permission("/config.txt", "filesystem.read"),
            filesystem.permission("/config.txt", "filesystem.write"),
        ]),
    ),
)

with execution_context(scope=scope):
    change = editor.prepare_edit("/config.txt", "mode=old", "mode=new")
    binding = editor.approval_binding(
        change, tool_call_id="call:1", tool_name="edit",
        tool_revision="v1", policy_version="review:v1",
    )
    record = journal.request(
        binding, request_id=uuid4().hex, expires_at=time.time() + 300,
    )
    checkpoint_payload = msgspec.to_builtins(change)
    # Persist checkpoint_payload and record.request_id in host-owned state.
    # Present change.path, change.operation and change.diff in an authenticated UI.

# Later, ONLY after the authenticated reviewer actually approves that preview:
journal.decide("editor", record.request_id, approved=True, decided_by="reviewer:1")
with execution_context(scope=scope):
    restored = msgspec.convert(checkpoint_payload, type=type(change))
    editor.apply(restored, approval=record, approval_store=journal)
```

This example binds the approval to the exact proposal and execution identity,
then consumes the journal decision before applying it. The record returned at
request time is just an identifier/binding snapshot: `apply` consults the journal
for the current decision, so pending, denied, expired or already consumed records
cannot authorize a write. Modified proposals cannot use the original approval.
The host must also enforce its current implementation/policy versions before
resuming; this low-level API does not discover policy revisions automatically.

`prepare_write(path, content)` creates or overwrites text;
`prepare_edit(path, old, new)` requires exactly one match, including overlapping
matches, and never guesses whitespace; `prepare_edit(path, old, new,
replace_all=True)` replaces every non-overlapping occurrence and requires at
least one; `prepare_delete(path)` includes the deleted text in the proposal.
No-op proposals and non-UTF-8 files are rejected. The async counterparts are
`aprepare_write`, `aprepare_edit`, `aprepare_edits`, `aprepare_delete` and
`aapply`.

`EditTool` can prepare several exact edits to one file as a single proposal. Its
`edits` list contains ordered `TextEdit(old, new, replace_all=False)` entries.
Each entry is applied to the evolving text in order, so a later `old` can match
text produced by an earlier entry. `WorkspaceEditor.prepare_edits(path, edits)`
uses the same bounded path. The complete before/after pair is computed from one
snapshot, checkpointed as one review, and applied once. If any entry is invalid
or cannot match as requested, preparation raises and the file remains unchanged.

Each step is measured in UTF-8 bytes against `max_edit_bytes` before its
replacement is constructed. This also rejects an oversized intermediate result
when later edits would shrink it below the limit; it does not only check the
final file. This does not turn separate calls or files into a transaction, and
it does not add stronger local filesystem atomicity.

Preparation and application require live read and write (or delete) grants for
the exact path. Previews expose existing contents, so read permission is required
even when creating/overwriting. `WorkspaceEditor(..., require_approval=False)` is
an explicit host full-access choice; it disables confirmation, not permissions
or conflict checks. Prepared objects never restore execution authority.

By default application uses `WorkspaceFilesystem.compare_exchange`: comparison and mutation
are atomic **per file**, with `None` representing expected absence. Backends must
opt in with `supports_atomic_changes = True` and implement `_compare_exchange`
against all concurrent writers, including path/symlink substitution. The memory
backend uses its shared lock. Unsupported backends fail closed; there is no
read-then-write fallback or multi-file transaction. The local backend below uses
an explicitly selected weaker guarantee, never this atomic contract.
The precondition checks exact contents, not whether an identical file was edited
and restored in the meantime.

!!! warning "Approval and file application are separate transactions"

    A changed file raises `WorkspaceConflictError`. If another writer races after
    approval consumption, the atomic check still prevents overwriting its work,
    but the approval remains consumed. A crash or async cancellation may also
    leave the application outcome uncertain. Reconcile with the live backend;
    never automatically replay a consumed approval or regenerate a different
    patch under the old decision. The memory backend is not persistent storage.

The journal remains argument-free. The host persists proposals in its protected
checkpoint/artifact storage and exposes them only to authorized reviewers, not
global events. Escape terminal/HTML controls when rendering the diff, display the
operation and exact path separately, and allow inspection of the complete change.
This initial backend stores full old/new text; large-file artifact storage and
preview paging are not implemented yet. Do not inject these previews into model
context just to render a UI. This low-level API does not implicitly register a
tool. The Agent integration below uses the same prepared-change and atomic-write
contracts, with Agent-owned approval consumption.

### Local files on the host

`LocalWorkspaceBackend(root)` maps virtual `/` to an existing absolute directory
on the host. Unlike `InMemoryWorkspaceBackend`, writes modify real files; closing
a binding does not delete or roll back them. This backend requires POSIX
descriptor-relative operations and fails explicitly on unsupported platforms.
It supplies no shell executor or network service. Repeated `open` calls for the
same id share the existing files and identity, with independent binding lifecycle.
Different ids on this backend still address the same root, not isolated copies.
Use different directories/backends when file isolation between sessions is needed.

```python
from msgflux.runtime import AgentWorkspace
from pathlib import Path
from msgflux.runtime import (
    ExecutionEnvironment, ExecutionScope, LocalWorkspaceBackend,
    PermissionSet, execution_context,
)

async def update_local_file(root: Path):
    backend = LocalWorkspaceBackend(root)
    async with await backend.open("project") as binding:
        fs = binding.filesystem
        environment = ExecutionEnvironment.from_binding(
            binding, write_guarantee="cooperative_compare",
        )
        permissions = PermissionSet(resources=[
            fs.permission("/notes.txt", "filesystem.read"),
            fs.permission("/notes.txt", "filesystem.write"),
        ])
        workspace = AgentWorkspace.from_environment(environment, permissions=permissions)
        with execution_context(scope=ExecutionScope(workspace=workspace)):
            editor = environment.workspace_editor(require_approval=False)
            change = await editor.aprepare_write("/notes.txt", "Updated locally\n")
            print(change.diff)
            await editor.aapply(change)
```

Call this function with an explicitly selected existing absolute directory. It
prepares a diff and changes only `notes.txt` under that directory. This example
disables approval prompts as a host decision, but does not bypass permissions.
For user-reviewed writes, keep `require_approval=True` (the default) and use the
approval request/decision/application flow described above. Review records remain
bound to the exact resource, content and write guarantee.

Local writes require explicit `cooperative_compare`: cooperating operations on
the same filesystem/backend are serialized and recheck the expected bytes before
replacement. The default `atomic_compare` is deliberately rejected. An editor or
another process can still modify a file between comparison and replacement.
The host selects this policy on `ExecutionEnvironment`, and file tools use it
for both preparation and application. It is not a model-visible argument and is
never inferred automatically from the selected backend.

Paths remain virtual absolute POSIX paths, not arbitrary host paths. Parent
directories must exist. Symlinks, hardlinked files and special files are rejected;
directory traversal does not follow symlinks. Pagination uses bounded memory,
although reaching a large line offset still requires scanning preceding bytes.
Opening an existing local resource is not a snapshot. Reconnection verifies the
exact identity retained by this backend instance; a new process/backend requires
a fresh resource identity and review, even when the files remain on disk.

!!! warning "Trusted local workspace, not an OS sandbox"
    Do not use this backend to isolate hostile code or concurrent hostile host
    processes. It cannot mediate host Python, subprocesses or network access.
    External directory moves and same-device mounts are outside its containment
    guarantees. A replaced root directory is rejected. File replacement changes
    the inode; ordinary permission bits may be preserved, but ownership, ACLs,
    extended attributes and hardlink relationships are not preserved as a general
    contract. Atomic replacement is not a power-loss durability guarantee. See
    [Python's file replacement semantics](https://docs.python.org/3.11/library/os.html#os.replace).

### One tool library, different workspace backends

`WriteTool`, `EditTool` and `ApplyPatchTool` use the same environment-owned editor
factory. `ReadFileTool` continues to use the filesystem's bounded read interface.
Changing the backend does not change tool names, argument schemas, return values
or provider transports. Only the host's resource binding and required guarantee
change. The strict default also permits reading a local workspace; it rejects
mutation when the editor is requested, rather than rejecting the whole environment.

```python
from msgflux.runtime import AgentWorkspace
from msgflux.nn import ToolLibrary
from msgflux.runtime import ExecutionEnvironment, ExecutionScope, PermissionSet, execution_context
from msgflux.tools.builtin import ApplyPatchTool, EditTool, ReadFileTool, WriteTool

tools = ToolLibrary("workspace", [ReadFileTool(), WriteTool(), EditTool(), ApplyPatchTool()])

async def exercise_workspace(backend, *, write_guarantee="atomic_compare"):
    async with await backend.open("project") as binding:
        fs = binding.filesystem
        environment = ExecutionEnvironment.from_binding(
            binding, write_guarantee=write_guarantee,
        )
        workspace = AgentWorkspace.from_environment(
            environment, permissions=PermissionSet(resources=[
                fs.permission("/notes.txt", f"filesystem.{action}")
                for action in ("read", "write")
            ]),
        )
        scope = ExecutionScope(workspace=workspace)
        with execution_context(scope=scope):
            await tools.arun("write", {"path": "notes.txt", "content": "first\nsecond\n"})
            await tools.arun("edit", {"path": "notes.txt", "old": "second", "new": "last"})
            return await tools.arun("read", {"path": "notes.txt", "offset": 2, "limit": 1})
```

With `InMemoryWorkspaceBackend()`, this function uses its default atomic guarantee.
With `LocalWorkspaceBackend(root)`, pass `write_guarantee="cooperative_compare"`.
Both return `"last\n"`; the latter modifies the selected real `notes.txt`.
This direct `ToolLibrary` example does not request user approval. In an Agent,
register the same tools and configure `AgentApprovals` for `write`, `edit` and
`apply_patch` to require reviewed diffs, using the existing pause/decision/resume
flow. Permissions remain required regardless of approval settings.

`ExecutionEnvironment(..., write_guarantee=...)` also supports directly supplied,
unmanaged filesystems. The field is immutable and keyword-only. Its
`workspace_editor(require_approval=True)` method can also be used by host code;
the default low-level editor still requires an approval record. Directly constructing
`WorkspaceEditor` remains a separate explicit host API and does not inherit an
environment's policy implicitly.

Prepared changes already persist the selected guarantee, and their digest is
bound to Agent approval. Changing the guarantee between preview and execution
invalidates that review; it is never adopted from a saved proposal as authority.
Supply a new environment only at a top-level invocation boundary; nested scopes
cannot replace it. Reconcile pending work and obtain a new review when changing
policy. No prompt or checkpoint field grants filesystem access by itself.

### Dynamic workspace guidance

`WorkspacePromptExtension` is an opt-in system-prompt extension. It reads the
live execution scope each time the Agent composes a model request, including
sync/async calls and prompt warmup. It appends one bounded `<workspace_context>`
section to the existing prompt; it does not modify the Agent's base prompt or
store permissions in extension state. A run without a workspace adds nothing.

```python
from msgflux.runtime import AgentWorkspace
from msgflux.nn import Agent
from msgflux.nn.extensions import WorkspacePromptExtension
from msgflux.runtime import ExecutionEnvironment, ExecutionScope, LocalWorkspaceBackend, PermissionSet
from msgflux.tools.builtin import EditTool, ReadFileTool

# `model` is your configured chat model; `root` is your selected absolute directory.
agent = Agent(
    name="workspace_assistant", model=model,
    system_prompt="Help maintain this project.",
    tools=[ReadFileTool(), EditTool()],
    extensions=[WorkspacePromptExtension(max_resources=20, max_chars=6000)],
)

async def ask_about_file(root):
    backend = LocalWorkspaceBackend(root)
    async with await backend.open("project") as binding:
        fs = binding.filesystem
        environment = ExecutionEnvironment.from_binding(
            binding, write_guarantee="cooperative_compare",
        )
        workspace = AgentWorkspace.from_environment(
            environment, permissions=PermissionSet(resources=[
                fs.permission("/notes.txt", "filesystem.read"),
            ]),
        )
        scope = ExecutionScope(workspace=workspace)
        return await agent.acall("Summarize notes.txt", scope=scope)
```

This example allows only reading `notes.txt`. The prompt reports that local writes
would affect real files, but does not grant them: `EditTool` still fails without
a write grant. Approvals are configured separately using `AgentApprovals`; the
extension does not claim that approval is enabled or replace the approval flow.
With memory or another backend, the same extension uses that backend's description.

The section contains backend-declared storage behavior and guidance, virtual path
rules, the required write guarantee and declared write capabilities, and a bounded
list of exact filesystem grants for the current workspace. Relative paths use
the injected workspace cwd; every tool uses that same directory.
When a process executor exists, its declared isolation mechanisms and the live
`process.execute` grant are reported separately from required isolation. This is
not proof of sandboxing or a description of network policy, including host traffic
to the model. Tool availability still depends on the current tool catalog.

`max_resources` limits the number of paths shown (default 20); zero hides all path
entries. `max_chars` bounds the entire added section (default 6000), not the base
system prompt. Entries are removed whole to fit, with an `omitted_resources` count.
An omitted path is not necessarily denied. If even the description without path
entries exceeds the budget, rendering fails explicitly rather than truncating
instructions or presenting an incomplete path as an exact grant.

Backends declare a `WorkspacePromptInfo(storage=..., guidance=...)` on their
`prompt_info` attribute/property. It is an immutable `msgspec.Struct`, separate
from resource identity, capabilities and credentials. Memory and local backends
provide defaults; unknown backends report unspecified storage. Custom descriptions
must be trusted host-owned text: never populate them from file contents, tool
outputs or model messages, and do not include private host paths or credentials.
Changing a description does not change backend enforcement.

No files are opened or discovered to build the prompt. Default descriptions omit
physical roots, backend connection identifiers and unrelated resource grants.
Workspace path grants are model-visible when this extension is enabled; use
`max_resources=0` when even virtual filenames should be withheld. A closed binding
is rejected. On resume or a new invocation the section is recalculated from live
dependencies; prior prompt text is not used to recover authority or resource state.

The separate **local harness** is an end-to-end validation script configured with
a real directory. It exercises Agent calls, events, file tools, approvals and
resume behavior; it is not another runtime or a sandbox. Adapting the existing
validation script to that mode is a later increment, not part of this extension.

### Backend factories and live bindings

`WorkspaceBackend` is a reusable host service. `AgentWorkspace.open()` opens a
resource and owns its binding until `await workspace.aclose()`. Cwd views share
that binding, and closing the owner invalidates all of its views. Use
`from_environment()` to wrap a separately managed environment; that wrapper
borrows the environment and `aclose()` does not close it. A backend's
`reconnect()` opens a new binding only after verifying the exact resource
identity. Backend instances may share client pools or implementations, but do
not carry execution-local grants, principals or conversation state.

For ordinary use, open a workspace directly. Its permission ceiling is supplied
before the backend binding is created, and `aclose()` releases that binding:

```python
from msgflux.runtime import AgentWorkspace, InMemoryWorkspaceBackend, PermissionSet

backend = InMemoryWorkspaceBackend({"/note.txt": b"draft"})
workspace = await AgentWorkspace.open(
    backend,
    "project",
    permissions=PermissionSet(["filesystem.read", "filesystem.write"]),
)
try:
    print(await workspace.aread_text("note.txt"))
    await workspace.awrite_text("note.txt", "reviewed")
finally:
    await workspace.aclose()
```

This opens one in-memory resource, reads its note, updates it, and releases the
connection. The same pattern works with other `WorkspaceBackend` implementations.

`ExecutionEnvironment.from_binding()` connects the existing runtime and tools to
the binding's filesystem and optional process executor. It validates service
identity and requested executor capabilities. Execution still checks live grants,
abort signals and executor compatibility on every call. Direct construction of
`ExecutionEnvironment(filesystem, ...)` remains available for unmanaged filesystems.
Once a filesystem is attached to a binding, it requires an active binding for all
runtime-mediated access. Removing `binding` from an environment or wrapping the
same filesystem in an unmanaged environment does not restore access; preexisting
unmanaged environments are also rejected on subsequent use of that resource.

```python
from msgflux.runtime import AgentWorkspace
import asyncio

from msgflux.runtime import (
    ExecutionEnvironment, ExecutionScope, InMemoryWorkspaceBackend,
    PermissionSet, execution_context,
)

async def main():
    backend = InMemoryWorkspaceBackend({"/note.txt": b"original"})
    binding = await backend.open("project")
    identity = binding.identity

    async with binding:
        environment = ExecutionEnvironment.from_binding(binding)
        fs = binding.filesystem
        workspace = AgentWorkspace.from_environment(
            environment, permissions=PermissionSet(resources=[
                fs.permission("/note.txt", "filesystem.read"),
                fs.permission("/note.txt", "filesystem.write"),
            ]),
        )
        scope = ExecutionScope(workspace=workspace)
        with execution_context(scope=scope):
            fs.write_text("/note.txt", "updated")
            assert fs.read_text("/note.txt") == "updated"

    # Closing detached this connection; it did not delete the resource.
    async with await backend.reconnect("project", identity) as reconnected:
        assert reconnected.identity == identity
        # Create a fresh environment and grant authority explicitly to use it.

asyncio.run(main())
```

This example uses only memory. Every `open()` creates independent files, even
when passed the same workspace name. Reconnection shares the existing files, not
the original execution scope or permissions. Resources are retained for the
lifetime of the memory backend and its bindings; there is no cross-process
recovery or implicit eviction. Closing one binding does not close other bindings
to the same resource. A new backend instance cannot reconnect to resources owned
by an earlier instance.

Bindings are live, non-serializable objects. Persist only their identity, then
have the host resolve the backend and reconnect. An expired/missing resource is
an error, not permission to create a replacement under an old approval. Nested
execution still cannot replace its environment; inherit the parent environment
rather than constructing another one inside a tool.

`await binding.aclose()` releases the connection through the backend's `_release`
hook. Successful close is idempotent and also runs on async context-manager exit.
If the context body fails and release also raises an ordinary exception, the
body's exception propagates with the release failure attached as an exception
note. With no body failure, the release error propagates directly. A new
cancellation during release still propagates rather than becoming a note.
The `ownership` label (`owned` or `borrowed`) records provenance only: neither
mode implicitly deletes files, terminates a sandbox or authorizes destruction.
No destroy/pause/snapshot capability is implemented in this increment.

| Binding state | Access and cleanup |
| --- | --- |
| `open` | Mediated operations are allowed subject to live permissions |
| `closing` | New mediated operations are rejected while release runs |
| `closed` | Access is rejected; repeated close is harmless |
| `release_failed` | Access is rejected; host reconciliation is required before any further cleanup |

!!! warning "Connection release is not process cancellation"

    Drain or cancel active operations before closing a binding. Closing gates
    new runtime-mediated operations, but cannot roll back writes or guarantee
    termination of already running remote processes. If release fails or is
    cancelled, the binding becomes `release_failed` and does not automatically
    retry unknown effects. Backend adapters must clean up partial connections
    when open/reconnect fails or is cancelled. Use bindings within one async
    event loop; they are not designed for concurrent use across event loops.

The `WorkspaceBackend` ABC defines `open`, optional `reconnect` (unsupported by
default) and `_release`. Vendor adapters return the same binding type, backed by
their own filesystem and executor implementations. A remote executor must operate
on the same files as that filesystem: mounting or synchronizing local files is a
separate explicit integration, not inferred from matching path strings. The
reference memory backend provides no process executor, network access or host
filesystem access.

### Resource identity and write guarantees

`workspace_id` names a logical workspace; it does not identify the underlying
files. Every filesystem also exposes an immutable `WorkspaceIdentity` containing
`backend`, `resource_id`, `generation` and `config_revision`. Prepared changes and
Agent approval bindings include this identity. Replacing a resource, recreating
an in-memory filesystem, or changing the configuration revision invalidates the
old review even if the workspace name and file contents are identical.

```python
import msgspec
from msgflux.runtime import InMemoryWorkspace, WorkspaceIdentity

first = InMemoryWorkspace("project")
replacement = InMemoryWorkspace("project")
assert first.identity != replacement.identity

encoded = msgspec.json.encode(first.identity)
descriptor = msgspec.json.decode(encoded, type=WorkspaceIdentity)
assert descriptor == first.identity
```

The example serializes a descriptor, not the files or a capability to access them.
A persistent adapter may pass a host-verified `identity=` to the
`WorkspaceFilesystem` constructor when reconnecting to the **same** resource.
It must change `generation` when that resource is replaced and `config_revision`
when its mount/security configuration changes. Never accept identity or
credentials from model arguments; the descriptor does not create a sandbox or
restore permissions. Existing adapters that omit identity receive a fresh
generation per instance and therefore require new approval after reconstruction.

`WorkspaceWriteCapabilities` keeps three declarations separate:

| Declaration | Meaning |
| --- | --- |
| `atomic_replace` | Single-file replacement without a partially visible replacement; no comparison guarantee |
| `cooperative_compare` | Comparison and mutation coordinated among backend participants; external writers can still race |
| `atomic_compare` | Comparison and mutation indivisible for all writers in the backend's resource model |

Atomic comparison satisfies a cooperative request, never the reverse.
`compare_exchange` retains its strict contract. The new `checked_replace` and
`achecked_replace` APIs select a guarantee explicitly and have no implicit
read-then-write fallback. A cooperative adapter declares its capabilities and
implements `_checked_replace`; it must recheck live authority after waiting for
its lock and coordinate all participating adapters sharing the same resource.
These declarations do not establish OS isolation, crash durability or a
multi-file transaction.

```python
from msgflux.runtime import WorkspaceEditor

# `filesystem` is a host-provided backend; this does not weaken its capabilities.
editor = WorkspaceEditor(filesystem, write_guarantee="cooperative_compare")
```

This is an explicit low-level host choice for a cooperative backend. Approval
remains required, and the selected guarantee is included in the proposal and
approval binding. Preparation rejects an unsupported guarantee; applying a
proposal through an editor with a different guarantee also fails. The builtin
write/edit/apply-patch tools obtain their guarantee from the live environment;
its default remains atomic comparison. These descriptors are independent of the
memory and local backend implementations described above.

!!! warning "Previously prepared changes need a fresh review"

    Old serialized proposals without `workspace_identity` remain readable for
    audit and diff display, but cannot be applied. Prepare a new proposal and
    obtain a new approval. Never add the current identity to an old approved
    proposal to bypass this check. Existing approval bindings also change, so
    pending Agent reviews may require host intervention after upgrading.

### Write, edit and delete tools with Agent previews

The environment's host-only `max_edit_bytes` defaults to 1,000,000 bytes per
old/new file. Editors read at most that budget plus one byte before decoding,
and reject oversized contents before preparing or applying changes. This also
applies to restored approval proposals. It bounds individual inputs, not the
aggregate memory of concurrent calls or all retained checkpoints.

```python
environment = ExecutionEnvironment(
    filesystem=filesystem,
    write_guarantee="cooperative_compare",  # for LocalWorkspace
    max_edit_bytes=256 * 1024,
)
reader = ReadFileTool(supports_vision=True, max_image_bytes=1_000_000)
```

This permits edits up to 256 KiB and images up to 1 MB without reading an
arbitrarily large file first. `ReadFileTool` rejects disabled vision before file
I/O. These host settings do not add parameters to the model-facing tool schemas.

Backend authors must implement bounded `_scandir(path, max_entries)` and
`_read_prefix(path, max_bytes)` hooks. The public `scandir`/`ascandir` methods
return sorted `WorkspaceEntry` values (`name`, `kind`), where `kind` is `file`,
`directory` or `other`. Exceeding the entry limit raises instead of silently
returning an incomplete directory. `read_prefix`/`aread_prefix` read at most the
requested bytes. Both APIs enforce live resource grants. There is no fallback
that reads the complete file or directory and slices it afterward.

Local enumeration never follows symbolic links. Links, multiply-linked files,
special files and cross-mount entries are classified as `other`, not safe files
to traverse. These checks do not turn the local backend into an OS sandbox.

`WriteTool()` exposes only `path` and `content`. `EditTool()` exposes `path`,
optional legacy `old`/`new`, optional legacy `replace_all=False`, and an optional
`edits` list of `TextEdit(old, new, replace_all=False)` entries. Exactly one form
must be present. Both are class-based tools with explicit public annotations and
`Write`/`Edit` display names. `DeleteTool()` exposes only `path`, with display
name `Delete`. It deletes one UTF-8 file or
one empty directory; binary files and recursive directory deletion are not
supported. The workspace root and symlinks are always rejected. Removed text
is included in the approval diff and compared again before deletion.
Directory previews have `target_kind="empty_directory"`, an opaque
`directory_token`, `before=None`, `after=None`, and a human-readable `diff`.
The token is checkpointed with the proposal and binds approval to that directory
incarnation. Replacement or newly added contents prevent deletion.
The workspace is injected from the live scope and owns the virtual cwd. Outputs
are compact JSON objects such as `{"status":"completed"}`; previews and old
file contents are not added to model history. No automatic retries are enabled.

```python
from msgflux.nn import Agent
from msgflux.runtime import AgentApprovals
from msgflux.tools.builtin import DeleteTool, EditTool, WriteTool

agent = Agent(
    name="editor",
    model=model,  # your configured chat-completion model
    tools=[WriteTool(), EditTool(), DeleteTool()],
    checkpoint_store=checkpoints,  # an atomic checkpoint store
    approvals=AgentApprovals(
        journal,
        {"write": "implementation:v1", "edit": "implementation:v1",
         "delete": "implementation:v1"},
        policy_version="review:v1",
    ),
)
```

This registers all three tools with the existing host-owned approval policy.
File deletion requires both `filesystem.read` and `filesystem.delete` on the exact
file, not a write grant. Empty directories require `filesystem.list` and
`filesystem.delete` instead. `WorkspaceEditor.prepare_delete_target()` selects
the applicable proposal; `prepare_delete()` and `ApplyPatchTool` remain file-only.
Backends implement `deletion_directory_token()` and `checked_rmdir()` through
their protected hooks. In-memory comparison/removal is locked; the POSIX backend
uses descriptor-relative `rmdir` and the environment's cooperative guarantee.
It cannot promise atomic identity comparison against unrelated external writers.
These new proposal fields change digests; pending approvals created before this
change require a fresh review. Without
a policy (or with explicit `approvals=None` for a new invocation), calls execute
without confirmation but still require live workspace grants. A raw ToolLibrary
does not independently manage Agent approvals. Configure the policy whenever
human confirmation is required; native/function transport must not choose it.

For protected calls, the runtime prepares and checkpoints the exact file change
before emitting `tool.approval_required`. The journal binding includes both the
visible arguments and the prepared-change digest. After approval, the guard
revalidates the proposal and current policy and consumes the decision once; the
tool receives the prepared object through execution-local context, then applies
it with the same backend conflict checks. Initial invalid edits return a blocked
tool observation without writing or requesting approval. If an existing proposal
can no longer be reproduced, the Agent pauses for host review instead of silently
substituting a new diff. Several exact edits to one file can be ordered in one
`EditTool` call and are reviewed as one prepared change; a later invalid edit
leaves the file unchanged. Separate calls or edits to different files remain
separate approvals and are not a multi-file transaction.

```python
from msgflux.exceptions import TaskPauseRequestedError

async def run_with_review(agent, scope, render_event, review_change, reviewer_id):
    try:
        async for event in agent.stream_events("Update the configuration", scope=scope):
            render_event(event)
    except TaskPauseRequestedError:
        async with agent.watch(scope.thread_id) as watcher:
            requests = watcher.snapshot.approvals
        for record in requests:
            if record.status != "pending":
                continue
            preview = await agent.ainspect_approval_preview(
                record.binding.thread_id, record.binding.run_id, record.request_id,
            )
            if preview is None:
                continue  # use your ordinary approval UI for non-file tools
            # Render path/operation/diff safely and wait for an actual user choice.
            approved = await review_change(preview.path, preview.operation, preview.diff)
            await agent.adecide_approval(
                record.request_id, approved=approved, decided_by=reviewer_id,
            )
        # Resume explicitly with the same scope and live resources when ready.
```

The host authenticates the reviewer and authorizes access to the thread **before**
loading a preview. `inspect_approval_preview` and its async counterpart verify the
checkpoint proposal against the journal digest; they return a detached
`PreparedFileChange`, or `None` for a non-file approval. Events and watcher approval
records contain identifiers, not file diffs. For runtime-only policies, pass the
same `approvals=policy` to invocation, watch, inspection and decision methods.
Previews survive checkpoint/journal restart but never restore live permissions.
After the batch finishes its pending previews are cleared; retain an authorized
audit artifact separately if long-term review history is needed.

The provider-neutral `WorkspaceChangeTool` contract shares preparation/application
across the tools, including the patch frontend below.

### Tool transport adapter contract

Provider codecs implement `ToolTransportAdapter`, exported from
`msgflux.models.tool_adapters`. Its seven abstract methods are `declaration`,
`supports`, `validate_metadata`, `decode`, `render`, `project_history` and
`interrupted`. Both shell and patch inherit this contract. Implementations declare
provider/API, codec/version, logical kind and native item types as class attributes;
they remain stateless and never execute tools or restore authority. The codec
registry remains explicit application code, not checkpoint-selected imports.

```python
from msgflux.models.tool_adapters import ToolTransportAdapter
from msgflux.models.tool_adapters.openai_patch import OpenAIApplyPatchAdapter

adapter: ToolTransportAdapter = OpenAIApplyPatchAdapter()
declaration = adapter.declaration()  # {"type": "apply_patch"}; no execution
```

This inspects the protocol declaration without reading files or calling a model.
An adapter missing any abstract method cannot be instantiated.

### Apply patch with OpenAI Responses

`ApplyPatchTool()` creates, updates or deletes **one file per call** using
a V4A diff. It inherits the same WorkspaceChangeTool contract, so approval previews,
live filesystem grants and the environment-selected write guarantee work exactly
as for write/edit.
Creation refuses to overwrite an existing file; updates require an existing file;
deletion requires `filesystem.delete` as well as read permission for its preview.
Parent directories must already exist. There is no shell invocation, host-path
fallback, multi-file rollback, rename operation or automatic retry.

```python
from msgflux.models.providers.openai import OpenAIChatCompletion
from msgflux.nn import Agent
from msgflux.runtime import AgentApprovals
from msgflux.tools.builtin import ApplyPatchTool, ReadFileTool

model = OpenAIChatCompletion(
    model_id="gpt-5.4", api_mode="responses",  # choose a model supporting apply_patch
)
agent = Agent(
    name="patcher", model=model,
    tools=[ReadFileTool(), ApplyPatchTool()],
    checkpoint_store=checkpoints,
    approvals=AgentApprovals(journal, {"apply_patch": "implementation:v1"}, "review:v1"),
)
```

This enables the model-owned native binding by default: Responses receives
`{"type":"apply_patch"}` rather than a function schema. Its `apply_patch_call`
operation becomes a canonical tool intent; the tool still returns only a compact
result. The adapter produces `apply_patch_call_output` with `completed` or `failed`
status, retaining `call_id`. Failed or denied changes include an error observation.
See the [official protocol guide](https://developers.openai.com/api/docs/guides/tools-apply-patch).
The application executes the operation locally through its configured workspace;
OpenAI does not perform these filesystem writes for it.

For ordinary function transport, construct the model with `native_tools=False`.
The tool then exposes `operation` (`create`, `update`, `delete`), `path` and nullable
`diff`. For example, an update uses:

```python
arguments = {
    "operation": "update",
    "path": "config.txt",
    "diff": "@@\n-mode=old\n+mode=new",
}
```

These are the canonical arguments accepted by the tool, not the native wire
envelope. Native Responses uses `create_file`, `update_file`, or `delete_file`
inside its `operation` object; only the adapter maps that representation. Create
diffs use `+`-prefixed content lines (an empty diff creates an empty file); delete
uses no diff. Supply a V4A **body**, not a multi-file `*** Begin Patch` envelope or
a standard numbered unified diff. Function transport preserves extra runtime
selectors such as `run_in_background` instead of silently dropping them, although
approval policies require prepared file changes to execute in foreground.
Native shell and apply-patch outputs describe completed foreground results.
Tools configured with `background=True`, `detached=True`, or another dispatch
policy use function calling so their immediate task reference or empty result
can be represented. Entries in both catalog forms carry the compiled dispatch name in
their `dispatch` field; this selects the transport without changing execution
policy.

The parser is adapted from the OpenAI Agents SDK reference, with its MIT notice
preserved and parser records implemented as `msgspec.Struct`. It supports context
anchors, stacked anchors, EOF hunks and CRLF. It retains the reference whitespace
matching behavior; the UI shows a unified diff of the **actual proposed old/new
contents**, not merely the model's input patch. Single-file boundaries are stricter:
embedded file operations and ignored trailing payloads are rejected. No-op and
conflicting proposals become failed tool observations before effects.

Streaming accumulates the operation until its completed output item arrives;
partial diff events never execute a patch. Versioned transport metadata survives
approval pause/restart, and interrupted calls or host reconciliation use the same
adapter for continuation. Internal metadata is removed from provider requests.
Renaming the tool preserves its logical name in portable history. The normal
`inspect_approval_preview` API and host approval policy apply unchanged; omitting
the policy explicitly leaves confirmation to the host, without granting resources.

For custom frontends, `WorkspaceEditor.prepare_create(path, content)` and
`prepare_transform(path, transform)` expose the same create-only and
update-existing preparation. The transform is a trusted host-owned pure function,
not a callable supplied by the model or restored from checkpoints. Async variants
`aprepare_create` and `aprepare_transform` preserve execution context.

### Injecting a workspace into tools

Declare runtime inputs explicitly, so they remain outside the model-facing schema:

```python
from msgflux.nn import ToolLibrary
from msgflux.tools.config import tool_config

@tool_config(runtime_inputs=["workspace"], retry=False)
async def read_file(path: str, *, workspace) -> str:
    """Read an authorized file in the virtual workspace."""
    return await workspace.aread_text(path)

tools = ToolLibrary("files", [read_file])
with execution_context(scope=scope):
    text = await tools.arun("read_file", {"path": "/workspace/report.txt"})
```

This is an application-defined example, not a shipped `read_file` builtin. The
same tool can be passed to an Agent invoked with this live scope. The runtime
supplies `workspace`; model arguments and `vars` cannot supply a substitute.
Missing bindings fail before tool execution. The VFS checks the actual `path`
when called and raises `PermissionError` on denial. It also checks an already
aborted scope before attempting an operation. Cancelling an async await cannot
undo a write that already completed in the backend's worker thread.

For tools accessing a fixed resource, `@tool_config(required_resources=[...])`
adds mandatory preflight checks to the canonical ToolLibrary boundary and local/
MCP adapters. Construct requirements using `ResourcePermission(resource, action)`
or `filesystem.permission(...)`. `required_permissions` remains independent:
declaring both requires both grants. Static requirements neither authorize a
dynamic path by themselves nor stop arbitrary Python from using host APIs.

### Process executors

`ProcessExecutor` is the interface for host-supplied process execution. msgFlux
includes `LocalProcessExecutor` for direct host commands and
`DockerProcessExecutor` for configured Docker isolation. Neither is enabled
automatically. An environment without an executor refuses process execution:

```python
from msgflux.runtime import AgentWorkspace, ExecutionScope, PermissionSet, ProcessRequest

workspace = AgentWorkspace.from_environment(
    environment, permissions=PermissionSet(["process.execute"]),
)
process_scope = ExecutionScope(workspace=workspace)
with execution_context(scope=process_scope):
    try:
        await environment.arun(ProcessRequest(("bash", "-lc", "pwd")))
    except PermissionError:
        pass  # No executor configured; nothing was launched on the host.
```

The builtin `bash` declares `workspace` in `runtime_inputs` and calls
`workspace.arun(...)`. It receives the same workspace as `read_file` and does
not fall back to `subprocess` when the backend cannot use that workspace.

Before calling a backend, the environment checks `process.execute`, declared
`SandboxCapabilities`, workspace compatibility and cancellation. Default
`SandboxRequirements` require filesystem, network, process and resource-limit
mechanisms. The trusted host owns any explicit relaxation. A backend must enforce
the requested policy, the passed live resource grants, virtual cwd, timeout and
output limit. Host access and environment inheritance must be an explicit choice
of executor policy. Cancellation must terminate/reap its children before cleanup
returns.

`ProcessRequest` carries explicit argv, a virtual cwd, timeout and output byte
limit; `ProcessResult` carries return code and byte stdout/stderr. The runtime
requests cancellation on timeout and rejects oversized returned output, but the
backend must bound capture while running. Declaring capabilities is a contract,
not proof of OS isolation. Tests cover real local processes as well as fake
backends.

!!! warning "Current boundaries"
    The memory VFS is process-local and has no persistence, quotas or artifact
    resolver. Files are not checkpointed. Filesystem/network enforcement for real
    processes, mounts/materialization, synchronization, shell emulation and durable
    workspace versions remain future backend work. A VFS is not a Python sandbox.

    Host tools, extensions and backend implementations remain trusted code.
    Resource IDs are exact opaque names, not wildcard policies. Network resource
    interpretation belongs to a future enforcing backend. Approval bindings include
    static requirements, workspace identity and isolation mechanisms, but do not
    pin file contents or inspect shell commands. Change host policy/tool revisions
    when those implementations or their security meaning change.

### Direct host Bash with LocalProcessExecutor

Use the local executor when the application intends to run commands with normal
host access. No extra dependency or Docker daemon is required; `LocalWorkspace`
currently requires POSIX and Bash must be installed for `BashTool`.

```python
from msgflux.runtime import AgentWorkspace
import asyncio
from pathlib import Path

from msgflux.runtime import (
    ExecutionEnvironment, ExecutionScope, LocalProcessExecutor, LocalWorkspace,
    PermissionSet, SandboxRequirements, execution_context,
)
from msgflux.tools.builtin import BashTool


async def main():
    filesystem = LocalWorkspace("project", str(Path.cwd()))
    environment = ExecutionEnvironment(
        filesystem=filesystem,
        process_executor=LocalProcessExecutor(filesystem),
        requirements=SandboxRequirements(),
        write_guarantee="cooperative_compare",
    )
    scope = ExecutionScope(
        namespace="local", thread_id="example", run_id="command",
        workspace=AgentWorkspace.from_environment(
            environment, permissions=PermissionSet(grants={"process.execute"}),
        ),
    )
    with execution_context(scope=scope):
        result = await BashTool().acall("pwd")
        print(result)


asyncio.run(main())
```

The example explicitly selects an unsandboxed environment and executes Bash in
the project directory. Virtual cwd `/` maps to `filesystem.host_root`, and
`/src` maps to its `src` directory. Commands inherit the process environment,
including its configured credentials, with `PYTHONPATH` removed. For a project
that needs an explicit import path, run `PYTHONPATH=src python -m pytest` from
its root. When the workspace root contains a `.venv` with `pyvenv.cfg` and an
executable `bin/python3`, local Bash gets that `bin` directory first on
`PATH` and `VIRTUAL_ENV` points to the same environment. Thus `python3 -m pytest`
uses the workspace's interpreter and dependencies by default.
The executor disconnects stdin and is
bound to that exact filesystem instance and rejects isolation requirements it
cannot enforce. Use file resource grants separately for workspace read/edit
tools. `process.execute` authorizes commands with host access, including paths
outside the selected project; file grants do not restrict Bash.

The shared subprocess capture helper bounds combined stdout/stderr, streams
output or returns a buffered `ProcessResult`, and terminates/reaps the process
on timeout, cancellation, callback failure, or output overflow. POSIX children
are launched in a separate process group for cleanup; this does not isolate
processes or prevent descendants escaping the group. The host must cancel and
drain active operations before releasing an environment. The existing local
workspace backend remains filesystem-only; its bindings do not enable Bash.

### Ready-to-use workspace tools

`ReadFileTool` and `BashTool` use the same live dependencies described above. Add
them explicitly to a ToolLibrary or an Agent; they are not enabled automatically.

```python
from msgflux.runtime import AgentWorkspace
from msgflux.nn import ToolLibrary
from msgflux.runtime import (
    ExecutionEnvironment,
    ExecutionScope,
    InMemoryWorkspace,
    PermissionSet,
    execution_context,
)
from msgflux.tools.builtin import BashTool, ReadFileTool

workspace = InMemoryWorkspace("report", {"/report.txt": b"Quarterly report"})
scope = ExecutionScope(
    workspace=AgentWorkspace.from_environment(
        ExecutionEnvironment(workspace), permissions=PermissionSet(
            resources=[workspace.permission("/report.txt", "filesystem.read")],
        ),
    ),
)
tools = ToolLibrary("workspace_tools", [ReadFileTool(), BashTool()])

with execution_context(scope=scope):
    text = tools.run("read", {"path": "/report.txt"})
    assert text == "Quarterly report"
```

This example reads only the authorized virtual file, not a host path. The async
equivalent is `await tools.arun("read", {"path": "/report.txt"})` inside
the same execution context. For an Agent, pass `tools=[ReadFileTool(), BashTool()]`
and supply the live scope to its call. `workspace` is an injected runtime input,
excluded from model schemas; model arguments cannot replace it.

`ReadFileTool` is exposed as `read(path, offset=None, limit=None)`. It accepts an
absolute virtual path and returns strict UTF-8 text by default. With a local
workspace, a host-absolute path beneath its root is also accepted as an alias
for the corresponding virtual path. Other absolute paths are interpreted from
the virtual workspace root, and a missing path is reported as missing in the
workspace. The local filesystem backend rejects both symlinks and hard links.
There is no separate `read_file` Python
function or shared default instance.

For host-configured instructions, use a separate `ReadFileTool` instance for each
agent. Guidance is optional and is not shared between instances:

```python
from msgflux.tools.builtin import ReadFileTool

reader = ReadFileTool()
reader.tool_config["usage_guidance"] = (
    "Use this tool for text files. For image interpretation, explicitly "
    "delegate to an available vision agent."
)
tools = ToolLibrary("reader", [reader])
```

This example provides guidance appropriate to a text-only main agent when a
vision agent is available. It does not delegate automatically. For an agent whose
model accepts image messages, enable image publication explicitly:

```python
class ProjectReader(ReadFileTool):
    """Read project files and optionally attach images."""

    tool_config = {
        **ReadFileTool.tool_config,
        "usage_guidance": "Read only files relevant to the current task.",
    }

reader = ProjectReader(supports_vision=True)
```

The constructor copies `tool_config` to the instance and appends an instruction
explaining that images arrive in a subsequent user-role message linked to the
tool call. Existing `tool_config["usage_guidance"]` is preserved; neither the
class configuration nor other instances are modified. `usage_guidance` is not
a constructor argument. Configure it before adding the instance to a library.
The vision flag is host configuration, not a model argument;
it does not change the model's capabilities. The default is `supports_vision=False`.

PNG, JPEG, GIF and WebP paths are recognized by their filename MIME type. Image
bytes are read through the same authorized VFS, encoded with the existing `Image`
helper and published through `handle.get_notification().message(...)`. No host
path is opened by the encoder. This is format routing, not image integrity or
provider compatibility validation. Other image formats, images with vision
disabled, or publication without an inbox raise errors. Standalone ToolLibrary
calls normally have their own inbox; an Agent is needed to consume that inbox
into a model conversation. The result is only a short publication confirmation,
not base64 text. In foreground Agent execution, the attachment follows the tool
results before the next model request.

Both tools define explicit `annotations` containing only model-visible inputs
and the return type. Runtime dependencies remain in `runtime_inputs`, not that
mapping. Forged public arguments that collide with injected dependencies are
rejected before execution. Their UI labels are `Read` and `Bash`.

### Reading a window and configuring the working directory

```python
from msgflux import AgentWorkspace

scope = scope.with_overrides(
    workspace=scope.workspace.with_cwd("/project")
)
reader = ReadFileTool()
shell = BashTool()
tools = ToolLibrary("workspace_tools", [reader, shell])

with execution_context(scope=scope):
    snippet = tools.run("read", {"path": "src/main.py", "offset": 20, "limit": 40})
```

The example reads up to 40 lines starting at line 20 of `/project/src/main.py`;
`scope` must authorize that exact virtual file. The result is only the selected
text, preserving LF/CRLF line endings, without a metadata wrapper. `offset` is
1-based and defaults to 1. `limit` defaults to 2000 lines and is capped at 2000.
Both must be positive integers when supplied. An offset past EOF is an error;
an empty file at offset 1 returns an empty string. Multiple ranges are not exposed.

Only the selected text is decoded as UTF-8 and checked against the configured
read byte limit, which defaults to 32 KiB. A selected window containing NUL
bytes or invalid UTF-8 produces a tool error. File access errors identify the
path supplied to the tool. A small window of a larger file is allowed. A
selected window that exceeds the byte ceiling is rejected as a tool error.
Image reads reject explicit offset/limit and retain their existing size ceiling.

`WorkspaceFilesystem.read_lines`/`aread_lines` authorize the same `filesystem.read`
resource as `read_bytes`. Backends can implement `_read_lines` for bounded I/O;
the compatibility implementation reads the source bytes once, scans newline
positions and slices only the requested window. It does not split or decode the
whole file, but does not promise bounded backend I/O for legacy implementations.
Backends must enforce storage quotas and coherent reads as appropriate.

`cwd` belongs to `AgentWorkspace`, never a tool constructor, model argument or the
host process's working directory. Relative read paths are resolved under it; absolute virtual
paths remain allowed when authorized. Traversal (`..`) is still rejected. This
cwd is not a security root: permissions and the sandbox define accessible paths.
When changing constructor configuration for an approval-protected tool, update
its host-owned implementation revision. A generic Agent resource container is
not introduced; tools receive their live workspace through `ExecutionScope.workspace`.

`BashTool` is exposed as `bash(command, timeout_ms=None)` through function calling.
Output budgets are internal execution controls, not model arguments. It requests
`bash --noprofile --norc -c <command>` from the environment's executor. The entire
command is one argv element; shell syntax is intentionally interpreted by Bash
inside that executor. The executor must provide Bash, enforce the live resource
grants and isolation requirements, and prevent inherited host environment or
startup hooks such as `BASH_ENV`. `process.execute` alone does not grant file or
network access. No command inspection here establishes which resources it uses.

The default deadline is 120 seconds per command, and a caller can request up to
600 seconds with `timeout_ms`. The inline output budget is 1,000,000 combined
stdout and stderr bytes per batch. A
single command and a batch both return `ShellResult`, a `msgspec.Struct` from
`msgflux.tools.shell`. Its `results` tuple contains `ShellCommandResult` records
with `status` (`exited`, `signaled`, `timed_out`, or `not_executed`), `stdout`,
`stderr`, and `returncode`. Ordinary exits return their exit code, and a
signal returns its negative signal number, for example `-15` for SIGTERM.
`timed_out` means the executor's deadline expired. The result includes stdout
and stderr captured before that point. A batch can continue after a confirmed
timeout. A command that runs the
shell utility `timeout` can exit with its own code, such as `124`.
Function calling serializes the result as JSON. Commands in a batch execute in order,
in independent Bash processes with the same initial virtual cwd; `cd` and shell
variables do not persist between commands. For example, `["cd /tmp && pwd", "pwd"]`
prints `/tmp` for the first command and the workspace directory for the second.
Each element reports Bash's final status. In `build; echo done`, the status is
that of `echo`. Use `build && echo done` to preserve a build failure, and use
`set -o pipefail` before a pipeline to propagate a failing stage. The executor
captures stdout and stderr separately. Use `2>&1` when the combined order
matters.

Direct local Bash commands have no terminal and read EOF from stdin by default.
A command can supply its own input, for example through a heredoc. Use the
project's interpreter explicitly when it differs from the one on `PATH`:

```bash
.venv/bin/python - <<'PY'
import sys
print(sys.executable)
PY
```

This prints the project's Python path. Run code that uses spawn-based
multiprocessing from an importable script with a main guard.

On Linux hosts that delegate cgroup v2 to the daemon, each local command runs
in its own cgroup. When the command ends, the executor stops remaining
descendants and verifies that the cgroup is empty. This covers processes that
start another session with `setsid`. On hosts without delegation, cleanup
uses the original POSIX process group. The command receipt requires host
reconciliation if the executor cannot confirm termination.

After the output budget is exhausted,
remaining commands are not started and receive an explanatory error result.
Invalid UTF-8 in process output is
replaced for display. Automatic retries are disabled to avoid duplicating shell
effects. Cancellation, cleanup and bounded output capture follow the executor
contract above; this tool does not add durable process execution or live stdout
deltas.

`allow_background=True` injects only `run_in_background`, not a timeout. The
tool's `timeout_ms` limits each process execution; the separate `TaskWaitTool.timeout`
only limits how long a caller waits for a background task result, without changing
the process deadline. Background execution does not bypass the shell's time cap.
For example, configure `shell.tool_config["allow_background"] = True` before
building the ToolLibrary. Approval policies bind command arguments and dispatch
mode, consuming an approved background call before its task is admitted. Denied
or changed calls cannot dispatch. A crash after approval consumption may require
host reconciliation before recovery; it does not authorize automatic replay.

An asyncio subprocess backend should disconnect stdin, enforce output limits
during capture, and terminate and reap the process tree on timeout/cancellation.
Collecting all output with `communicate()` and truncating afterward does not
provide bounded memory. These responsibilities belong to the configured isolated
executor, not a subprocess fallback inside the tool.

### Native local shell in OpenAI Responses

`BashTool()` declares the provider-independent `shell` tool kind. The model owns
the binding, enabled by default through `native_tools=True`. With the OpenAI
Responses provider, its adapter emits
`{"type": "shell", "environment": {"type": "local"}}`. The model's
`shell_call.action.commands` become the same canonical tool arguments used by
the tool library; permissions, policies, approvals and the execution environment
remain in that path. Results return as `shell_call_output`, not a JSON-encoded
`function_call_output`. This is local execution by your configured backend, not
an OpenAI-hosted container. See the [OpenAI shell contract](https://developers.openai.com/api/docs/guides/tools-shell).

The tool contains no OpenAI configuration or wire-format results. For example:

```python
from msgflux.models.providers.openai import OpenAIChatCompletion

model = OpenAIChatCompletion(model_id="your-shell-capable-model", native_tools=False)
```

This model uses function calling, including for `BashTool()`. Other providers and
Chat Completions also retain function calling unless they implement a native
adapter. A native shell can have any logical tool name, but only one shell tool
can be bound per request, and it cannot use deferred loading. Use function mode
for those configurations. Explicit selection of that native tool
is translated to `tool_choice={"type": "shell"}`. The host must select a model
that supports the shell tool; the runtime does not silently retry unsupported
native requests through function calling.

When a shell schema includes `run_in_background` or other inputs not representable
by the native shell protocol, the adapter selects function calling at request
construction. This preserves those controls instead of silently dropping them;
it is not a retry after a provider error.

For custom implementations, `tool_kind="shell"` is a contract, not merely a
display category: the implementation must accept a command batch through
`command`, optional `timeout_ms`, and return `ShellResult`.
Use another kind for tools with a different interface. Provider wire fields such
as `max_output_length` stay in versioned transport metadata and the provider
continuation, not in tool arguments or the public function schema.

Streaming accumulates only completed shell-call items; it never executes partial
command text. Native calls/results survive history and checkpoint serialization,
and pending approvals retain versioned codec metadata and the logical name on
resume. This metadata is not a tool argument, is not sent to the provider, and
does not grant execution authority. Unknown codec versions are rejected before
replaying an approval. Routing is local to each request, including streaming.
Experimental shell approval snapshots from before versioned transport metadata
are not automatically migrated; do not resume them as a different tool protocol.
For host reconciliation of a native shell batch, the confirmed text value must
be canonical JSON, for example
`{"results": [{"status": "exited", "returncode": 0, "stdout": "ok", "stderr": ""}]}`,
with one result per command. The provider adapter converts it to Responses.
Invalid results are rejected rather than assigned an invented success status.
The current executor contract cannot recover partial captured output when its
await times out, so that timeout observation has empty stdout. Abort/cancellation
still propagates; it is not converted into successful completion or retried.

!!! warning "No default shell execution"
    The example intentionally has neither `process.execute` nor a process
    executor: `bash` will refuse to run. To enable it, the host must supply a
    trusted `ProcessExecutor` through `ExecutionEnvironment` and grant the needed
    permissions. This release supplies the integration contract, not a concrete
    sandbox backend, and never falls back to the host shell. Approval integration
    is opt-in through `AgentApprovals`; resource grants do not substitute for
    user confirmation when your application requires it.

## Durable commit observation (experimental)

`agent.watch_commits(thread_id, run_id)` observes checkpoint transactions, not
model deltas. It works across SQLite connections and process restarts. Memory
storage only survives for the lifetime of its store instance. A run must have
at least one new-format atomic commit before it can be observed.

```python
from contextlib import aclosing
from msgspec.structs import asdict

async with aclosing(agent.watch_commits("catalog:42", "publication:1")) as pages:
    async for page in pages:
        if page.snapshot is not None:
            render_snapshot(page.snapshot)
        for event in page.events:
            render_transition(event.event_id, event.data)
        save_cursor(asdict(page.cursor))
```

The example stores the cursor as a flat mapping after processing each page.
`CheckpointCursor`, `CommittedEvent` and `CheckpointPage` are frozen
`msgspec.Struct` records. Use `msgspec.structs.asdict` for a shallow field
mapping and `msgspec.structs.replace` for immutable updates. Previously
persisted cursor mappings keep the same five fields.

The first page contains an atomic snapshot and its cursor, with no old events.
Subsequent pages contain only committed transitions. Persist the cursor **after**
processing the entire page. Renderers should deduplicate by `event_id` when
replaying a page after a consumer crash. Each event also carries its own cursor
for consumers that acknowledge individual events.

```python
from msgspec.structs import asdict
from msgflux.data.stores import CheckpointCursor

cursor = CheckpointCursor(**load_cursor())
async with aclosing(agent.watch_commits(
    "catalog:42", "publication:1", after=cursor, limit=100, poll_interval=0.2,
)) as pages:
    async for page in pages:
        for event in page.events:
            render_transition(event.event_id, event.data)
        save_cursor(asdict(page.cursor))
```

This resumes strictly after the supplied cursor, without replacing the consumer's
existing snapshot. `CheckpointStore.read_commits(...)` and `aread_commits(...)`
offer the same API as individual reads; an empty events page means caught up.
On the built-in stores, cursor reads validate the checkpoint metadata without
restoring conversation messages. Reading without a cursor still loads the
full snapshot. A caught-up SQLite read skips the transition table.
The watcher polls until closed, including after terminal status. Closing it or
cancelling observation never sends cancellation to the producer.

Every new `commit_state` transaction stores one durable transition alongside its
snapshot, using the supplied event or a generic `checkpoint` event. Stable event
IDs combine a random stream incarnation and the checkpoint revision. Cursors
also bind namespace, thread and run. Deletion/recreation invalidates old cursors.
Missing history, unknown streams and invalid cursors raise `CheckpointCursorError`;
do not silently reset to a new snapshot when replay continuity matters.

Pages contain at most `limit` events (1–1000); slow readers leave their backlog in
storage instead of building a background queue. This bounds event count, not
payload bytes or the initial snapshot size. Events remain until the run is
deleted; this release does not implement retention/compaction of commit history.

!!! warning "Separate observation contracts"
    This is a run-scoped commit feed, not a thread-wide event bus. It does not
    replay token/reasoning deltas, `tool.start`, or every live `watch()` event.
    Approval decisions written to the separate approval journal are not magically
    part of a checkpoint transaction; reconciliation is, and emits a durable
    `approval.reconciled` transition. Read the journal to refresh decisions.

    `save_state`, `save_with_event`, `append_event`, and `load_events` retain their
    legacy behavior and are outside this feed's atomicity contract. Do not mix
    legacy writes with a run observed through commit cursors. Existing history is
    not backfilled; a legacy run gains a stream on its next atomic commit. Forks
    receive an independent stream on their first atomic commit.

    Cursor possession grants no access. The host must authorize observation and
    protect snapshots and event payloads, which may contain application data.

## Abort Signal

`AbortSignal` is local runtime cancellation for the currently active process.
It is useful for UI and CLI controls such as pressing `Esc` while a model is
generating. It is carried by `ExecutionScope` and exposed through
`get_execution_context().get("abort_signal")`.

```python
abort_signal = mf.AbortSignal()
scope = mf.ExecutionScope(
    thread_id="refund_conversation_42",
    run_id="refund_summary_01",
    abort_signal=abort_signal,
)

# From another UI/CLI control path:
abort_signal.abort("User pressed Esc.")
```

When a signal is attached, cancellation waits for the cancelled async operation's
cleanup to finish. Repeated caller cancellation does not cut that cleanup short.
Non-cooperative cleanup can delay interruption. The signal cannot forcibly stop
synchronous code already running in a thread; that code must cooperate or finish.
Independently dispatched background tasks have separate lifetimes and must be
interrupted through their task handles.

Providers observe the signal before output starts. The Agent also observes it
while waiting for a stream's first response type, so an abort before that type
arrives interrupts the run instead of waiting for the provider to settle. A
stream whose response type is already present when that check begins is already
committed; the abort is observed at the next safe boundary instead. After the
first model token or tool call is produced, that model response is treated as
committed; abort is then observed only at the next safe runtime boundary, such
as before executing tools or before a later model call. When an abort
reaches `Agent`, msgFlux converts it into the durable interrupt semantics: open
tool calls are closed with synthetic interrupted outputs, and the
checkpoint/task status becomes `interrupted`. The canonical timeline retains
that status for audit. If the timeline is later converted to Responses input,
the corresponding `function_call_output` uses the protocol's `incomplete` wire
status.

A terminal streamed response may therefore finish with status `completed` after
an interruption request: it has no later tool or model boundary at which to
observe that signal. Accepting the request does not confirm that generation has
stopped; inspect the settled run status.


## Revisioned checkpoints

Checkpoint providers that support atomic commits expose a monotonically increasing
revision. A runtime checkpoint can carry `branch_id`, `head_item_id`, and durable
extension state alongside the message snapshot. Writers pass the revision they
loaded as `expected_revision`; a competing writer raises
`CheckpointConflictError` instead of overwriting newer state. Legacy providers
continue to support ordinary `save_state` calls, but do not provide this CAS
guarantee.

`AgentRun.durable_state()` preserves budgets, extension state, run lineage, and the
active branch so extensions can resume without allocating a new run or resetting
limits.

```python
from msgflux.data.stores import InMemoryCheckpointStore

store = InMemoryCheckpointStore()
first = store.commit_state(
    "agent", "thread", "run", {"status": "running"},
    expected_revision=0, event={"event_type": "checkpoint"},
)
second = store.commit_state(
    "agent", "thread", "run", {"status": "completed"},
    expected_revision=first.revision, event={"event_type": "checkpoint"},
)
```

This example atomically writes each snapshot and its event. Reusing
`first.revision` after the second commit raises `CheckpointConflictError`.
Invalid metadata or failed payload preparation does not publish a new revision.
The Agent uses this operation automatically with the built-in stores; direct
`save_state()` remains a legacy, unconditional snapshot operation.

Forks record `fork_of` provenance, reset the destination revision, and retarget
runtime identity to the destination run. A preserved scope tree retains its
active branch; an ordinary history starts at `root`. Resuming the fork writes
to the target run, never to its source. `load_latest_run()` selects the latest
updated **run**, not a context branch; the active branch lives in run metadata.
The SQLite store selects and restores that run from one read snapshot. If
another connection deletes it during the read, the current call can still return
the selected snapshot; a subsequent call observes the deletion and selects the
latest remaining run.

An explicit prefix fork must include the origin item of its active context
scope. A cut before that origin raises `ValueError` without creating the
destination run: the preserved scope tree would otherwise restore messages
beyond the selected boundary when closed. To branch before a scope was opened,
fork an earlier run checkpoint that does not contain that scope, if one is
available.

## Context scopes

Context scopes are nested conversation branches within the same execution. They
keep the same thread, run, and budgets. The built-in tools return a transition
command; the Agent applies it only after every tool call and output in the
current batch has settled. Opening a scope records the parent prefix and starts
a child branch. Closing returns to the parent and copies a summary into it.
Turn lifecycle events remain visible when returning to the parent, including
turns started after the scope opened. Continuing a thread or resuming a fork
therefore keeps the current run identity when the scope closes.
Closing an already closed or root scope is idempotent, while closing a non-active
name raises a conflict.

Register the built-in tools when the model should decide when to enter and leave
a scope:

```python
from msgflux.tools.builtin import close_context_scope, open_context_scope
from msgflux.nn import Agent

agent = Agent(
    name="investigator",
    model=model,
    tools=[open_context_scope, close_context_scope],
)
```

The tools emit a command mapping tagged as `context_scope_transition`. Only tools
registered with `tool_kind="context_scope"` may request transitions, and their
calls must be exclusive within a batch. The Agent applies the command after every call
and output in the current batch has settled, so a scope change cannot split a
partially completed tool batch. Applications can apply the same command directly:

```python
from msgflux.runtime import ContextScopeCommand, ContextScopeController

controller = ContextScopeController()
controller.apply_command(
    messages,
    ContextScopeCommand(action="open", name="research", summary="Research context"),
)
# The Agent continues on the research branch.
controller.apply_command(
    messages,
    ContextScopeCommand(
        action="close", name="research", summary="Research completed"
    ),
)
```

In this example the controller restores the parent and appends the summary
as an assistant message. When a model uses the native tools, the parent keeps
both tool calls and their matching outputs. The closing call can carry the
summary in its arguments. ReAct retains the closing action and observation
without copying the child’s reasoning. External input at the start of a new
turn survives the return to the parent.

Closing discards the child transcript and its nested scopes from the current
conversation, including its metadata. A small marker supports repeated closes.
Earlier checkpoints, journal entries and external side effects remain available
under their normal retention policies.

An open scope freezes its parent in immutable pages. If the live history
still starts with those same items, the checkpoint stores their count and
a digest alongside the existing timeline. A changed prefix or compaction
requires the original snapshot. This preserves the exact return point even
when a hook edits nested data during the investigation.

!!! warning "Checkpoint compatibility"
    This version reads older list-based scope snapshots. Older workers cannot
    restore the new parent references. Upgrade all readers before creating
    checkpoints with active scopes and finish those scopes before downgrading.

## Iterative runtime validation

The repository includes `scripts/validate_agent_runtime.py` to exercise the
Agent runtime without application scaffolding. Its offline mode uses a scripted
model with the real event stream, tool dispatch, permission checks, approval
journal, checkpoints and AgentInbox. It requires no API credentials.

```bash
uv run python scripts/validate_agent_runtime.py
uv run python scripts/validate_agent_runtime.py --deny
uv run python scripts/validate_agent_runtime.py --interactive --events --repeat 2
```

The first command approves the scripted proposals automatically in a disposable
in-memory workspace. The second exercises rejection. The third prompts for
decisions and repeats the scenario with fresh state, making it easy to compare
different choices without modifying repository files.
The final JSON summary counts approved/denied file changes; shell decisions are
not file changes. `--events` prints event types and text deltas to stderr without
dumping image payloads. Interactive decisions show the prepared diff and default
to denial on a blank answer or EOF. A separate permission probe attempts a write
through Agent with `approvals=None` and no resource grants, verifying that the
file remains unchanged; its permission-denied log is expected.

Run the harness regressions with
`uv run pytest -q tests/test_agent_runtime_playground.py`. For the full offline
suite, use `uv run pytest -q --ignore=tests/integration`, matching CI. Some existing
integration tests load `.env` and contact live providers; bare `pytest` is not an
offline-only command.

The scenario reads a bounded range of text, proposes workspace changes through
write/edit/apply-patch tools, and reads an image with vision support enabled. The
image is delivered as a subsequent user-role message associated with the tool
call, not embedded in the tool's text output. Approval pauses let the host inspect
the prepared diff, record a decision and resume execution.

!!! warning "What this validates"
    An offline image check validates delivery and provenance, not visual
    understanding. The demonstration shell is simulated: it never executes host
    commands and does not establish OS sandbox guarantees. Workspace, journal and
    checkpoints are in memory; rerunning the scenario is not crash recovery.
    Removing approval prompts does not grant missing filesystem permissions.

### Try a real vision model

```bash
uv run python scripts/validate_agent_runtime.py --live \
  --model YOUR_OPENAI_MODEL_ID --image /absolute/path/to/image.png --interactive
```

Set `OPENAI_API_KEY` in your environment using your usual secret-management
workflow. The script does not load `.env` automatically. Choose a model that
supports vision and native apply-patch tools. `--live` explicitly opts into paid
Responses requests and transmission of the selected image and conversation.
Responses supports image inputs including base64 data URLs; see the
[official image-input guide](https://developers.openai.com/api/docs/guides/images-vision).

`--model` accepts either the bare model ID or `openai/MODEL`; the provider prefix
is not duplicated. For models without native shell/apply-patch support, select
function-tool transport explicitly:

```bash
uv run python scripts/validate_agent_runtime.py --live \
  --model openai/gpt-4.1-mini --image ./msgFlow.ai.png \
  --no-native-tools --interactive
```

This keeps the same local tools, permissions and approval previews, changing only
their provider representation. There is no automatic retry with a different model
or transport. A non-success HTTP streaming response is read before extracting its
structured provider error, so API errors remain visible rather than being masked
by an unread-response exception.

The host imports at most 1 MB from the selected image into `/image.png` in the
virtual workspace. The Agent is asked to read it through `ReadFileTool`; that
tool publishes the image through AgentInbox for the next model request. File
changes still require approval. Bash is not exposed in live mode because this
harness has no process executor. Its simulated dispatch is covered offline;
adding a real executor is a separate host integration, not an approval override.

After the first answer, enter follow-up messages or `/quit`. Each turn uses a new
run in the same thread and continues from its in-memory checkpoint. Native patch
transport, image serialization and next-turn history are covered by offline
mocked-transport tests. Actual provider availability, visual interpretation and
model tool choices require manual live validation. There is no automatic vision
fallback or guarantee that a live model will choose every tool in the scenario.

For persistent recovery coverage, use the durability conformance gate described
in `CONTRIBUTING.md`. The separate
`scripts/validate_openai_event_streaming.py` also exercises provider-specific
streaming with paid API requests; it is not part of offline validation.

### Live provider matrix and release stress gate

The opt-in `tests/integration/test_live_agent_provider_matrix.py` exercises a
real Agent with OpenAI, OpenRouter, Groq, Baseten, Fireworks and NVIDIA. For
each configured provider it streams a tool call and its result, checks the
terminal event and SQLite checkpoint, reconstructs the Agent and continues the
thread. The test uses a small completion limit and a per-run timeout, but every
request can consume provider quota or incur charges. Default `pytest` skips
these tests; it never loads `.env` automatically.

```bash
# Export the provider API keys using your secret manager, then opt in:
MSGFLUX_LIVE_AGENT_PROVIDER_MATRIX=1 \
  uv run pytest -q tests/integration/test_live_agent_provider_matrix.py

# Run just one provider with an explicit model or endpoint override:
MSGFLUX_LIVE_AGENT_PROVIDER_MATRIX=1 \
MSGFLUX_LIVE_AGENT_PROVIDERS=baseten \
MSGFLUX_LIVE_BASETEN_MODEL=zai-org/GLM-5.2 \
MSGFLUX_LIVE_BASETEN_BASE_URL=https://inference.baseten.co/v1 \
  uv run pytest -q tests/integration/test_live_agent_provider_matrix.py

# Require all six credentials and run the heavier offload/event-buffer case:
MSGFLUX_LIVE_AGENT_PROVIDER_MATRIX=1 \
MSGFLUX_LIVE_AGENT_STRESS=1 \
MSGFLUX_LIVE_AGENT_REQUIRE_ALL=1 \
  uv run pytest -q tests/integration/test_live_agent_provider_matrix.py
```

The first command tests each selected provider with an available key; missing
ones appear as skips, not passes. An explicit provider filter or
`MSGFLUX_LIVE_AGENT_REQUIRE_ALL=1` fails collection if a selected key/model is
missing. The stress case runs an additional 512 KiB synthetic tool result,
checks its offloaded reference and hash, and measures event and checkpoint
sizes without printing the payload. Use `--junitxml=/trusted/path/report.xml`
with `-o junit_family=xunit1` to retain its per-provider timing and size
properties. Set `MSGFLUX_LIVE_<PROVIDER>_KEY_ENV` when the key has a
nonstandard variable name and `..._MAX_TOKENS` (1–4096) when the model needs a
different output cap. Model IDs and endpoints are defaults for validation, not
stable library promises; override them if your account uses another model or
deployment. The NVIDIA default is `openai/gpt-oss-20b`: both
`z-ai/glm-5.3` and `z-ai/glm-5.3-flash` ended their streamed tool run without
producing a response type in live validation, so they are not reliable gate
defaults yet. `deepseek-ai/deepseek-v4.1-flash` answered without calling the
required tool; `nvidia/nemotron-3-super-120b-a12b` completed the stress case
but intermittently returned an overloaded-service error. They remain available
as explicit model overrides for diagnosis. The default also showed one
intermittent malformed tool call and one unexpected argument during repeated
validation, so keep per-run failures visible rather than treating a single
passing run as proof of provider reliability.

The test prefers each registered provider class. When a requested provider is
not yet registered in the checkout, it uses an explicit OpenAI-compatible Chat
Completions adapter **inside the test only**. That fallback validates the wire
transport and Agent integration, not provider-specific behavior in a PR that
is not installed. Review the selected adapter when interpreting results.

For a repeatable local performance baseline, run the offline benchmark before
each release on the same hardware and Python version:

```bash
uv run python scripts/benchmark_agent_release.py \
  --iterations 500 --payload-bytes 512
uv run python scripts/benchmark_agent_release.py \
  --iterations 500 --payload-bytes 512 \
  --baseline /trusted/path/agent-baseline.json --max-regression 0.25
```

The first command emits JSON to stdout; save a reviewed result outside the
repository for the second command. The gate exits nonzero when a comparable
latency or peak-memory measurement exceeds the configured tolerance. It
exercises event delivery, scripted Agent tool turns and SQLite checkpoints
without making paid requests. Its numbers are machine-specific, so use a
consistent host and investigate failures rather than assuming a wall-time
change alone is a runtime regression. Live provider tests are a separate
functional gate; their timing is influenced by remote capacity and rate limits.

### Agent memory retention benchmark

To check whether repeated Agent runs retain process-local event state, run the
offline memory benchmark in both thread modes:

```bash
uv run python scripts/benchmark_agent_memory_retention.py \
  --batches 16 --iterations-per-batch 5 --thread-mode fresh
uv run python scripts/benchmark_agent_memory_retention.py \
  --batches 16 --iterations-per-batch 5 --thread-mode shared
```

The script runs a scripted model and local tool, closes SQLite and releases the
Agent between batches, then reports Python allocations after garbage collection.
It reports checkpoint size separately: durable SQLite growth is expected, while
completed runs should leave no live EventHub thread or watcher state. Compare
the retained-memory samples and late slope on the same host; `tracemalloc` does
not measure process RSS or memory held by external model providers.

### Long-lived threads and retained history

Reusing a `thread_id` keeps conversation continuity across runs. Automatic
compaction, when enabled, reduces the context sent to the model by recording a
new context view. The canonical history and checkpoint records remain available
for recovery and inspection. A small model context therefore does not imply a
small checkpoint or constant local processing cost.

Batch construction and copying of ordinary history lists assign item IDs in a
single pass. Copies preserve occurrence IDs and isolate nested item data and
metadata. Arbitrary iterators keep per-item validation because they can modify
the timeline between yields.

The built-in stores validate prior checkpoint payloads before accepting a new
revision. SQLite reads those payloads in bounded batches, and revision checks
avoid building another complete copy of the previous message history. Corrupt
payloads still fail before the new revision is published.

The built-in stores deduplicate message payloads within a thread. Large
ordered message manifests also use immutable segments: runs share complete
prefix segments, and each run records its own manifest head. Appending
to one run leaves the other runs unchanged. Manifests of up to 128 entries
remain inline. Deleting a run keeps the segments and payloads still used by
another run.

Replacing a segmented checkpoint with a different manifest also collects its
unreferenced old segments. The replacement and cleanup publish atomically;
segments referenced by retained runs remain available. New runs and updates
with an unchanged manifest head skip this sweep.

SQLite cleanup scans stored reference keys against the validated live set and
deletes only unreferenced payloads and segments, using bounded SQL batches.
It does not rebuild a temporary SQL table containing every live reference on
each sweep. Existing orphaned rows are still collected, and shared history is
retained. This reduces cleanup writes during long append sequences; validating
retained roots and scanning stored keys still costs more as the archive grows.
The live set and orphan candidates also require memory during cleanup.

Existing checkpoints with inline manifests remain readable. Newly written
segmented checkpoints require a msgFlux version that supports this storage
format; older releases cannot read them. Every process accessing a segmented
checkpoint store must support that format. The public `load_state()` result
continues to contain the complete message history, including occurrence IDs,
metadata, tool results and provider state.

Shared manifests reduce repeated storage of old reference lists. Loading full
history, copying it, or saving a full checkpoint can still cost more as the
thread grows, even when the latest compacted view is small. Strict commits
continue validating prior payloads, and replacing a changed manifest adds a
reachability pass for cleanup. Measure checkpoint latency and total size
separately from model input tokens and process memory.

For a local comparison, use the `shared` thread mode in the memory benchmark
above. It continues one thread across the scripted runs, including reopening the
store between batches. The `fresh` mode gives each run a different thread.
Both modes use a local model and tool without provider requests. The benchmark
measures retained Python allocations and checkpoint size; it does not establish
constant latency for an indefinitely growing thread.

### Recovering a suffix and appending incrementally

`SQLiteCheckpointStore` and `InMemoryCheckpointStore` expose an explicit
incremental capability (`supports_incremental`). `load_tail()` recovers the last
`limit` occurrences together with complete checkpoint control metadata, message
container metadata and a `CheckpointBase` identifying the persisted snapshot.
Both `CheckpointBase` and `CheckpointTail` are frozen `msgspec.Struct` records.
Use `msgspec.structs.replace` in place of `dataclasses.replace` when copying
these records. The returned `CheckpointTail.start` is the suffix's absolute occurrence offset;
`tail.base.item_count` is the size of the complete history.

```python
from msgflux.chat_messages import ChatMessages
from msgflux.data.stores import SQLiteCheckpointStore

store = SQLiteCheckpointStore("conversation.db")
namespace, thread_id, run_id = "assistant", "thread-1", "run-1"
messages = ChatMessages(
    [{"role": "user", "content": "Inspect the project."}],
    namespace=namespace,
    thread_id=thread_id,
)
store.commit_state(
    namespace,
    thread_id,
    run_id,
    {"status": "running", "messages": messages._to_state()},
    expected_revision=0,
)

# Recover a storage window while retaining provenance for the complete archive.
tail = store.load_tail(namespace, thread_id, run_id, limit=16)
assert tail is not None

# Send only new occurrences. Each appended occurrence needs a unique item_id.
appended = store.append_state(
    namespace,
    thread_id,
    run_id,
    [{"role": "assistant", "content": "Inspection complete.", "item_id": "itm_reply"}],
    base=tail.base,
    state_updates={"status": "completed"},
    event={"event_type": "inspection_completed"},
)
assert appended.base.revision == tail.base.revision + 1
assert appended.start == tail.base.item_count

# Full export and inspection retain every occurrence, including the old prefix.
complete = store.load_state(namespace, thread_id, run_id)
assert len(complete["messages"]["items"]) == appended.base.item_count
store.close()
```

This example creates a checkpoint, recovers a suffix, and appends an assistant
message without sending the old messages back to the store. `append_state()`
returns a `CheckpointTail` containing only the newly appended occurrences and
the updated control metadata. An empty item list can commit a control-only
update. `state_updates` and `message_updates` shallowly replace supplied fields;
omitted fields remain unchanged. Message updates cannot supply `items`, and
state updates cannot supply `messages`, `_messages` or `_checkpoint`.

Full revision commits can also return atomic append provenance through
`CheckpointCommit.base`. This avoids a separate read when the caller already
has the complete history:

```python
committed = store.commit_state(
    namespace, thread_id, run_id, complete_state, expected_revision=revision
)
if committed.base is not None:
    appended = store.append_state(
        namespace, thread_id, run_id, new_items, base=committed.base
    )
```

Here `complete_state` is the full snapshot and `new_items` is the subsequent
delta. The returned base identifies exactly the committed snapshot; a later
writer cannot change it. Providers or full snapshots outside the incremental
contract return `base=None` and continue to support full commits.

The base is bound to the store, namespace, thread, run and complete persisted
snapshot. Stale bases fail with `CheckpointConflictError`, including when
`save_state()` changes a snapshot without advancing its revision. Reopen a
SQLite store and call `load_tail()` to recover a fresh base after a restart.
Incremental recovery requires JSON-compatible control and message-container
metadata; unsupported Python objects in an in-memory checkpoint remain usable
through the full APIs. This keeps the snapshot fingerprint sensitive to actual
metadata values and types. Item payloads remain in their existing store format.
When a nonempty append continues an inline legacy history without occurrence
IDs, the old entries receive the same deterministic IDs as a full save. A
control-only append preserves that legacy history and its inline layout.
A base is concurrency provenance, not an authorization credential. This first
incremental path appends to the same existing run; creating runs, editing older
items and branching continue to use the full checkpoint and fork APIs.

A storage suffix may start in the middle of a turn or tool exchange. It is not
a model context or a complete `ChatMessages` state. Do not pass `tail.state` to
`save_state()` or `commit_state()` as a replacement history. The Agent retains
full-history restore and hook semantics; automatic incremental writes are
selected separately as described below. Compaction-aware active recovery is
separate work. Sync stores also expose `aload_tail()` and `aappend_state()`
wrappers. Providers without this capability retain their
existing APIs and raise `NotImplementedError` for the optional methods.

For segmented checkpoints, suffix recovery reads the requested pages and at
most one boundary parent, and decodes only the suffix payloads. It validates
those pages and payloads, rather than untouched cold payloads. `load_state()`
continues to validate the complete history. With `limit=0`, recovery reads only
control state and validates no history page or payload; the base alone does not
prove archive integrity. Inline legacy manifests require reading their inline
list, and control metadata may itself be large.

Incremental append writes new payloads and changed manifest pages while reusing
complete prefix pages. It validates the prefix and checks item identities
before publication. After a full scan, SQLite can reuse that validation for a
consecutive append to the same segmented checkpoint. An intervening database
write, reopening the store or an ID outside the known free range requires
another scan. The Agent still checks the live messages on each save, and
cleanup can traverse retained roots. Commit time and memory can therefore
grow with history. A failed append leaves the previous checkpoint intact.

### Automatic Agent checkpoint writes

The Agent uses incremental appends within a run when the store advertises
`supports_agent_incremental` and returns atomic commit provenance. The first
checkpoint of a new run, and the first checkpoint after recovery, uses a full
commit. Later checkpoints can append only the new occurrences while preserving
the full canonical history.

Before selecting an append, the Agent checks the run identity, revision and
store routing, then checks the fingerprint of the previously committed items.
When `ChatMessages` owns all its items, consecutive saves can continue the
hash from the last checked position. Reading an item by index or iterating
the timeline returns mutable references. Subsequent saves then recheck the
entire prefix so that a hook can safely edit an earlier message. An edit,
reorder, insertion or truncation in that prefix uses a full commit.
Removing control fields also requires a full commit because incremental
updates merge fields. Unsupported snapshot values or providers without the
capability retain the full path. This includes full-commit overrides installed
on the built-in stores: the optimization does not bypass their custom checks.
Custom providers must explicitly advertise the Agent capability when their
append operation preserves those checks.

The remembered base and fingerprint belong to the live `AgentRun`; they do not
retain another full history and are not serialized into extensions or budgets.
A process restart starts with a cache miss and a full checkpoint. Context scopes,
streaming finalization, hooks, tool results and turn indexes continue to see the
complete history. A failed append propagates its persistence error rather than
silently retrying as a full overwrite in the same checkpoint operation.

The live conversation still contains the full history. Model input preparation,
full commits, checks after mutable access and cleanup of retained references
can still cost more as the history grows.

Automatic compaction currently cuts at completed-turn boundaries. A single
active task cannot compact its own growing tool trajectory until that turn is
completed; earlier completed turns can still be compacted. Measure a long active
task separately from many completed tasks sharing one thread. Reducing local
checkpoint writes alone does not bound either trajectory's model input.

### Offline extension matrix

Run the same tool trajectory with fresh agents and stores for each combination:

```bash
uv run python scripts/validate_agent_runtime.py --matrix
uv run python scripts/validate_agent_runtime.py --profile combined --interactive --events
```

The matrix crosses approval and denial with three profiles: `baseline` (Agent
defaults), `workspace` (dynamic workspace guidance), and `combined` (workspace,
fixed fixture date, few-shot guidance and a seven-round tool budget). The budget
allows the six tool rounds to complete; terminal exhaustion is not covered by
this scenario. Each profile checks prompt sections do not accumulate on resume,
file effects, streamed events, checkpoint history and image inbox provenance.
The matrix emits a JSON array identifying each profile and decision. It is
offline only; Bash remains simulated and files remain in memory. This is not
yet coverage of every extension, cancellation or a real local workspace.

The pytest harness regressions additionally cross a one-round terminal budget
with approval/denial on memory and local backends. Local tests use pytest-created
temporary directories, never the repository workspace. They verify the diff,
pause/resume, completed checkpoint and actual disk effects, with no extra model
request after the final tool round. This coverage does not enable a local CLI
mode or a host process executor.

Resume regressions also approve a proposed write and then revoke permissions,
change the principal, edit the file from the host, or interrupt through AgentInbox
before resuming the event stream. They check that no tool starts, no additional
model request occurs, the approval stays unconsumed and the current file survives.
Changed authority or content requires host reconciliation; an inbox interruption
records an interrupted checkpoint instead of a completed run.

External cancellation tests trigger an `AbortSignal` while the model or an async
tool is waiting. The Agent event stream raises `TaskInterruptRequestedError`,
the pending coroutine runs its cleanup, and the checkpoint is interrupted rather
than completed. Tests synchronize with events instead of timing sleeps. These
checks cover cooperative async cancellation, not rollback of completed external
effects or termination of an uncooperative host process.

The cancellation scenario then reuses the same Agent with a fresh run and abort
signal, both in the original thread and in a different thread. The new run must
complete one tool call with a fresh tool budget, without duplicating workspace
guidance or modifying the interrupted run's checkpoint. This is a new execution,
not replay or reconciliation of the interrupted operation's external effects.

Inbox outage tests inject a checkpoint failure after a queued text or image has
been incorporated into the conversation. The notification remains available;
after storage recovers, retry produces one committed delivery and excludes the
uncommitted assistant response. The model request is repeated in this scenario:
delivery deduplication does not mean exactly-once provider requests.

Consumer lifecycle tests explicitly close `stream_events()` while a model or
async tool is waiting. Closure must cancel and clean up the operation, leave an
interrupted checkpoint, and be safe to repeat. These tests do not establish a
bounded event queue or memory guarantees for slow consumers.

A separate finite slow-consumer case pauses reads until the producer commits,
then drains the buffered events. It verifies all 32 Unicode text deltas arrive
in order and match the checkpoint, followed by one terminal event. This checks
lossless delivery for that workload, not backpressure or an unlimited-load bound.

Artifact integration tests combine a protected write, approval or denial,
workspace guidance and an artifact response split into one- or seven-character
chunks. Event deltas and the final event contain the expanded report, while the
checkpoint and the next run's model input retain the original reference.
Unknown references remain literal and escaped references are not expanded.
The subsequent turn also checks that renderer state and prompt sections do not
leak across runs. Artifact registration is host-owned in these tests; this is
not automatic file loading or durable storage of artifact contents.

Compaction integration tests begin with a completed turn, compact that prefix,
open a work scope, pause for a write approval, then close the scope after approval
or denial. The three-round budget must survive the pause and scope transitions.
They verify one compaction, no pending tool calls in the compactor input, retained
original history, a closed child branch and the expected filesystem effect.
Compaction here precedes the protected call; the scenario does not authorize
rewriting a pending approval or compacting an unfinished tool batch.

Concurrency tests run two threads through the same Agent and tool library,
sharing the approval journal and checkpoint store. A barrier overlaps model
requests; each scope has its own workspace, principal and resource grants.
The runs deliberately reuse run and tool-call IDs while one write is approved
and the other denied. Tests verify separate approval IDs and previews, scoped
prompt permissions, independent budgets, file effects and checkpoint histories.
This is in-process concurrency over separate memory workspaces, not a guarantee
of transaction isolation for writers sharing the same physical file.

The process durability suite also runs a three-process approval scenario: pause
through the event stream, persist approval or denial and abruptly exit, then
reconstruct the Agent with SQLite stores in another process. Resume must settle
the terminal tool round without another model request or approval prompt. The
external effects database contains one entry after approval and none after
denial. This covers process death before dispatch, not a universal exactly-once
claim; separate reconciliation tests cover death after an external effect.

## Real isolated Bash with Docker

`DockerWorkspaceBackend` combines existing local workspace tools with
`DockerProcessExecutor`. Install a local Linux Docker daemon/CLI and provision a
trusted image containing Bash (and other programs you intend to expose). The
adapter never pulls images automatically. Prefer an immutable image ID/digest.

```python
from msgflux.runtime import (
    AgentWorkspace, DockerLimits, DockerWorkspaceBackend, PermissionSet,
)
from msgflux.nn import Agent
from msgflux.tools.builtin import BashTool

backend = DockerWorkspaceBackend(
    "/absolute/project/path", image=trusted_image_id,
    limits=DockerLimits(memory_bytes=256 * 1024 * 1024, pids=64, cpus=1),
)
workspace = await AgentWorkspace.open(
    backend,
    "project",
    permissions=PermissionSet(["process.execute", "process.workspace"]),
    write_guarantee="cooperative_compare",
)
try:
    agent = Agent(
        name="docker-workspace-agent",
        model="openai/gpt-4.1-mini",
        workspace=workspace,
        tools=[BashTool()],
    )
    result = await agent.acall("Run printf 'hello' in the workspace")
finally:
    await workspace.aclose()
```

This gives the Agent a workspace whose ceiling permits process execution and
the whole-workspace mount. Bash runs in an ephemeral container and returns its
`ShellResult` to the Agent, which produces the user-facing answer. Add exact
filesystem grants to the workspace ceiling when the Agent also uses file tools.

`process.workspace` is an explicit **whole-workspace read/write/delete grant**
for shell processes, not an alias for `filesystem.read`. The adapter refuses a
mount when only individual file permissions are provided. The runtime resolves
this grant to the selected workspace's concrete root resource before executor
authorization. Relative Bash paths
start at the configured virtual cwd, mapped into `/workspace`; shell absolute
paths refer to the container, while file-tool paths remain virtual workspace
paths. The daemon mount path must refer to this same local machine.

Each command has a private container with network disabled, a read-only image
root, capabilities dropped, no-new-privileges, a non-root host UID/GID, PID and
memory limits, CPU quota and a limited `/tmp`. Only the selected workspace is
bind-mounted; recursive submounts are disabled. Image defaults are host-trusted;
application environment variables and credentials are not copied. This uses
[Docker run/create controls](https://docs.docker.com/reference/cli/docker/container/run/)
and [resource limits](https://docs.docker.com/engine/containers/resource_constraints/).

Output is drained incrementally with backpressure. Timeout, cancellation and
sink failures reap the CLI and explicitly remove the named container (including
children). Cancellation waits for cleanup. Daemon failures may require host
reconciliation; the exception notes identify the container. Abrupt host process
death cannot run Python cleanup: the host must reconcile containers carrying
`msgflux.executor=ephemeral`. There is no distributed lease/reaper in this adapter.
Closing a binding requires the host to drain active calls first.

This is not protection against a compromised daemon/kernel, hostile local
administrators or concurrent replacement of the host mount path. Workspace
filesystem writes are real and are not rolled back. Memory/CPU/PID limits do not
provide a disk quota for arbitrary shell writes. `socket_path` may select another
trusted local Unix socket; remote daemon contexts are not supported. Do not
expose daemon access itself to the model.

To run deterministic real-container validation after provisioning
`python:3.12-slim` locally:

```bash
MSGFLUX_TEST_DOCKER=1 uv run pytest -q tests/test_docker_executor.py
```

These tests create temporary workspaces and owned containers; they never mount
the project source or the application's existing result store. They verify that
an individual file grant cannot launch a mounted container, a host-only
environment variable is absent inside it, and the daemon has removed the
ephemeral container after success, output-limit failure, timeout, cancellation,
or output-sink failure.
