# Agent Extensions

An `AgentExtension` packages hooks and tools behind one removable capability.
Use a plain `Hook` for one interception point; use an extension when a feature
owns several pieces that should be installed and removed together.

To distribute an extension as an installed Python package and select it by
name in `config.toml`, see [Installed Agent Extension Packages](extension-packages.md).
That guide includes two small implementations, packaging metadata, discovery
commands, and constructor options. Ordinary Python usage through
`Agent(extensions=[...])` does not require package entry points.

## Define An Extension

### Durable run state

Use `self.state()` for ephemeral per-execution values and `self.durable_state()`
for serializable values that must survive checkpoint resume. Both are isolated
between concurrent runs of the same Agent; neither should be stored on the
extension instance. Durable state is restored before `before_resume` hooks.

```python
from msgflux.nn import AgentExtension
from msgflux.nn.hooks import Hook


class RequestCounter(AgentExtension):
    def __init__(self):
        super().__init__("request_counter")

    def hooks(self):
        return (Hook(event="before_request", handler=self.count),)

    def count(self, context):
        state = self.durable_state()
        state["requests"] = state.get("requests", 0) + 1
```

This counter resumes from the last successful checkpoint. A new `run_id` starts
with empty extension state. With built-in checkpoint stores, Agent commits the
snapshot and its checkpoint event atomically using an expected revision. A
stale writer raises `CheckpointConflictError` without replacing another writer's
state. This does not make external tool side effects exactly-once.

Custom stores retain the snapshot API. Opt into `supports_atomic_commit=True`
only when `commit_state()` provides the same atomic compare-and-swap contract.

### Hooks and tools

```python
from msgspec.structs import replace

import msgflux.nn as nn
from msgflux.nn.hooks import Hook, ModelContext


class TenantContext(nn.AgentExtension):
    def __init__(self, tenant_client):
        super().__init__("tenant_context")
        self.tenant_client = tenant_client

    async def add_context(self, ctx: ModelContext):
        profile = await self.tenant_client.get_profile(ctx.vars["tenant_id"])
        return replace(
            ctx,
            system_prompt=(
                f"{ctx.system_prompt}\n\nTenant profile: {profile}".strip()
            ),
        )

    def hooks(self):
        return (
            Hook(event="transform_system_prompt", handler=self.add_context),
        )
```

Install it when constructing the Agent:

```python
agent = nn.Agent(
    name="support",
    model=model,
    extensions=[TenantContext(tenant_client)],
)

response = await agent.acall(
    "Summarize the open requests.",
    vars={"tenant_id": "acme"},
)
```

Async handlers are awaited in registration order. The active
`ExecutionScope.abort_signal` is observed while a handler waits, so aborting a
run cancels its in-flight handler instead of waiting for network I/O to finish.

## Add Tools

Return ordinary msgFlux tools from `tools()`:

```python
class CustomerActions(nn.AgentExtension):
    def __init__(self, client):
        super().__init__("customer_actions")
        self.client = client

    def tools(self):
        async def get_customer(customer_id: str) -> dict:
            """Get a customer by id."""
            return await self.client.get_customer(customer_id)

        return (get_customer,)
```

The Agent registers the tool in its existing `ToolLibrary`, preserving the
normal schema, injection, telemetry, tool events, and abort behavior.

## Register And Remove

Registration returns an ownership handle:

```python
handle = agent.register_extension(
    "customer_actions",
    CustomerActions(client),
)

handle.remove()
```

`remove()` disables extension hooks for new runs immediately. A run that
already started keeps the extension snapshot it began with, and cleanup waits
until those runs finish. Tools contributed through the Agent's `ToolLibrary`
remain registered until that cleanup boundary; a concurrent run started during
removal may still observe them. Configure extensions before serving concurrent
requests when the tool surface must remain fixed.

Use async removal only when the extension itself owns asynchronous cleanup:

```python
await handle.aremove()
```

If the caller is cancelled while `aremove()` waits for active runs, the Agent
keeps the removal and runs `aon_remove()` after those runs release their
snapshots. Stop active Agent calls before invoking `Agent.aclose()`. It waits
for detached stream finalizers and pending async extension cleanup before closing
Agent-owned stores. Cleanup failures are reported by `aremove()` or `aclose()`.

Registration and removal are intentionally not context managers. Keep the
handle when ownership is temporary, or remove by name with
`agent.remove_extension("customer_actions")`.

## Hooks And Extensions

`hooks=` remains a public low-level API. Extensions compose that API; they do
not replace it. This separation keeps stable lifecycle boundaries reusable by
application hooks, guards, skills, and conversation compaction.

Agent-specific lifecycle payloads derive from `AgentContext`, which carries the
active execution `scope` and runtime `vars`. `ModelContext` adds the rendered
`prompt` and a read-only active `tool_catalog`; `OutputContext` adds the settled
presentation-only `output`. The catalog is available so prompt extensions can
describe the active tools, but this hook does not change the request tool
surface. Use `msgspec.structs.replace` to modify supported fields. Avoid storing
per-run data on the extension instance because one Agent may execute multiple
threads concurrently.

Extensions can intercept the request at progressively narrower boundaries:

- `transform_context` changes conversation messages through
  `ConversationContext`.
- `transform_notifications` filters pending non-control notifications.
- `transform_tool_catalog` changes the logical tools available to the request.
- `transform_system_prompt` changes only the rendered prompt.
- `before_request` receives the final provider-neutral `ModelRequestContext`.
- `after_response` receives a settled `ModelResponseContext`.
- `resolve_tool_feedback` receives canonical tool intents and outcomes before
  the Agent either continues the model loop or returns.
- `before_run_end` and `after_run_end` surround the final durable checkpoint.

Use the earliest boundary that owns the information being changed. For
example, filtering tools in `before_request` is possible but makes prompt
guidance inconsistent; `transform_tool_catalog` updates both surfaces together.

## Built-In Prompt Extensions

Optional prompt capabilities use the same removable contract as application
extensions. Add `CurrentDateExtension` when the model needs the current UTC
date; tool usage guidance is supplied by `ToolUsageGuidanceExtension`. Both
append their sections through `transform_system_prompt`, leaving the Agent's
canonical `system_prompt` unchanged. Passing `examples=` installs the same kind
of removable capability through `FewShotExamplesExtension`.

You can install or replace them explicitly:

```python
agent = nn.Agent(
    name="support",
    model=model,
    extensions=[
        nn.CurrentDateExtension(),
        nn.ToolUsageGuidanceExtension(),
    ],
)
```

If an explicitly supplied extension uses one of those names, the Agent does not
also install the matching built-in. Their names are `current_date` and
`tool_usage_guidance`, so they can be removed like any other extension.

## Conversation Compaction

`CompactionExtension` is opt-in. It contributes a `before_compaction` hook that
compares the Model's input-token estimate with `CompactionPolicy`, then approves
or skips creation of a complete context view. The Agent owns the completed-turn
boundary and checkpoint; the Model owns token counting and provider-specific
compaction.

```python
agent = nn.Agent(
    name="support",
    model=model,
    extensions=[
        nn.CompactionExtension(
            nn.CompactionPolicy(trigger_ratio=0.8)
        )
    ],
)
```

See [Conversation Compaction](compaction.md) for threshold configuration,
portable versus provider views, replay behavior, and execution events.

Unlike observation or transformation hooks, compaction also declares the
`context_compaction` runtime capability. Capabilities explicitly activate an
Agent coordination path; a hook with a matching event name alone cannot turn
that path on. Custom extensions can declare it with:

```python
from msgspec.structs import replace

import msgflux.nn as nn
from msgflux.nn.hooks import BeforeCompaction, Hook


class CustomCompactionExtension(nn.AgentExtension):
    def __init__(self):
        super().__init__("custom_compaction")

    def capabilities(self):
        return (nn.CONTEXT_COMPACTION_CAPABILITY,)

    def decide(self, ctx: BeforeCompaction):
        if ctx.context_capacity is None:
            return replace(ctx, action="skip")
        trigger = int(ctx.context_capacity * 0.7)
        return replace(
            ctx,
            trigger_tokens=trigger,
            action=(
                "compact"
                if ctx.estimated_input_tokens >= trigger
                else "skip"
            ),
        )

    def hooks(self):
        return (Hook(event="before_compaction", handler=self.decide),)
```

Capability names are validated at registration and remain visible to runs that
already captured the extension snapshot, even if the extension is concurrently
removed for newer runs.

## Tool Feedback Extensions

After the ToolLibrary returns canonical outcomes, the Agent runs
`resolve_tool_feedback`. The default action is `"continue"`, which sends the
outcomes back to the Model. `DefaultToolFeedbackExtension` is installed by
default under the name `tool_feedback`; it converts `direct`, `handoff`, and
`call_as_response` feedback into an Agent return value.

The first extension that returns `action="return"` ends the feedback chain.
Handlers therefore run sequentially and cannot overwrite an earlier return
decision. A model response mixing different return modes is rejected because
there is no unambiguous owner for the final output.

Replace the built-in by supplying an extension with the same name. This example
adds an application-specific `approval` feedback mode:

```python
from msgspec.structs import replace

import msgflux.nn as nn
from msgflux.tools.config import tool_config
from msgflux.nn.hooks import Hook, ToolFeedbackContext


class ApprovalFeedback(nn.AgentExtension):
    def __init__(self):
        super().__init__("tool_feedback")

    async def resolve(self, ctx: ToolFeedbackContext):
        modes = {outcome.feedback.name for outcome in ctx.outcomes}
        if modes == {"approval"}:
            return replace(
                ctx,
                action="return",
                output={"status": "awaiting_approval"},
            )
        return ctx

    def hooks(self):
        return (Hook(event="resolve_tool_feedback", handler=self.resolve),)


@tool_config(feedback="approval")
def request_deployment(environment: str) -> str:
    """Prepare a deployment request for review."""
    return f"deployment:{environment}"


agent = nn.Agent(
    name="operator",
    model=model,
    tools=[request_deployment],
    extensions=[ApprovalFeedback()],
)
```

With `config={"return_messages": True}`, a mapping returned from the feedback
hook keeps its own keys and gains a `messages` entry. Scalar return values use
the standard `response`/`messages` envelope, matching other non-tool responses.

Replacing `tool_feedback` also removes the standard return behavior. If a
custom extension should only add a new mode, give it another name and install
it alongside `DefaultToolFeedbackExtension`.

Feedback hooks run after the tool results have entered the conversation, for
both native tool calls and `ToolFlowControl` schemas such as `ReAct`. Returning
from a feedback hook therefore preserves the completed tool interaction for
the next turn and for checkpoint restoration. The example above also works
with `generation_schema=ReAct`; its hook receives the same canonical intents
and outcomes, while ReAct records observations in its own history format.

External cancellation of `agent.acall(...)` settles the run as interrupted
before propagating `asyncio.CancelledError`. The checkpoint closes pending
native tool calls with interrupted outcomes, and terminal observers see the
interruption. A pause requested while processing tools is persisted as paused.

Use `self.state()` when hooks in the same run need to share temporary data:

```python
class ContextAnalysis(nn.AgentExtension):
    def __init__(self, analyzer):
        super().__init__("context_analysis")
        self.analyzer = analyzer

    async def analyze(self, event):
        self.state()["analysis"] = await self.analyzer.acall(event.message)
        return event
```

The state is namespaced by Agent and extension and shared by hooks and tools
within one invocation. Nested or concurrent Agent calls with different execution
scopes receive independent state, even when they use the same Agent instance.
Returning from a nested call restores the parent's state. Temporary state is
not persisted in checkpoints and must not hold durable conversation state.

## Project Instructions From AGENTS.md

`AgentsFileExtension` adds a project instruction file to the model-facing system
prompt. It is opt-in and reads from the current directory of the **live
workspace**, independently of the Python process's working directory.

```python
from msgflux import Model
from msgflux.nn import Agent, AgentsFileExtension
from msgflux.runtime import AgentWorkspace

agent = Agent(
    name="coder",
    model=Model.chat_completion("opencode-go/deepseek-v4.1-flash"),
    workspace=AgentWorkspace.local("/path/to/project"),
    extensions=[AgentsFileExtension()],
)
```

This Agent receives the project instructions before each model request. The
extension tries `AGENTS.md`, `Agents.md`, then `agents.md`, using the first
existing file. It does not concatenate variants. A blank winning file disables
the section even if a lower-priority variant has content. Missing files, empty
content or the absence of a workspace leave the system prompt unchanged.

The read follows the workspace's read permissions and backend file rules; it
needs no directory listing. It does not search ancestor directories, recurse
into subdirectories or load a file from the process cwd as a fallback. Set the
workspace cwd to choose the project directory.

Instructions are reread on each model request, including prompt warmup. Edits
therefore appear on the next request. The extension preserves the base prompt
and does not append instructions to canonical conversation messages or store a
second copy in checkpoint history. Async Agents use the existing asynchronous
hook dispatch to perform file reads outside the event loop.

Files use UTF-8, with an optional BOM. Reads default to at most 65,536 bytes;
configure `AgentsFileExtension(max_bytes=131_072)` for a larger limit. An
oversized, unreadable, unsupported or invalid UTF-8 file raises its read error
instead of silently dropping or truncating project instructions.

For the local harness, declare the factory in the existing configuration:

```toml
[extensions.agents_file]
factory = "msgflux.nn.extensions:AgentsFileExtension"
```

Then include `"agents_file"` in the desired agent's `extensions` selection, or
use `msgflux extensions add agents_file --agent coding`. This uses the normal
extension configuration workflow; the extension is not automatically installed
in coding presets.
