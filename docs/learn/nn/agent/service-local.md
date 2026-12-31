# Local Service Discovery And Startup

`connect_local_service()` connects to a matching local [HTTP/SSE backend](service-http.md)
and starts one when no process owns the runtime. Several frontends can reuse the
same AgentService. Closing a client or exiting its launcher leaves the daemon
running, including while an Agent works or waits for approval.

Install `msgflux[service]` for server support. For the Coding harness, use
`msgflux[coding,service]` so workspace query tools (`grep`, `glob`, and
`ls`), including those selected by read-only agents, have their optional
dependencies available:

```bash
uv add 'msgflux[coding,service]'
```

The process manager uses POSIX locks; the native HTTP client remains usable on
other platforms.

## Choose An Event Loop

Set `MSGFLUX_EVENT_LOOP` before importing msgFlux or starting the daemon.
The setting applies to the local service and asynchronous executor workers.
An application hosting the HTTP adapter keeps control of its own event loop.
Restart any existing daemon for the change to take effect.

```bash
uv add 'msgflux[service,zuvloop]'
MSGFLUX_EVENT_LOOP=zuvloop uv run msgflux service serve
```

This installs the optional backend and starts the configured service with
zuvloop. The default, `auto`, prefers uvloop on CPython outside Windows
and otherwise uses the current asyncio policy. Explicit choices are
`asyncio`, `uvloop` and `zuvloop`. An unavailable explicit backend raises
an error. To select the standard library, run
`MSGFLUX_EVENT_LOOP=asyncio uv run msgflux service serve`.

The [zuvloop 0.0.22 wheels](https://pypi.org/project/zuvloop/0.0.22/#files)
target CPython 3.12–3.15 on Linux, macOS and Windows (x86-64 and ARM64).
Free-threaded wheels cover 3.14 and 3.15 only. Check the wheel tags for
your OS and C library. The local process manager still requires POSIX.

## Automatic Endpoint Discovery

`connect_local_service()` ensures that the configured backend is ready before
returning an owned HTTP client. It checks authenticated health and instance
identity, reuses a matching server, or starts one when no process holds its
lifetime lock. Concurrent callers coordinate through the startup lock and receive
independent clients for the same daemon.

The default `~/.msgflux/runtime/daemon.json` stores the URL, including its actual
port, instance ID, PID, configuration identity and authentication token. The
server publishes this owner-only record atomically after its health check passes.
Graceful shutdown removes only the record belonging to that instance. If a
process crashes, discovery removes the stale record after verifying that no
process owns the lifetime lock and starts a replacement.

Use the client to discover the URL without reading the private record yourself:

```python
from msgflux.runtime.service.local import connect_local_service

async def discover_backend():
    client = await connect_local_service()
    try:
        return client.base_url
    finally:
        await client.aclose()
```

This example returns the validated backend URL. Closing the client releases its
HTTP pool and leaves the daemon running. Discovery is a step within connection;
it does not guarantee the server will remain alive for subsequent requests.

## Register Agents From TOML

Start the coding backend from your project directory:

```bash
uv run --extra service msgflux service
```

When the default `~/.msgflux/config.toml` does not exist, the launcher creates a
starter file. Set a model in that file before launching the service: msgFlux does
not guess a provider or model. Missing model configuration produces an actionable
error before a daemon starts or opens its store. You can provide the default at
initialization with `msgflux init --model provider/model-id`, or edit
`defaults.model` afterward. Once configured, construction remains lazy: starting
the service does not call a model or create a conversation directory. Coding
agents read their selected provider credential from a named account bundle only
when a model request needs it.

To create the file without starting the server:

```bash
uv run --extra service msgflux init
```

To initialize with a model already selected:

```bash
uv run --extra service msgflux init --model provider/model-id
```

For initialization from the SDK:

```python
from msgflux.runtime.service.local.manifest import (
    default_service_config_path,
    initialize_service_config,
)

config_path = initialize_service_config(
    default_service_config_path(),
    model="provider/model-id",
)
```

This creates `~/.msgflux/` and its starter config without starting the backend.
Call `await connect_local_service()` when you need a running service.

The `--model` option applies only when creating a new file. Initialization never
overwrites an existing config.

Without `--model`, the generated backend configuration contains:

```toml
[defaults]
agent = "coding"
account = "default"
# Choose a model available to your configured provider, for example:
# model = "provider/model-id"
# reasoning_effort = "medium"
# agent_dir = "~/.msgflux" # required only when runtime_dir is non-default

[agents.coding]
preset = "coding"
subagents = ["explorer", "builder"]

[agents.explorer]
preset = "explorer"

[agents.builder]
preset = "builder"
```

`coding`, `explorer`, and `builder` are registered agent IDs. Each builtin entry
selects one preset; the ID itself can be customized. Initialization never
overwrites existing files, renames agents, or changes conversation bindings.
Older files using `harness` need the migration described below; an existing
`lite-coding` ID can be retained with `preset = "coding"`.
`defaults.agent` selects the agent used by `open_thread()` when the caller omits
an agent ID. Reopening a thread retains its original agent binding. The service
registers all entries and resolves a separate AgentSession for each conversation
thread.

A coding entry can override `model` and `reasoning_effort` at agent level.
Otherwise it inherits the declared defaults; omitted `reasoning_effort` uses
`medium`. The runtime does not select another
model or account when a request fails. Credentials are not copied into the TOML
file.

`defaults.account` selects the account for new prompt executions and defaults to
`"default"`. `defaults.accounts_dir` optionally selects the credential bundle
root. A relative path is resolved from the config file's directory; when omitted,
the root is `~/.msgflux/accounts/`. Under that root, each account has a separate
directory and credential record for each provider. For example, configure an API key without
putting it in TOML:

```bash
msgflux accounts login openai --account-name work
msgflux accounts inspect work
```

The first command prompts for the key and stores it in the `work` bundle. The
second lists configured providers and status without printing credentials. The
`msgflux accounts` commands use `~/.msgflux/accounts/` unless `--accounts-dir`
is supplied. Set `defaults.accounts_dir` to use another root for the service.
Provider and account records are read from that root only; the coding harness
does not fall back to a process environment key or another account when a
credential is missing. API-key providers are discovered from msgFlux's model
provider registry. The managed native OAuth adapter currently supports
`openai-codex`; registering an API-compatible provider does not imply that its
OAuth login is supported.

An interactive client can receive the OAuth instructions as the provider
prints them. Pass a synchronous callback to `Accounts.login()`.

```python
from msgflux.accounts import Accounts

await Accounts().login(
    "openai-codex", account_name="work", on_message=show_login_line
)
```

Here `show_login_line` displays each line in the active login view. Treat the
instructions as temporary because they can include a sign-in URL. The managed
account is updated after authentication succeeds.

This automatic resolver setup applies to coding harness entries. A custom
`factory` entry owns its model construction and must attach `Accounts.resolver()`
to models that should use managed credentials.

The CLI can select a different account for one new prompt. The account is
recorded with the admitted run, so retries with the same request ID reuse that
run and its account. Resume uses the recorded account even if
`defaults.account` has changed. Admissions created before account selection was
persisted keep an unknown account; managed authentication reports that identity
cannot be recovered and requires a new execution with an explicit selection.

### Browser Access

For a browser frontend on a different origin, configure the HTTP adapter:

```toml
[http]
cors_allow_origins = ["http://localhost:3000"]
```

CORS is disabled when the list is empty or omitted. Use exact HTTP(S) origins,
or `["*"]` alone to allow every browser origin. The API still requires the
daemon's bearer token; cookie credentials remain disabled.

Use the generic configuration commands to update the complete origin list:

```bash
msgflux config set http.cors_allow_origins '["http://localhost:3000"]'
msgflux config get http.cors_allow_origins
msgflux config set http.cors_allow_origins '["*"]' --config ./service.toml --json
msgflux config unset http.cors_allow_origins
```

`set` replaces the complete list; `unset` removes the stored override and returns
to disabled CORS. The wildcard must be the only entry. Invalid combinations are
rejected before the file is changed. These commands preserve unrelated sections,
comments, and file permissions and do not start the daemon or read credentials.

Restart the service to apply changes. `config get` reads stored values;
`service inspect` reports the policy loaded by the running daemon. An omitted
key has no stored value to read. Editing the file does not change the running
snapshot.
See [Browser Clients And CORS](service-http.md#browser-clients-and-cors) for
embedded configuration and streaming browser clients.

### Response Compression

Negotiated response compression is enabled by default. To disable it, use the
existing HTTP table:

```toml
[http]
compression = false
```

The default is `true`. Clients advertise the encodings they support; the
service can select zstd, gzip, or an uncompressed response. The service extra
includes the zstd codec. Compression is incremental for live SSE observations
and does not change the snapshot or event schemas.

Validate the file and restart the daemon to apply this policy. `msgflux service
inspect --json` reports the loaded `http.compression` value, and the text view
shows whether compression is negotiated or disabled. CORS origin edits preserve
this setting. See [response compression](service-http.md#response-compression)
for embedded servers, codec negotiation, and event-size limits.

### Builtin And Custom Subagents

Every agent entry declares exactly one of `preset` or `factory`. A preset
selects a builtin agent definition and its implementation, instructions,
description, tools and permissions. The implementation is resolved internally;
there is no separate `harness` setting in TOML.

The `coding` preset preserves the generic coding agent defaults. The Explorer
investigates code and web sources and reports concise findings with file
references and source URLs:

```toml
[agents.explorer]
preset = "explorer"
```

The starter configuration also includes a Builder:

```toml
[agents.builder]
preset = "builder"
```

| Preset | Workspace permissions | Default tools |
| --- | --- | --- |
| `coding` | `read`, `write`, `execute` | Bash, Read and the model's editing tools. |
| `explorer` | `read` | Read, Ls, Glob, Grep, WebFetch and WebSearch (all active). |
| `builder` | `read`, `write`, `execute` | Bash, Read and the model's editing tools. |

Role presets attach standard `usage_guidance` to each configured child.
`AgentTool` aggregates it using the actual child IDs and the normal
`tool_usage_guidance` mechanism renders it for the model. The parent's custom
base prompt is preserved. The parent sends repository exploration and web
research to the Explorer and consumes its concise findings instead of raw search
output. Independent implementation work can go to the Builder. The Builder uses
Bash for focused local searches; its defaults contain no web tools or separate
Ls/Glob/Grep tools. Both presets remain subject to the caller's effective
permissions.

WebSearch defaults to Firecrawl Keyless and needs no engine setting or key.
Set `MSGFLUX_TOOL_WEB_SEARCH_ENGINE` to override it. WebFetch defaults to
markdown.new with Firecrawl fallback. Free service quotas still apply; quota
and provider failures are reported to the tool caller. See
[Web Fetch](../../retrievers/web_fetch.md) and
[Web Search](../../retrievers/web.md) for provider configuration.

List `explorer` in a parent's `subagents` to expose it through AgentTool.
Explicit `description`, `permissions`, tools and `prompt_file` override preset
defaults, including empty tool/permission lists. For example, overriding
`tools.active` replaces that whole preset list. To move a tool from active to
deferred, override both lists so the tool is not selected twice. A prompt file replaces preset
instructions while preserving host context and effective permissions. Models and
reasoning continue to inherit `[defaults]`; presets never choose credentials.

For a custom reviewer:

```toml
[agents.reviewer]
preset = "coding"
description = "Review changes for defects and missing tests."
prompt_file = "prompts/reviewer.md"
permissions = ["read"]
```

The same resolution is available to Python hosts:

```python
from msgflux.coding.config import coding_agent_options

explorer = coding_agent_options(
    "explorer", "provider/model-id", preset="explorer",
)
```

Use these resolved options with `create_coding_session_factory()` and a
`CodingAgentCatalog` as the existing factory does. Trusted application `factory`
entries own their construction; they do not accept `preset` or coding options.

### Migrating Earlier Configurations

The former `harness` selector is rejected. For each builtin agent:

- replace a standalone `harness = "coding"` with `preset = "coding"`;
- when `preset = "explorer"` or `preset = "builder"` already exists, remove
  the `harness` line and keep the preset;
- keep custom `factory = "module:factory"` entries as they are, without a preset.

Agent IDs, models, account names, explicit tool overrides and other settings do
not need to change. `msgflux config validate` checks the migrated file. The
initializer does not rewrite an existing config for you.

### Tools And Subagents

Tool defaults stay in the selected preset; they are not expanded or written
back into the TOML. A clean entry such as `preset = "builder"` follows the
model-specific workspace defaults. Explicit `[agents.ID.tools]` tables are
optional overrides, including empty lists. To move the Explorer's web search
into deferred loading explicitly:

```toml
[agents.researcher]
preset = "explorer"

[agents.researcher.tools]
active = ["workspace", "web_fetch"]
deferred = ["web_search"]
```

This replaces both tool lists for `researcher`; the preset's read-only
permissions still apply. `msgflux agents inspect researcher --json` shows the
resolved active/deferred tools of the running service without materializing
those defaults in the file. Changes require reloading the service.

`workspace` expands into the tools appropriate to the model. OpenAI models use
Bash, Read and ApplyPatch; other models use Bash, Read, Edit and Write.
For non-OpenAI agents with read/write permissions but no execute permission,
`workspace` also includes Delete. When Bash is available, deletion goes through
Bash instead of adding a redundant tool. Explicitly selecting `delete` in
`active` or `deferred` still adds it, subject to workspace permissions.
Routed model IDs starting with `openai/` follow the same OpenAI selection.
Individual builtin names, such as `read`, `bash` or `web_fetch`, can also be
selected. An omitted tools table enables `workspace`; explicit `active = []`
permits no active tools. `active` sends the complete tool schema, while `deferred`
uses the existing tool-discovery flow.

Declaring `subagents` automatically adds AgentTool for those children; no `agent`
tool selector is needed. The coding example can dispatch to `explorer` and `builder`; each
child uses its own configured model and inherits the parent's durable execution scope. Child calls return settled
output to AgentTool; the parent uses streaming for frontend observation. Child
references must select builtin presets and cannot form cycles. Individual
tools can be deferred. The harness explicitly enables default usage guidance for its configured tools.

### Workspace Permissions

Use `permissions` on each coding agent. Omitting it enables
`["read", "write", "execute"]`; `permissions = []` disables workspace access.

| Permission | Authority |
|------------|-----------|
| `read` | Read files, list directories, and search the workspace. |
| `write` | Create, edit, and delete workspace files and create directories. |
| `execute` | Run commands with the configured executor. |

`workspace` selects only tools permitted by this list. Without `execute`, it
adds Ls, Glob and Grep for navigation when `read` is enabled. Structured editing
tools require both `read` and `write` to prepare changes against existing files.
Explicitly selecting a tool in `active` or `deferred` without its required
permissions fails validation.

For a read-only explorer, set `permissions = ["read"]`:

```toml
[agents.coding]
preset = "coding"
subagents = ["explorer", "builder"]
# permissions = ["read", "write", "execute"]  # default

[agents.explorer]
preset = "coding"
permissions = ["read"]
```

An explicit read-only `workspace` selection receives Read, Ls, Glob and Grep,
with no Bash or editing tools. The `explorer` preset additionally supplies
active WebFetch and WebSearch. Workspace permissions govern filesystem and
process access; those web tools use their configured network providers.
Every descendant's permissions are intersected with its caller's permissions;
a child cannot grant itself additional authority. Restrictions are enforced by
the workspace, as well as by tool selection.

`execute` authorizes host commands with the local executor, which is not an OS
sandbox. Such commands can read or modify files independently of the `read` and
`write` grants for workspace file tools. Use only `["read"]` when you need a
read-only local agent.

### Prompt Defaults

If `prompt_file` is omitted, the coding harness uses its bundled system prompt.
The default stays in the library and follows library updates; initialization does
not write a `SYSTEM.md` copy. To replace its customizable instructions:

```toml
[agents.coding]
preset = "coding"
subagents = ["explorer", "builder"]
prompt_file = "prompts/coding.md"
```

The file path is resolved against the configuration file's directory. An
explicit missing, unreadable or invalid prompt fails clearly. Workspace context
and tool guidance are still assembled by the harness. The TOML example above
replaces the earlier `[agents.coding]` entry; do not declare the table twice.

### Installed Agent Extensions

Use `extensions` to activate installed `AgentExtension` packages for a coding
agent without replacing its harness factory:

```toml
[agents.coding]
preset = "coding"
extensions = ["prompt_suffix", "request_counter"]

[extensions.prompt_suffix.options]
text = "Keep answers concise and report verification results."
```

Replace the existing `agents.coding` table with this entry rather than declaring
it twice. The named factories come from installed Python package entry points
in `msgflux.agent_extensions`, or an explicit
`extensions.<name>.factory = "module:attribute"` override. Options are factory
keyword arguments; installing or configuring a package does not activate it
until an agent selects its name.

Inspect available names without starting the service or importing plugin code:

```bash
msgflux extensions ls
msgflux extensions inspect prompt_suffix --config ./config.toml --json
```

To edit the existing configuration from the CLI:

```bash
msgflux extensions add request_counter --agent coding
msgflux extensions add prompt_suffix --agent coding --as coding_prompt \
  --option 'text=Keep answers concise and report verification.'
msgflux extensions remove prompt_suffix --agent coding
msgflux extensions inspect coding_prompt --options --json
msgflux extensions remove coding_prompt --agent coding
```

Add `--config PATH` to target another file and `--json` for a mutation receipt
containing the edit result and `restart_required`. Defaults are not copied into
the file. Add validates required arguments and factory signatures before writing;
it does not instantiate an extension. `inspect --options` imports the selected
factory for signature inspection; plain `inspect` remains metadata-only.

Configured options are shared by agents selecting the same name. `--as` adds
an independent registration; remove the original selection, as above, to switch
instead of running both instances. An option change that would affect another
agent is refused. Remove is idempotent and keeps the global factory and options for later
reuse. These commands preserve TOML comments and formatting, and neither install
packages nor start/restart the service. See the package guide below for option
types, quoting, and alias behavior.

Packages must be installed in the server's environment. Each thread/agent
construction receives fresh instances, and subagents need their own explicit
selection. Restart the service after changing installed packages or configured
extensions. See [Installed Agent Extension Packages](extension-packages.md)
for complete Python examples, installation commands, duplicate-name handling,
and validation behavior.

### Custom Python Factories

Use `factory` instead of `preset` for agents constructed by application code:

```toml
[defaults]
agent = "assistant"

[agents.assistant]
factory = "my_agents:create_assistant"
```

Save `my_agents.py` in the launch directory or install it in the server environment:

```python
from pathlib import Path

import msgflux as mf
from msgflux.nn import Agent
from msgflux.runtime import AgentSession


async def create_assistant(thread):
    model = mf.Model.chat_completion(
        "openai-codex/gpt-6-luna", reasoning_effort="medium"
    )
    try:
        agent = Agent(
            name=thread.agent_id,
            model=model,
            agent_dir=Path.home() / ".msgflux",
            config={"stream": True},
        )
        return AgentSession(agent, on_close=model.aclose)
    except BaseException:
        await model.aclose()
        raise
```

Custom factories retain the `ServiceThread -> AgentSession` contract and choose
their models, prompts, tools and resource ownership in code. A factory can be
synchronous or asynchronous. Its module is imported only by the server, before
the admission journal opens; the frontend parses configuration without importing
application modules. `preset` and `factory` are mutually exclusive.

The managed daemon starts Python in safe-path mode, so the launch directory does
not shadow `msgflux` or server dependencies during bootstrap. For an explicitly
configured factory, msgFlux makes the selected launch directory importable only
while importing that factory and during a synchronous factory call; configured
extension factories attached to custom agent factories use the same scoped
behavior. Builtin coding agents load extensions from the server environment;
install their extension packages or explicitly provide their import directory
through `PYTHONPATH`. The directory is not kept on
the daemon's import path for later server imports or while an async factory or
session coroutine runs. Dependencies imported from inside those coroutines must
be installed in the server environment or supplied through an explicitly
exported `PYTHONPATH`, which remains active and is trusted host configuration.

### Selecting And Initializing A File

```bash
uv run --extra service msgflux init --config ./agents.toml
uv run --extra service msgflux service --config ./agents.toml
```

Initialization publishes one complete file with owner-only permissions and never
overwrites an existing file, including one with invalid content. Concurrent
launchers preserve the file published first. Automatic creation applies only
when the implicit default is missing: an explicit nonexistent `--config` fails
until it is initialized. `--config` and `--factory` are mutually exclusive.

Relative config paths use the launch directory selected by `--cwd`. Relative
prompt paths use the config directory. The config's directory does not change
where application modules are imported or select a thread's workspace; pass that
project path when opening a thread. TUI appearance and key bindings belong in a
separate `tui.toml`; this backend file defines agents and service configuration.

### Coding Agent State Directory

The daemon `runtime_dir` stores service metadata and the workspace registry.
Coding Agent checkpoints, approvals, tasks, and inboxes live separately under
`agent_dir/threads/<thread_id>/`. With the default `~/.msgflux/runtime`, the
coding state root is `~/.msgflux`, preserving the usual
`~/.msgflux/threads/<thread_id>/` layout. A custom runtime does not implicitly
claim its parent: set `defaults.agent_dir` for coding agents:

```toml
[defaults]
agent = "coding"
model = "provider/model-id"
agent_dir = "./agent-state"

[agents.coding]
preset = "coding"
```

In TOML, an explicit relative `agent_dir` is resolved from the config file's
directory and `~` is expanded. Custom-factory-only configurations do not need
this coding setting. The Python `create_coding_session_factory(...)` accepts the
same `agent_dir` keyword alongside `runtime_dir`; relative Python paths resolve
from the process working directory.

```python
from pathlib import Path

from msgflux.coding.factory import create_coding_session_factory

session_factory = create_coding_session_factory(
    options=coding_options,
    catalog=coding_catalog,
    config_path=Path("./agents.toml"),
    runtime_dir=Path("./service-runtime"),
    agent_dir=Path("./agent-state"),
)
```

This creates the session factory without creating directories; the selected
`agent_dir` is used for managed coding thread stores when a thread is admitted.

Older releases placed custom-runtime threads at `<old runtime_dir>/../threads/`.
To resume them without moving data, set `agent_dir` to that old runtime parent
(or pass it as the Python factory's `agent_dir`). A non-default runtime without
an explicit root is rejected before the runtime directory is created, and the
error reports the legacy path. Msgflux never moves, merges, or silently switches
thread roots. For the canonical default runtime, omit `agent_dir` to retain the
default layout.

Discovery identifies the config by its canonical path and a SHA-256 digest of
its contents. Editing a running daemon's file does not hot-reload it. A subsequent
connection reports a conflict until an explicit restart rereads the recorded
file. Restart preserves the active source kind and path; use a separate runtime
directory for another source.

Restart stops the current process before starting its replacement. If a new
factory cannot be imported, replacement startup fails and the service remains
stopped. Inspect `daemon.log`, correct the file or module, and reconnect. Admission
and conversation stores are retained. A config change between discovery and
startup fails the identity check. Restart does not provide uninterrupted handover
or roll back application code.

Built-in coding agents retain their local workspace identity in
`runtime_dir/workspaces.sqlite3`, keyed by the immutable thread ID. Recreating
a session or restarting the daemon preserves this identity so pending file
approvals can still be reviewed. The registry verifies the canonical root,
device and inode, backend and resource IDs, and the workspace configuration
revision. A changed root, replaced directory, or changed registered identity
raises `WorkspaceIdentityError` (also a `PermissionError`); the service factory
reports this as `ServiceRecoveryRequiredError` with the thread context and the
identity error as its cause. The service does not adopt the new directory or
retry with broader permissions. Keep this registry with the other durable
service files. The local daemon can establish old-owner quiescence for an
unexecuted approval batch using its registered lifetime lock. Other executions
still require trusted host reconciliation before resuming.

For an embedded service, inspect the typed cause when an operation loads the
coding session. This assumes `service` and `thread_id` refer to an initialized
service and thread:

```python
from msgflux.runtime import ServiceRecoveryRequiredError, WorkspaceIdentityError

try:
    await service.workspace_policy(thread_id)
except ServiceRecoveryRequiredError as exc:
    if isinstance(exc.__cause__, WorkspaceIdentityError):
        print("Workspace identity needs recovery:", exc.__cause__)
    raise
```

`WorkspaceIdentityError` reports a known mismatch with a fixed public message;
in an embedded service, any underlying error remains available through its
cause. HTTP responses sanitize generic `PermissionError` messages.

## Define The Trusted Factory

For custom service construction, pass trusted application code as
`--factory module:callable`. This service factory receives the runtime directory as a `Path` and returns an AgentService,
directly or through an async function. Each registered Agent factory receives a
`ServiceThread` binding with its immutable `thread_id`, `agent_id`, and optional
project `cwd`. Models, credentials, workspace grants and tools are configured by
that code, rather than by discovery files or remote request bodies.

Save this as `my_backend.py` in your project:

```python
import re
from pathlib import Path

import msgflux as mf
from msgflux.coding import CodingCheckpointExtension
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.nn import Agent
from msgflux.runtime import AgentService, AgentSession, AgentWorkspace, SQLiteServiceStore


def create_service(runtime_dir):
    service = AgentService(store=SQLiteServiceStore(runtime_dir / "service.sqlite3"))
    agent_dir = Path.home() / ".msgflux"

    async def create_agent(thread):
        # Application policy keeps thread IDs safe as directory names.
        if not re.fullmatch(r"[A-Za-z0-9_-]+", thread.thread_id):
            raise ValueError("Unsupported persistent thread ID")
        if thread.cwd is None:
            raise ValueError("This coding service requires a project cwd")
        folder = agent_dir / "threads" / thread.thread_id
        folder.mkdir(parents=True, exist_ok=True)
        model = workspace = checkpoints = None

        async def close():
            if model is not None:
                await model.aclose()
            if workspace is not None:
                await workspace.aclose()
            if checkpoints is not None:
                checkpoints.close()

        try:
            model = mf.Model.chat_completion("openai/gpt-6-luna", reasoning_effort="medium")
            workspace = AgentWorkspace.local(thread.cwd)
            checkpoints = SQLiteCheckpointStore(str(folder / "checkpoints.sqlite3"))
            agent = Agent(
                name="main", model=model, workspace=workspace,
                checkpoint_store=checkpoints, config={"stream": True},
            )
            agent.register_extension("coding_checkpoints", CodingCheckpointExtension())
            return AgentSession(agent, on_close=close)
        except BaseException:
            await close()
            raise

    service.register("main", create_agent)
    return service
```

This example configures persistent admission and checkpoint stores, a workspace,
and the coding checkpoint policy. It leaves tools empty; pass the tools and
permissions appropriate to your application when constructing the Agent.
Provider credentials belong in the server environment or the provider's configured
authentication source. The daemon inherits its launcher's environment.

The runner owns the returned service and closes its admission journal on shutdown.
Factories must release resources on failure and provide cleanup callbacks for their
successful sessions. Callbacks must drain any delegated work they own before
closing its dependencies.

## Connect On Demand

```python
import asyncio
from pathlib import Path

from msgflux.runtime.service.local import connect_local_service


async def main():
    client = await connect_local_service(cwd=Path.cwd(), startup_timeout=30)
    try:
        health = await client.health()
        print("Runtime:", health.instance_id)
        thread = await client.open_thread(cwd=Path.cwd())
        receipt = await client.prompt(
            thread.thread_id, "Explain this project", request_id="explain-1"
        )
        print("Thread:", thread.thread_id, "Run:", receipt.run_id)
    finally:
        await client.aclose()


asyncio.run(main())
```

For custom factory entries or `--factory`, the module must be importable from a
stable installed location or the selected launch working directory. `connect_local_service(..., cwd=...)` supplies
the working directory used to import and launch the factory when a daemon needs to
start. If a matching daemon is already healthy, a caller from another directory
reuses it; its own launch `cwd` does not select a new Agent workspace. Pass the
desired project path to `client.open_thread("main", cwd=Path.cwd())` instead.
That path is canonicalized and stored in the immutable thread binding. Reopening
without a path returns the existing binding, while a different explicit path
conflicts. The trusted factory can reject missing or disallowed roots and decides
whether to create a workspace there; the path grants no permissions by itself.
The runtime does not change process working directory. Different project
frontends can reuse the same daemon and open separate threads with their own
`cwd`; the service factory remains registered once for the backend. Keep the
factory module in a stable installed location, and use `thread.thread_id` for its
checkpoint directory so project paths do not choose or collide in storage. Use a
separate runtime directory for separate application configurations or factories.

Concurrent launchers coordinate startup and return clients for the same ready
instance. Discovery requires a matching authenticated health identity before
returning a connection. Initialization and shutdown of an existing owner are waited
for within `startup_timeout`; an owner with published metadata but an invalid
identity/health response is reported as requiring recovery and is not replaced.

## Watch An Existing Thread

```bash
msgflux threads watch THREAD_ID
msgflux threads watch THREAD_ID --json
msgflux threads watch THREAD_ID --runtime-dir /path/to/runtime
```

Remove an idle thread from the service with:

```bash
msgflux threads delete THREAD_ID
```

The command retires the thread ID and removes it from listings. It retains
execution records and workspace files. Complete or interrupt active runs
before deleting their thread. Use `--json` for a machine-readable receipt.

`threads watch` connects to an existing thread without submitting a prompt. It
uses the same verified local daemon discovery as inspection commands and never
starts an absent service. The thread can have been created by an HTTP caller,
the SDK, or `msgflux -p`.

The connection first receives a snapshot and then live events. Plain output
prints a snapshot header with the thread ID and labels events by type and source.
`--json` writes the full snapshot and events as flushed NDJSON envelopes, using
the same `snapshot` and `event` formats as `msgflux -p --stream --json`.

Observation stays open after a run completes, so it can follow later runs on the
same thread. Ctrl+C exits with code 130 and closes only this observer; it does
not interrupt the agent. To request interruption, use
`msgflux threads interrupt THREAD_ID` separately.

Connection errors exit with a diagnostic. Run the command again to reconnect:
each connection receives a fresh snapshot followed by new events, without replay
of missed deltas. An idle or completed thread can still be observed; its saved
conversation is available in the JSON snapshot. A watcher does not emit a final
CLI `result` envelope and does not send another user message.

## Steer A Thread

```bash
msgflux threads steer THREAD_ID -m "Prioritize the integration tests"
msgflux threads steer THREAD_ID --message "Keep the public API unchanged" --json
```

`threads steer` sends the message to the thread and lets the durable service
decide what that means. It does not consult the active-run list first.

- If the thread has a live run, the message goes through that run's existing
  AgentInbox and the reply reports `"status": "queued"` with `run_id` and
  `notification_id`. No new run starts.
- If the thread is genuinely idle (no live worker), the message is admitted as a
  new prompt and the reply reports `"status": "started"` with `run_id` and
  `request_id`. This is the only way this command starts work.

Both forms require an existing verified local daemon and accept
`--runtime-dir PATH`. The decision is atomic, so two concurrent steers on an idle
thread start at most one run: one reply is `started` and the other is `queued`.

The agent consumes a queued message at its normal inbox drain points, such as
after a tool call or before the run's final checkpoint; `queued` does not mean the
model has read it yet. Steering does not preempt an in-flight model request or
interrupt tools. If a message arrives while the final model request is in flight,
the same run can continue with another model request that includes it.

An empty message, or an unknown thread, is rejected before any run starts. A run
that already sealed its inbox for finalization cannot accept the message and the
command fails with a retryable busy diagnostic, even if an after-run hook is
still executing; it does not redirect the message to another run. The same
applies while a run drains an interruption request, while a paused or failed run
still needs recovery, and while the thread is being compacted. Retry once the
run settles, or use `msgflux -p "Follow up" --thread THREAD_ID` for an explicit
new turn.

Steering adds no notification journal and no deduplication: repeating the command
publishes or admits again. After an ambiguous failure, inspect the thread with
`threads ls`, `threads result`, or `threads watch` instead of blindly repeating.

## Read And Edit Configuration

Use `config get`, `config set`, and `config unset` to manage an existing service
TOML without starting a daemon:

```bash
msgflux config get
msgflux config get defaults.model
msgflux config get agents.coding --json
msgflux config set defaults.model opencode-go/deepseek-v4.1-flash
msgflux config set agents.coding.permissions '["read", "execute"]'
msgflux config unset agents.coding.permissions
```

`get` returns the stored value at a dotted key; omit the key to read the full
document. Strings are printed directly, other values as JSON. `--json` returns
an object with `config_path`, `key`, and the typed `value`. An absent key is an
error: inherited or preset defaults are not written into the file or invented
by `get`. Use [agents inspect](#inspect-an-agents-loaded-defaults) for loaded
registration defaults.

`set` accepts TOML literals: arrays, booleans, numbers, quoted strings, and inline
tables. Unquoted text such as a provider/model-id is accepted as a string.
Use a TOML string literal when numeric or boolean-looking text must stay a
string, for example `'"123"'`. Quote arrays for the shell so their inner quotes
reach the TOML parser.

Dotted keys follow TOML syntax. Quote a segment when the name itself contains a
dot:

```bash
msgflux config set 'agents."my.builder"' '{preset = "builder", permissions = ["read", "execute"]}'
msgflux config get 'agents."my.builder".permissions'
```

This creates a complete agent entry in one edit. Setting a table replaces that
stored table; use a deeper key to update only one field. Array indexing is not
part of key syntax; assign the complete list. `unset` removes a stored key and
allows normal defaults to apply again. Unsetting an absent key is a no-op.

Every edit validates the complete candidate configuration before atomic
publication. Invalid permissions, unknown fields, and broken agent references
leave the original file unchanged. A syntactically valid file with a wrong
field type can be repaired if the resulting configuration is valid. Malformed
TOML syntax must first be corrected in an editor. The commands preserve comments,
file permissions, and unrelated settings; identical assignments do not rewrite
the file. They validate the manifest schema and static references without
constructing agents, importing their factories or extensions, or loading
credentials. `config validate` additionally imports selected extension
definitions to check their constructor arguments without constructing them.

Both `set` and `unset` report `changed` and `restart_required` with `--json`.
Mutation output does not echo assigned values. These are offline file edits;
restart explicitly when ready to apply them:

```bash
msgflux config set agents.coding.permissions '["read", "execute"]' --config ./service.toml --json
msgflux config validate --config ./service.toml
msgflux service restart --config ./service.toml
```

A restart replaces the daemon and can interrupt active generations. Choose its
timing accordingly. `--config` and `--json` can appear before or after the
`get`, `set`, or `unset` action.

## Validate Configuration Offline

```bash
msgflux config validate
msgflux config validate --config ./config.toml
msgflux config validate --json
```

With no `--config`, validation reads `~/.msgflux/config.toml`. It uses the same
manifest loader and coding catalog resolution as service startup. It checks TOML,
field types and unknown fields, defaults and agent references, model path syntax,
permissions, tool selectors, subagent references/cycles, and readable UTF-8 prompt
files. Reasoning configuration follows the same structural validation as the
manifest; this does not query model-specific provider capabilities.

Validation does not create a missing config, start a daemon, instantiate Agent
sessions or models, read credentials, refresh OAuth, or call providers. Custom
factory entries are validated for `module:attribute` syntax without importing or
executing the user's module. Selected extension factories are imported and their
signatures checked against configured options, but their constructors are not
called. Constructor-specific value validation happens when an agent is built.
Extension modules must avoid side effects during import. A successful result
does not guarantee application factory importability, provider/model
availability, or account access. Those remain runtime checks.

Human output reports the config path, default agent, and declared agents.
Invalid configuration reports the loader's diagnostic on stderr. `--json` writes
one structured result to stdout, with `valid`, `config_path`, `default_agent`,
`agents`, and `errors`; invalid JSON results also stay on stdout and leave stderr
empty. Exit code `0` means valid and `1` means invalid. Validation stops at the
first error reported by the shared loader.

## List Agents And Threads

```bash
msgflux agents ls
msgflux agents ls --active --json
msgflux threads ls
msgflux threads ls --active --json
```

`agents ls` lists the connected service's registered agent IDs, with an
`ACTIVE_RUNS` count and `STATE` (`running` or `idle`). `--active` keeps only agents
with locally owned live root workers. A registered agent, an idle cached session,
or a persisted `running` receipt does not establish live execution. Subagent tasks
inside a root execution are not separate root service runs in this count.

`threads ls` lists persisted thread bindings: thread ID, agent ID, active run
count/state, and working directory. JSON also includes each binding's
`interactive` flag. `--active` keeps only threads with locally owned root workers.
An `idle` state means no live root worker in this service; approvals, unfinished
checkpoints or recovery requirements can still exist. Use `runs inspect` for
that evidence.

The commands use existing metadata and live worker APIs without constructing Agent
sessions, opening conversation checkpoints, or starting an absent daemon. Counts
are observations that can change immediately after collection; activity and
bindings are collected through separate HTTP requests, not an atomic combined
snapshot. Both support `--runtime-dir PATH` to select another local daemon.
If the daemon predates live-run inspection, these listings report that
`GET /v1/runs/active` is unsupported and ask you to restart or upgrade the server.
An authenticated health check confirms instance identity, not that every new
endpoint is present. After updating a checkout, explicitly restart its daemon
from that checkout with `msgflux service restart`; listing never upgrades or
restarts a running server automatically.

Human output uses aligned tables. Untrusted identifiers and paths are rendered
with terminal controls escaped as literal `\n`, `\r`, `\t`, or `\xNN` sequences,
so server-provided data cannot inject escape sequences, erase rows, or break
alignment. Printable Unicode is preserved. JSON contains `{"agents": [...]}` or
`{"threads": [...]}` with the original strings unchanged. An empty list exits
successfully; an unavailable service or invalid arguments produce an error on
stderr and a nonzero exit code.

## Inspect An Agent's Loaded Defaults

```bash
msgflux agents inspect coding
msgflux agents inspect coding --json
```

Inspection queries the active server's registered configuration. It shows whether
this is the default agent, the service's default account name, and the available
configuration: model, reasoning effort, permissions, active/deferred tool defaults,
subagents, preset, prompt origin, and source config path/digest. Workspace tool
selectors have already been expanded for the configured model/provider and
permissions by the same coding catalog used to build sessions.

The result describes **registration defaults**, not a particular thread's live
Agent. Per-run account selection, restored checkpoint model state, workspace
policy overrides, deferred tools loaded during a conversation, and conditional
runtime tools remain session-specific. The coding harness can insert task
management, subagent dispatch, and interactive communication tools at runtime;
`tools_active` and `tools_deferred` describe the resolved configuration rather
than the exact tool schema sent to a model. Use run/thread inspection for their
runtime evidence.

For manifest-backed coding agents, `prompt_source` is `default`, `preset`, or
`file`. This identifies the source of custom instructions; the harness's base
system prompt is still present. Preset identity and prompt file path are included
when configured, but prompt contents are never returned. Custom factories only
publish their factory reference and source config metadata unless the host
explicitly supplies additional metadata. Unknown fields stay null rather than
being inferred by executing the factory.

The command does not start an absent server, construct sessions, create a
workspace/checkpoint, load a model, or read credentials or prompt contents. It
also does not reread the local TOML: editing it after startup leaves the loaded
registration unchanged until the service is restarted. The config digest lets
operators identify the loaded file version. An unknown agent returns a clear
error. An old daemon missing the inspection endpoint reports that a restart or
upgrade is required; it is never restarted automatically.

Human output is a labeled summary. JSON returns `AgentInspection`:

```json
{
  "agent_id": "coding",
  "is_default": true,
  "account_name": "work",
  "configuration": {
    "harness": "coding",
    "preset": "coding",
    "model": "provider/model-id",
    "reasoning_effort": "medium"
  }
}
```

The `harness` field in inspection is derived implementation metadata; it is
not a TOML selector. This shortened example omits additional configuration
fields. `configuration` is null when a programmatic registration did not provide metadata. Inspection
exits with code `0` on success; unknown agents, unavailable services or request
failures exit with code `1` and diagnostics on stderr. `--runtime-dir PATH`
selects a different local daemon.

### SDK And Host Registration

The SDK exposes the same authenticated operation:

```python
inspection = await client.inspect_agent("coding")
print(inspection.account_name)
if inspection.configuration is not None:
    print(inspection.configuration.model)
```

This calls `GET /v1/agents/coding/inspection` and decodes `AgentInspection`. It
observes the server registration without opening a thread or invoking a model.
Embedded hosts can call the synchronous `service.inspect_agent("coding")`.

Programmatic factories can publish safe metadata explicitly:

```python
from my_application import make_session
from msgflux.runtime.service import (
    AgentConfiguration,
    AgentService,
    SQLiteServiceStore,
)

service = AgentService(
    store=SQLiteServiceStore("./service.sqlite3"),
    default_agent="reviewer",
    default_account="work",
)
service.register(
    "reviewer",
    make_session,
    configuration=AgentConfiguration(
        model="provider/model-id",
        permissions=("read",),
        tools_active=("read", "grep"),
        tools_deferred=(),
    ),
)
print(service.inspect_agent("reviewer"))
```

Here `make_session` is the application's existing `ServiceThread -> AgentSession`
factory. Registration validates and freezes the supplied metadata without
calling it. The host is responsible for keeping metadata consistent with its
factory; inspection does not validate the factory's implementation. Include
only public configuration, never secrets. The account name and default-agent
flag come from the service itself. Omitting `configuration` preserves lazy
registration and reports null metadata.

### Build A Manifest-Backed Service Without HTTP

Transports such as stdio servers can reuse the TOML manifest composition
without starting the local daemon:

```python
from pathlib import Path
from msgflux.runtime.service.local import build_manifest_service

service = build_manifest_service(
    Path("service.toml"),
    Path("~/.msgflux/runtime").expanduser(),
    Path.cwd(),
)
try:
    thread = await service.open_thread("coding", thread_id="thread-1")
    print(thread.agent_id)
finally:
    await service.aclose()
    service.store.close()
```

`build_manifest_service()` loads the manifest, resolves coding factories,
accounts, agent state, and configured agent extensions, and returns a registered
`AgentService` backed by `runtime_dir/service.sqlite3`. It creates or secures
`runtime_dir` as an owner-only directory and does not create HTTP listeners,
discovery records, or locks. The caller owns `service.aclose()` and
`service.store.close()`.

## Inspect The Daemon

Inspect the local service without starting it:

```bash
msgflux service status
msgflux service status --runtime-dir ~/.msgflux/runtime --json
```

An active service reports its verified URL, PID and instance ID. JSON output
contains `status`, `runtime_dir`, `url`, `pid`, and `instance_id`; it never
contains the authentication token. Exit code `0` means `running`. Exit code `1`
means `stopped` (no metadata) or `unreachable` (metadata exists but the
authenticated identity check failed). Unverified identities have no URL in the
result. Inspection creates no files and leaves stale metadata untouched.
Malformed or insecure metadata produces a concise error on stderr.

The SDK offers the same read-only operation:

```python
from msgflux.runtime.service.local import inspect_local_service

status = await inspect_local_service()
if status.status == "running":
    print(status.url)
```

This example discovers the active address without launching the daemon. Use
`connect_local_service()` when you want to start a service if none exists.

## Inspect Service And Runs

Use `service inspect` for the verified daemon identity, its recorded launch
configuration and its loaded HTTP policy:

```bash
msgflux service inspect
msgflux service inspect --json
```

The human output includes runtime directory, address, PID, instance ID, launch
source, working directory and CORS origins (`disabled` for an empty policy).
JSON contains `service` (the same status record as `service status`), `factory`,
`config_path`, `cwd`, and `http`, for example:

```json
{"cors_allow_origins": ["http://localhost:3000"]}
```

The example is the value of `http`, retrieved from the running server rather
than reread from disk. It remains unchanged after config edits until restart.
Authentication tokens are never included. An absent or unverified daemon has
null launch details and `http: null`. Inspection does not start an absent daemon.
A daemon that predates the inspection endpoint must be restarted or upgraded.
Unlike `status`, inspection exits successfully when it reports `stopped` or
`unreachable`; invalid metadata or request errors still exit with code `1`.

Inspect a particular execution using its thread and run IDs:

```bash
msgflux runs inspect THREAD_ID RUN_ID
msgflux runs inspect THREAD_ID RUN_ID --json
```

This command uses the existing run inspection endpoint. The human output shows
receipt/checkpoint status, approval and background task counts, and recovery
reasons, including required worker quiescence. JSON returns the full
`RunInspection` record. It contains recovery evidence rather than the final
answer. These inspection commands never start a server. Run inspection requires
an active, authenticated daemon and reports errors on stderr with exit code `1`.
Use `--runtime-dir PATH` to select another local service.

## Read Recent Run Activity

```bash
msgflux runs activity THREAD_ID RUN_ID
msgflux runs activity THREAD_ID RUN_ID --json
```

These commands report admission status, local worker presence, the latest
observed event and its age, pending interruption evidence and up to eight recent
control events. They use `GET /v1/threads/{thread_id}/runs/{run_id}/activity`,
which reads the existing worker projection without loading its Agent or
checkpoint. Polling does not submit input, wake an idle thread, resume a paused
run or start an absent daemon.

Activity omits prompts, tool arguments, outputs and streamed text. A long event
age does not establish that a worker is stuck; it may be awaiting a model, tool
or cleanup. `interrupt_requested` means the signal was requested, not that the
worker has finished. Summaries are process-local and disappear on settlement
or restart. For recovery decisions use `runs inspect`; for the answer use
`runs result`.

### Inspect Recent Tool Calls

```bash
msgflux runs activity THREAD_ID RUN_ID --tools
msgflux runs activity THREAD_ID RUN_ID --tools --limit 5 --json
```

`--tools` selects a separate compact projection of started tool calls, including
name, timestamp, call/run identities, source path and a bounded argument preview.
It returns the most recent ten calls by default, ordered oldest to newest within
that selection. `--limit` overrides the count for this query and must not exceed
the server's configured retention capacity. Tool outputs, model tokens and the
conversation snapshot are not included. The ordinary `activity` response stays
unchanged.

The server keeps a circular buffer per live worker. Reading does not consume it;
unread calls are replaced when the buffer fills. Worker settlement or a server
restart discards it. A settled or unowned run returns `local_worker: false` with
an empty `tool_calls` list; this is not a historical assertion that no tools ran.
Only started calls (`tool.start`) are tracked, not proposed or blocked intents.

Arguments are previews rather than replayable invocation data. They have a UTF-8
byte budget and structural limits; `arguments_truncated` marks omitted content.
Common sensitive field names such as `api_key`, `password`, `authorization` and
`token` are masked. Free-form text can still contain workspace content or secrets
that do not use recognizable field names. No output payload is retained by this
projection.

Configure the server process through environment variables:

| Variable | Default | Meaning |
|----------|---------|---------|
| `MSGFLUX_SERVICE_ACTIVITY_TOOL_CALL_CAPACITY` | `50` | Maximum recent calls retained per live worker; positive integer. |
| `MSGFLUX_SERVICE_ACTIVITY_TOOL_CALL_LIMIT` | `10` | Default query count; positive integer, capped by retention capacity. |
| `MSGFLUX_SERVICE_ACTIVITY_ARGUMENT_PREVIEW_BYTES` | `1024` | Maximum UTF-8 bytes per argument preview; `0` disables argument previews. |

```bash
export MSGFLUX_SERVICE_ACTIVITY_TOOL_CALL_CAPACITY=20
export MSGFLUX_SERVICE_ACTIVITY_TOOL_CALL_LIMIT=5
export MSGFLUX_SERVICE_ACTIVITY_ARGUMENT_PREVIEW_BYTES=512
msgflux service restart
```

The example lowers retained call count and preview size for the restarted daemon.
Larger values retain and return more data. Settings are validated and captured
when the service starts; changing the observing client's environment does not
change an already running server. A query without `--limit` uses the **server's**
default, including for remote clients. Project `.env` files are not loaded
automatically. Older daemons require an upgrade/restart for this endpoint.

## Retrieve A Thread Or Run Result

```bash
msgflux threads result THREAD_ID
msgflux threads result THREAD_ID --wait
msgflux threads result THREAD_ID --wait --wait-timeout 60
msgflux threads result THREAD_ID --json
msgflux runs result THREAD_ID RUN_ID
msgflux runs result THREAD_ID RUN_ID --wait --json
```

`threads result` selects the most recently admitted execution in the thread.
It does not select by checkpoint update time or fall back to an earlier completed
answer. `runs result` selects the specified execution. A steer message accepted
by a live run stays in that run; a steer on an idle thread or a new prompt
creates another run in the same thread.

Both commands return immediately unless `--wait` is supplied. JSON prints one
`RunResult` object, including the selected IDs:

```json
{"thread_id":"thd_example","run_id":"run_example","status":"running","output":null,"error":null}
```

`output` contains final assistant text when the selected checkpoint has it. It
is `null` for other statuses and for completed runs with no final assistant
text; tool payloads and full conversation history are not returned. Text mode
prints the answer when present (an empty line when it is absent); other statuses
produce a diagnostic on stderr. Both modes exit with code `0` for a completed
run and `1` otherwise. Unknown threads or runs, and threads with no admitted
execution, are errors.

`--wait` fixes the selected run at the start of the command. A later prompt does
not change the target. Waiting stops when that execution completes, pauses,
fails or is interrupted; it does not resume work or approve pending operations.
Ctrl+C stops waiting without interrupting the agent and exits with code `130`.
An unfinished run without a worker owned by the connected service requires host
recovery; waiting cannot adopt it after a restart.
If the run settles while recovery is being checked, the result retains its
recorded failure cause. When no error is recorded, the diagnostic explains why
the connected service cannot wait for that attempt.

Add `--wait-timeout SECONDS` to cap that observation:

```bash
msgflux threads result THREAD_ID --wait --wait-timeout 60
msgflux runs result THREAD_ID RUN_ID --wait --wait-timeout 0.5 --json
```

The budget must be a finite positive number and is only accepted together with
`--wait`; omitting it keeps waiting until the run settles. It bounds observation
performed by the CLI after the selected run is resolved: the run inspection,
receipt polls and the final result lookup. It does not bound the initial run
lookup, service connection or transport, and it is never sent to the daemon, so
an expired budget leaves the agent running and no interruption is requested.

When the budget expires, the command reports the last observed state in the same
`RunResult` shape and exits with code `1`, like any other unfinished run. The
status is `accepted` or `running` while the agent keeps working; a receipt that
already settled without a readable answer keeps its unfinished status and its
error explains that the recorded answer was not read in time. The diagnostic
names `runs result` and `runs inspect` so the outcome can be read again. A
client-side transport timeout raised before the budget elapses stays an error.
Ctrl+C during a bounded wait still only affects observation.

These commands require an active, authenticated service and never start one.
Use `--runtime-dir PATH` to select another local service. For recovery diagnostics,
use `runs inspect`; for continuous events, use `threads watch`.

## List Active Runs

```bash
msgflux runs ls --active
msgflux runs ls --active --json
msgflux runs ls THREAD_ID --active
msgflux runs ls --active --agent coding
msgflux runs ls THREAD_ID --active --agent coding --json
```

The table shows `THREAD_ID`, `AGENT`, `RUN_ID`, `REQUEST_ID`, and `STATUS`. JSON returns
`{"runs": [...]}` containing admission receipts. A thread ID filters the list;
an unknown thread is an error. `--agent NAME` filters by a registered agent ID;
an unknown agent is an error. Thread and agent filters can be combined. JSON
retains the existing receipt records. Empty results are successful.

The list is a snapshot of root workers owned by the connected service, including
scheduled workers and workers settling an interruption request. It does not
load Agent sessions or infer activity from checkpoint status. A persisted
`running` receipt after a server crash is recovery evidence, not a live worker,
and is excluded. Paused or completed executions and separate background tasks
are also excluded. Activity can change immediately after the response.

The authenticated `GET /v1/runs/active` endpoint exposes the same information.
Both the embedded service and HTTP client provide `await service.active_runs()`
and `await client.active_runs()`, respectively:

```python
for receipt in await client.active_runs():
    print(receipt.thread_id, receipt.run_id, receipt.status)
```

This example inspects live root execution without opening checkpoints or loading
idle sessions. Subagent activity belongs to its parent execution and task
observations; this list is not a subagent task inventory.

## Interrupt A Thread's Execution

```bash
msgflux threads interrupt THREAD_ID
msgflux threads stop THREAD_ID --json
```

`threads stop` is an alias for `threads interrupt`. Both select the thread's
locally active root run and request cooperative interruption through the existing
service endpoint. They preserve the server and other threads. Selection captures
the run ID; if it finishes before the request arrives, the command does not
interrupt a newer run. Already interrupted or idle threads are successful no-ops;
unknown threads are errors. Neither command starts an absent service.

JSON contains `thread_id`, `run_id`, and `status`: `interrupt_requested` means the
signal was sent, `no_active_run` means there was no locally owned worker, and
`not_active` means the selected worker finished before accepting interruption.
An interruption request is not confirmation that all work has stopped.
Cooperative code must observe the signal; use `runs inspect` or SDK `watch()` to
observe settlement. `interrupted` remains terminal, as described below.

Use `service stop` to shut down the whole server. Use `--runtime-dir PATH` with
these commands to select another local service. `--stop-timeout` applies only to
server shutdown, not to a thread interruption request.

## Resume A Paused Run

```bash
msgflux runs resume THREAD_ID RUN_ID
msgflux runs resume THREAD_ID RUN_ID --json
```

This requests recovery of the existing checkpoint and returns its admission
receipt immediately. It does not submit a new prompt, wait for completion, or
start an absent daemon. The plain output shows the run ID and receipt status;
JSON returns `AdmissionReceipt`. Observe progress using the SDK's `watch()`.

Pending approvals still require a decision before execution can proceed.
`completed` and `interrupted` runs are terminal under the current service
contract: the command returns their existing receipts without restarting them.
An accepted receipt confirms admission, not successful completion. Recovery that
requires old-worker quiescence must be handled by the trusted host; this command
cannot assert quiescence or bypass recovery checks.

### Recover Approvals After A Crash

The local daemon retains pending requests and recorded decisions when its
admission, checkpoint and approval stores are persistent. Reconnect to the same
runtime. Start the configured daemon in one terminal without submitting a prompt:

```bash
msgflux service serve
```

In another terminal, inspect and resume the saved run:

```bash
msgflux runs inspect THREAD_ID RUN_ID
msgflux runs resume THREAD_ID RUN_ID
```

These commands reconnect to the saved run. A pending decision remains pending:
use the SDK approval review and decision operations before another resume.
An approval recorded before the crash remains approved if its binding is valid.
Starting the replacement daemon never dispatches the paused tools by itself.

Recovery requires both the admission and checkpoint to be paused, a supported
approval batch that has not entered execution, unchanged tool/permission/preview
bindings, and no unfinished background work or uncertain command receipts.
For a completed background task, its durably recorded result supplies output
evidence for command receipts with a known terminal state. Receipts still in
`intent`, `launched` or `unknown` continue to block recovery.
The daemon verifies and locks the old owner's registered lease file before
conditionally adopting the paused admission. The lock files beside the service
journal are retained as recovery evidence; keep them with the journal.

Verified local service owner recovery also supports a **denied, unexecuted**
batch, so resume can deliver the blocked output and its reviewer comment;
workspace-policy reevaluation cannot reapprove an explicit denial. The
lease/quiescence/policy/binding/consumed/expired/executing/live-worker guards
are unchanged: a live owner, missing or replaced lease file, expired/consumed
decision, changed workspace, or batch already marked `executing` blocks recovery
with a concrete reason. A `running` admission after a crash remains uncertain
even if an approval was previously granted. Embedded services without registered
local owner leases continue to require explicit trusted-host recovery. The same
applies to runs owned by older daemon versions that did not register a lease:
upgrading cannot create evidence about a previous worker retroactively. Neither
HTTP nor CLI callers can supply an old-worker quiescence override.

## Gracefully Stop The Daemon

```bash
msgflux service stop
msgflux service down
msgflux service stop --stop-timeout 45 --json
```

`down` is an alias for `stop`. Both verify the current daemon's authenticated
identity, request cooperative shutdown, and wait for its lifetime lock to be
released before reporting `stopped`. Active runs receive interruption requests;
workers and factory-owned resources are joined and closed by the existing
service shutdown path. No replacement daemon starts. Stopping an absent service
is successful and creates no runtime files; stopping an already stopped service
is also successful.

The default deadline is 30 seconds. `--stop-timeout` must be finite and positive.
A timeout exits with code `1`; the server may still be closing its resources.
An unverified live instance is refused. The command never force-kills a process
using a recorded PID. JSON returns a `LocalServiceStatus` with `status="stopped"`
after successful shutdown. Errors go to stderr. Use `--runtime-dir PATH` to
select the service to stop.

The SDK exposes the same operation:

```python
from msgflux.runtime.service.local import stop_local_service

status = await stop_local_service(stop_timeout=45)
print(status.status)  # stopped
```

This example waits for graceful shutdown without constructing a new client or
starting a replacement service. Concurrent connectors wait on the shared startup
lock; after it is released, an explicit connector can start the service again.

## Gracefully Restart The Daemon

`restart_local_service()` asks the authenticated current instance to shut down,
waits for its lifetime lock to be released, and starts a replacement under the
same startup lock used by concurrent connectors. With no arguments it uses the
factory or manifest and launch directory recorded by the current daemon:

```python
import asyncio

from msgflux.runtime.service.local import restart_local_service


async def main():
    client = await restart_local_service(restart_timeout=45)
    try:
        print("New runtime:", (await client.health()).instance_id)
    finally:
        await client.aclose()


asyncio.run(main())
```

This example returns a client connected to the replacement instance. The
restart timeout bounds the complete stop and startup wait. If graceful shutdown
is accepted but the old daemon does not release its lock before the deadline,
the call raises `TimeoutError`; the old daemon continues closing its resources.
No replacement starts while it holds the lifetime lock. A connection attempt
may report `ServiceRecoveryRequiredError` while the old HTTP server is no longer
healthy; retry after shutdown completes. The timeout does not force-kill a worker
or signal a process.

Restart uses the existing service shutdown behavior: active runs receive a
cooperative interruption request, and shutdown joins their workers before closing
factory resources. Their receipts and checkpoints retain the interruption state.
Restart does not automatically replay prompts or resume paused approvals.

Pass `factory` and `cwd` to select new trusted launch configuration:

```python
client = await restart_local_service(
    "my_backend:create_service", runtime_dir="~/.msgflux/runtime",
    cwd="/absolute/project/path", restart_timeout=45,
)
```

An explicit factory must match the recorded factory while its daemon is alive.
If metadata is unavailable, supply a factory explicitly; a dead daemon's PID is
never used to infer or signal an owner. A healthy older daemon that does not
provide authenticated graceful shutdown raises `ServiceRecoveryRequiredError`;
stop or upgrade it through its existing operator-managed mechanism before
restarting.

The CLI keeps the existing foreground invocation unchanged. `serve` is the
default action; `restart` derives the factory and launch directory from private
runtime metadata and prints the new instance identity and loopback URL:

```bash
uv run --extra service msgflux service restart \
  --runtime-dir ~/.msgflux/runtime --restart-timeout 45
```

The returned object is an ordinary `AgentServiceClient`. Use `watch()` to get an
atomic snapshot and future events. Reconnecting after a server restart requires
calling `connect_local_service()` with the same config or factory again so the
client receives the new URL/token;
old connections are not silently redirected or retried.

## Run In The Foreground

For an explicitly managed persistent process:

```bash
uv run --extra service msgflux service \
  --factory my_backend:create_service \
  --cwd /absolute/project/path
```

The explicit spelling `msgflux service serve --factory ...` is equivalent.

The equivalent Python entry point is
`python -m msgflux.runtime.service.local.cli`. A foreground server and clients
using on-demand discovery share the same lifetime lock. A competing server fails
without overwriting the active instance's metadata.

Ctrl+C or an explicit operating-system stop requests shutdown. Active SSE responses
are given a bounded graceful shutdown interval; the service then joins its owned
foreground work and closes factory resources. Agent interruption remains cooperative,
so non-cooperative application code can delay resource cleanup. There is no idle
shutdown timer and no shutdown request when a client closes.

## Files And Identity

The default directory is `~/.msgflux/runtime/`. Override it with `runtime_dir` in
Python or `--runtime-dir` on the command line.

```text
~/.msgflux/runtime/
├── daemon.json
├── daemon.lock
├── startup.lock
└── daemon.log
```

| File | Purpose |
| --- | --- |
| `daemon.json` | Versioned instance ID, factory or manifest path/digest, cwd, loopback URL, informational PID, and private connection token |
| `daemon.lock` | Kernel lock held for the daemon's process lifetime |
| `startup.lock` | Coordinates frontend discovery, spawn and readiness |
| `daemon.log` | Startup, server, and run failure diagnostics for on-demand launches |

The selected directory is owned by the current user and secured to mode 0700.
Metadata and lock/log files use mode 0600; metadata is published atomically and
symlink metadata/lock paths are rejected. The token is local runtime authentication,
not a provider credential. Do not share the metadata file. Metadata representations
redact the token.

The startup entry in `daemon.log` includes the path to the imported msgFlux
package. Use it to verify which installed package or checkout is serving runs.

The backend binds only to `127.0.0.1` on an available port. `GET /v1/health` requires
the bearer token and returns the runtime instance ID and protocol version without
constructing an Agent. A PID from a discovery file is never used to signal or kill
a process. Stale metadata may be replaced when no owner holds the lifetime lock;
failed startup cleanup operates only on the child handle created by that launcher.

Factory-owned conversation stores stay separate from discovery files. In the
custom-factory example, `runtime/service.sqlite3` is separate from the explicitly
chosen `agent_dir/threads/<thread_id>/checkpoints.sqlite3`. The manifest runner
owns the admission journal, while factories choose conversation storage and
model credentials. Built-in coding agents use the same separation; set
`defaults.agent_dir` when overriding the daemon runtime directory.

## Failure And Recovery

A launcher may exit immediately after connecting; the daemon's lifecycle is
independent of that frontend's event loop. If startup fails or times out, inspect
`daemon.log`. A canceled/failed startup releases the launcher's own child and startup
lock; it does not terminate a process identified by stale metadata.

A process crash releases its kernel lock. The next connection can start a new
instance while preserving application-owned persistent stores. This does not
implicitly retry started Agent inputs or assert quiescence of surviving external
commands. Existing checkpoint, workspace, command-receipt and approval recovery
checks remain authoritative. A trusted factory/host can perform explicit recovery
before serving clients; network clients cannot manufacture `worker_stopped` evidence.

## Schedule a message

```bash
msgflux threads steer thread_123 "Check deployment status" --schedule 10m
msgflux threads schedules list thread_123
msgflux threads schedules cancel thread_123 DELIVERY_ID
```

The first command persists one message and returns its delivery ID. The next
two commands inspect outstanding messages and cancel a pending delivery by ID.
Use a positive whole number followed by `s`, `m`, `h` or `d`, or a future
ISO timestamp with an offset such as `2030-01-02T09:00:00-03:00`.

The service resolves delays on its own clock. At delivery it steers an active
run or starts an idle thread. A busy thread can delay delivery. The CLI can
exit immediately. After service downtime, a file-backed journal resumes
overdue messages on startup. Each scheduling request creates a new delivery.

```python
delivery = await client.schedule_thread("thread_123", "Check deployment", "10m")
await client.cancel_schedule("thread_123", delivery.delivery_id)
```

This example uses an authenticated AgentServiceClient to create and cancel a
one-shot schedule. Embedded hosts can use the same methods on AgentService.

## Subscribe a thread to events

```bash
msgflux threads subscribe thread_123 --server github --event issue.created \
  --filters '{"repository":"example/project"}' --event-ttl 300 --min-interval 30
msgflux threads subscriptions thread_123
msgflux threads unsubscribe thread_123 --subscription-id SUBSCRIPTION_ID
```

Replace the server and event with names advertised by your MCP server. The
first command selects events whose top-level payload fields match the filter.
It discards events over five minutes old and drops subsequent matches within
30 seconds of acceptance. The other commands list listeners and stop future
intake. Stopping a listener does not retract messages already accepted.

Use `--arguments` for a JSON object sent to the source, `--once` to stop after
the first accepted match, and `--expires-at` for an absolute Unix deadline.
Avoid secrets in arguments and filters. The journal stores them and the
authenticated subscription list includes them.

```python
subscription = await client.subscribe_thread(
    "thread_123", server="clock", event="clock.tick", once=True, event_ttl=60
)
```

This authenticated client request asks the service to wake the thread on the
next fresh tick. MCP requires a default-account thread and a server with
push or poll delivery. The listener prefers push and can fall back to poll
before activation. A listener can be retrying while the source is unavailable.
The journal records each accepted event before advancing the page cursor.
Recovery depends on server replay support. External payloads are untrusted
input and should never authorize tool execution.

### Add an event source

```python
from msgflux.runtime.service import EventPage, SourceEvent

async def read_feed(subscription, cursor):
    async for item in feed.read(subscription.server, subscription.event, cursor):
        event = SourceEvent(item.id, item.unix_time, item.data)
        yield EventPage((event,), item.cursor)

service.register_event_source("feed", read_feed)
await service.start()
await service.subscribe_thread(
    "thread_123", source="feed", server="orders", event="order.created"
)
```

Here the host supplies an asynchronous feed with stable IDs, timestamps in
seconds and opaque resume cursors. Register adapters before service startup.
Each adapter should validate requested sources and arguments, and release
resources when its generator closes. The service applies the same filters,
expiration and delivery rules as for MCP.

## Start with a message-driven bot

```toml
[defaults]
agent = "reviewer"
model = "opencode-go/deepseek-v4.1-flash"

[agents.reviewer]
preset = "bot"
description = "Check incoming reviews"

[agents.triage]
preset = "bot"
prompt_file = "triage.md"
```

Both entries use the same Agent implementation as `coding` and `explorer`.
Each has its own identity and threads. The bot preset starts without filesystem
permissions, a workspace, or coding tools. The optional prompt file replaces
the role instructions. The default `autonomy` extension supplies turn guidance
and `end_turn`. The local service also grants scheduling on the current root
thread, independent of MCP. Children do not inherit these scheduling tools.

Calling `end_turn` finishes silently. A message accepted while the tool runs
gets another model step before completion. Once the turn completes, the thread
can stay idle indefinitely without a timer. A later human message via
`msgflux threads steer` or a delivery starts a new run on that thread.
Monitor bot activity for repeated replies. The autonomy prompt asks bots to
ignore their own notifications and treat event content as untrusted. Enforce
sender filters and tool permissions separately.

Explicit `extensions` replace the defaults. Use `extensions = []` to opt out
or include `"autonomy"` alongside your own extensions. Configure external
tools and subscriptions separately. Declaring a bot does not start a model run.

## Manage agent subscriptions

These commands subscribe a registered agent without choosing a local thread.
Each external conversation on the board gets its own thread for the reviewer.
Check for `active` in the listing before sending a live-only event.

```bash
msgflux agents subscribe reviewer --server board --event messages \
    --arguments '{"agent":"reviewer"}' --routing conversation \
    --conversation-key data.payload.thread
msgflux agents subscriptions reviewer --json
msgflux agents unsubscribe reviewer --subscription-id SUBSCRIPTION_ID
```

Replace `SUBSCRIPTION_ID` with the ID returned by the first command to stop
that listener. Omit the routing flags for one inbox per agent. The same
operations use `POST` and `GET /v1/agents/{agent_id}/subscriptions` and
`DELETE /v1/agents/{agent_id}/subscriptions/{subscription_id}` over HTTP.

### Declare recurring listeners in the service manifest

Add this block to a service manifest that already defines the `reviewer`
agent and has access to a service-scoped MCP registration named `board`.

```toml
[[agents.reviewer.subscriptions]]
source = "mcp"
server = "board"
event = "messages"
arguments = { agent = "reviewer" }
routing = "conversation"
conversation_key = "data.payload.thread"
filters = { "data.payload.from" = "producer" }
event_ttl = 300
```

Croncierge places each message inside `data.payload`. The filter accepts only
messages from `producer`. Plain filter keys select top-level fields. Keys with
the `data.` prefix traverse nested objects. Missing keys never match, even
when filtering for null. Use the paths supplied by your event source.

On startup the service restores this listener, routes messages by external
thread ID and skips messages older than five minutes. Unchanged declarations
keep their cursors across restarts. Changing a declaration creates a new
listener. Remove the declaration and restart to stop it permanently.
Subscriptions added through the API or CLI are maintained independently.
Use those interfaces for one-shot subscriptions.

### Collaboration limits

Agent listeners ignore messages whose `data.from` or `data.payload.from` matches the configured
`arguments.agent` identity, falling back to the registered agent ID. This
reduces echoes on message boards. Treat the sender field as untrusted input
and enforce authorization in the external service.

| Per registered agent | Behavior at the limit |
| --- | --- |
| 4 running event conversations | The dispatcher defers new runs. Existing runs can still accept steering. |
| 32 outstanding deliveries across routed threads | Further events are skipped until capacity returns. |
| 60 accepted events in a rolling minute | Further events are skipped for the remainder of the window. |
| 256 mapped threads | Existing routes continue. Delete an unused thread to make room for a new route. |

Skipped events advance the source cursor. Use a dedicated source or
reconciliation process when every event must be processed. For lower rates,
set `min_interval` on each listener. These limits bound event traffic and
concurrency. They cannot prevent every loop between distinct agents.

## Package a source as a service extension

A package can contribute an adapter with the existing service extension entry
point. For example, let `Feed` be the package's callable adapter implementing
the asynchronous page generator shown above.

```python
from msgflux.runtime.service import ServiceExtension

class FeedExtension(ServiceExtension):
    name = "orders"

    def on_register(self, service):
        service.register_event_source("orders", Feed(), owned=True)
```

The extension registers a source before subscriptions start. A trusted host
can inspect `list(service.event_sources)` without opening any connections.
With `owned=True`, the service calls the adapter's asynchronous `aclose()`
once after closing its listeners. Otherwise the host owns the adapter.
Multiple aliases of one owned object share its lifetime.

```python
from msgflux.runtime.service import EventSourceError

if response.status_code == 403:
    raise EventSourceError("Access denied", retryable=False)
if response.status_code == 503:
    raise EventSourceError("Busy", retry_after=30)
```

This adapter suspends the listener on access denial and waits at least
30 seconds on a temporary outage. Other transient failures use exponential
backoff with jitter. Fix the configuration and restart the service to retry
a suspended listener, or unsubscribe it. The journal keeps its last cursor.

### Reconcile state after a gap

A source that cannot replay every change can provide a snapshot after
opening its stream. Implement `reconcile` on the callable adapter.

```python
from msgflux.runtime.service import EventPage, SourceEvent

class OrderFeed:
    async def __call__(self, sub, cursor):
        async with orders.watch(sub.server, cursor) as stream:
            yield EventPage((), cursor)
            async for page in stream:
                yield page

    async def reconcile(self, sub, cursor):
        order = await orders.current(sub.server)
        return [SourceEvent(order.version_id, order.updated_at, order.data)]
```

Here the package supplies the orders client. The first empty page signals
that the stream is open. The service requests a snapshot at the first page
of every connection and on any page marked `truncated=True`. It passes the
last committed cursor. The returned events go through filtering, expiration,
routing and deduplication before the live page. Use stable version IDs shared
with the stream. Return an empty sequence if nothing changed. If reconciliation
fails, the listener retains its last cursor. A snapshot can recover current
state but cannot reconstruct every intermediate change.

## Group bursts into a single delivery

```toml
[[agents.reviewer.subscriptions]]
server = "ci"
event = "build.updated"
routing = "conversation"
conversation_key = "data.build_id"

[agents.reviewer.subscriptions.coalesce]
window = "15s"
strategy = "merge"
max_events = 50
```

This declaration groups matching updates for one build into a single
delivery. Filtering and routing run first, so different subscriptions or
threads never share a batch. Use this CLI form for a thread that already
exists.

```bash
msgflux threads subscribe thread_123 --server ci --event build.updated \
  --coalesce '{"strategy":"merge","window":"15s","max_events":50}'
```

The same option works with `agents subscribe`. In Python, pass
`coalesce=CoalescePolicy("merge", "15s", 50)` from `msgflux.runtime.service`
to the service or HTTP client's subscription method.

| Strategy | Delivery behavior |
| --- | --- |
| Omitted | One delivery per accepted event. |
| `merge` | Collect event IDs, timestamps and data in `payload.events` until the first event's deadline. |
| `latest` | Keep only the newest arrival, using the first arrival's deadline. |
| `debounce` | Keep the newest arrival and reset the deadline after each arrival. |

Windows take seconds or a duration with `ms`, `s`, `m` or `h`, up to one day.
Every batch carries `event_count`. It becomes due at `max_events` (2 to 256,
default 50). Merge starts a separate batch if appending would exceed 1 MiB.
A merged batch uses its earliest expiry. When waiting would exceed an expiry,
the service makes the delivery due immediately. Normal expiration still applies.
Use recurring subscriptions for batching. `min_interval` drops early arrivals
before grouping and the agent rate limit counts individual accepted events.

SQLite commits the batch and its member IDs together. The same dispatcher
handles windows and scheduled messages. Once claimed, a batch is immutable,
including during a retry. Restarting the service preserves pending windows.

## Inspect and retry deliveries

Use these commands to find deliveries that exhausted their retry budget.
Inspect the error code, thread and attempt count before correcting the
underlying issue.

```bash
msgflux deliveries list --failed --limit 20
msgflux deliveries inspect DELIVERY_ID --json
msgflux deliveries retry DELIVERY_ID
```

Replace `DELIVERY_ID` with a listed ID. Retry requeues an unexpired dead
letter using its original identity. It never authorizes pending actions or
resumes blocked execution. Only delivery failures appear in `--failed`.
A model failure after admission belongs to the run.

```bash
msgflux agents status
msgflux agents activity reviewer --limit 10 --json
```

The first command shows active runs, listeners, listeners retrying,
outstanding deliveries and dead letters per registration. The second reads
the reviewer's ten most recently updated deliveries. Lists default to 50
items and accept limits between 1 and 200. All commands support `--json`.
The journal views omit message bodies, event payloads and exception text.
