# Checkpoints And Replay

This page records the checkpoint and replay contract for msgFlux.

It covers the durability model that should align:

- `Agent`
- background agent tasks
- `Inline`
- parallel `Functional` helpers such as `bcast_gather`

It is a design page, not an API tutorial. The agent, task-runtime, and store
pieces already use this identity model, while some integrations described here
remain architectural direction so the durability surface stays coherent as it
expands.

## Goal

msgFlux needs a durability model that answers three questions consistently:

- how does an execution identify itself across restarts?
- how does the runtime know whether a call is fresh or a resume?
- how do child executions inherit identity without colliding with each other?

The core decision is to make execution identity explicit and stable.

## Identity Model

The durability model should use four concepts:

- `namespace`: which component owns the checkpoint
- `thread_id`: stable conversation or workflow identity
- `run_id`: stable identity for one resumable execution
- `attempt`: retry counter for observability and policy

Only the first three belong to the checkpoint key.

```text
checkpoint key = (namespace, thread_id, run_id)
```

`attempt` stays in metadata and events. It should not be part of the key.

That keeps replay simple:

- retrying the same execution keeps the same `run_id`
- loading the checkpoint uses the same key every time
- the event log still shows which attempt produced each transition

## Why `thread_id` And `run_id` Are Different

`thread_id` is the stable conversation identity.

Examples:

- one user conversation
- one root workflow execution
- one root agent thread

All runs that should see the same long-lived conversation context belong under
the same `thread_id`. Starting a new `thread_id` means starting a separate
conversation or workflow lineage.

`run_id` is the identity of a specific resumable execution inside that thread.

Examples:

- one root agent turn
- one background subagent task
- one inline pipeline run
- one worker inside a parallel step

This separation matters because several executions can run concurrently.
For example, a root agent can launch multiple background subagents. Each
subagent has its own checkpoint identity so it can resume independently; the
parent-child relationship is recorded through `parent_run_id` and
`root_run_id`, not by reusing the root agent's `thread_id`.

## Default Identity

Runtime identity should be explicit in durable production paths, but the
runtime still needs stable fallback values for local use, tests, and components
that are created before an agent binds a concrete scope.

The generated fallback identifiers are:

```text
thread_id = generated thd_<uuid>
namespace = default_namespace
run_id = generated run_<uuid>
```

These values are convenient local fallbacks, not recommended durable IDs. A
host that needs recovery after process restart should provide a stable
`thread_id` and `run_id` before dispatching work.

Most agent executions do not keep `default_namespace` for long. When an
`Agent` prepares execution, it overrides the effective namespace with the
agent's module name. The default namespace mainly covers runtime primitives
such as an unbound `AgentInbox`.

Agent checkpoint resume still depends on receiving the same `thread_id` and
`run_id`; using a fresh generated run id starts a separate execution instead of
resuming an older one.

## Resume Rule

The runtime should not expose a public `checkpoint_action` or `resume=True`
flag as the main decision point.

The decision should come from the checkpoint store itself:

- if no checkpoint exists for `(namespace, thread_id, run_id)`, start fresh
- if a non-terminal checkpoint exists, resume from it
- if a terminal checkpoint exists, do not resume it automatically

This keeps the caller API smaller and avoids ambiguous booleans.

In practice, the supervisor or host only needs to re-dispatch the same logical
unit of work with the same `thread_id` and `run_id`. The module decides
whether that becomes a fresh execution or a resume by looking at the store.

The practical rule is:

- failure recovery: keep the same `thread_id` and `run_id`
- next message in the same conversation: keep `thread_id`, use a new `run_id`
- new conversation: use a new `thread_id`

That prevents completed runs from being accidentally reused while still making
crash recovery deterministic.

## Checkpoint Store Boundary

Checkpointing and task tracking should stay separate.

### `CheckpointStore`

`CheckpointStore` owns resumable execution state.

It should persist:

- full execution snapshot
- current status
- append-only events
- metadata such as `attempt`, `parent_run_id`, and timestamps

### `TaskStore`

`TaskStore` owns async task lifecycle.

It should persist:

- `task_id`
- task status
- result or error
- progress
- task metadata

The important split is:

- `TaskStore` answers "is this background task alive, done, or failed?"
- `CheckpointStore` answers "how far did this module get?"

This is what allows a task to be re-dispatched after a crash without losing
the module's internal progress.

## Checkpoint Shape

The durable model should use full snapshots, not diffs.

Minimum shape:

```text
status
snapshot
metadata
```

Typical metadata:

```text
attempt
parent_run_id
root_run_id
scope_id
item_key
created_at
updated_at
```

Status should stay small and execution-oriented:

- `running`
- `paused`
- `completed`
- `failed`
- `interrupted`

The exact set can evolve, but the model should stay about checkpoint semantics,
not task queue semantics.

## `ChatMessages` And Thread Persistence

`ChatMessages` is the snapshot container for durable agents. Its serialized
state contains the thread identity, container metadata, and one ordered list of
provider-neutral interaction items.

The list includes messages, reasoning, tool calls, tool results, and turn
lifecycle events. A turn begins with `start` and progresses through `pause`,
`resume`, `complete`, `fail`, or `interrupt`. `ChatMessages.turns` is derived by
scanning those events; turns are never persisted again as a parallel structure.

The checkpoint deliberately does not persist:

- `vars`, which remains an ordinary dictionary owned by the current call
- `response_type`, which is transient dispatch state
- copied turn inputs or assistant output already present in the timeline

The final canonical item produced by each model response may retain its model
audit identity (`provider`, `model_id`, and `api_mode`), the configured
`reasoning_effort` when the LM used one, and only its input-token, output-token,
and cached-input-token counters. The LM creates the model metadata; the Agent
only copies a small allowlist into the timeline. Derived totals, percentages,
costs, and provider-native usage payloads remain transient. Item metadata is
stripped when the timeline is converted back to a provider wire format.

That gives the agent a concrete way to:

- save after each tool-loop boundary
- recover the exact chat state later
- continue from the last durable boundary instead of rebuilding context

### Item identity and forks

Every timeline occurrence has an `item_id`. The identity is independent from
the immutable item payload: two identical messages can share one deduplicated
payload while retaining different occurrence ids. Checkpoints written before
this field existed receive a deterministic id when loaded, based on their
thread, position, and content; no checkpoint schema version is introduced.

`CheckpointStore.fork_run(..., at_item_id=..., position="before" | "at")`
creates an append-only branch at an exact occurrence. A boundary is accepted
only when it does not leave a turn active or separate a tool call from its
output. An explicit prefix must also include the origin item of its active
context scope, so closing the scope cannot restore messages beyond the cut.
These checks make the branch reproducible and prevent malformed provider history.

Future compaction should append an operation that defines a new view, while
moderation or alternative history should fork from the exact `item_id` being
reviewed. The complete proposed operation and repeated-compaction rules live in
[Compaction And Context Views](compaction-and-context-views.md).

### Incremental saves and validation

After the first full commit, eligible boundary saves append only the new
items and updated control metadata. Existing payloads and complete manifest
pages are reused instead of rewritten.

`ChatMessages` exposes mutable items. To preserve edits, the agent builds an
isolated checkpoint snapshot and compares a typed digest of the persisted
prefix before choosing an append. A changed prefix falls back to a full
commit, including changes made in place to nested values. The tracker keeps
only a digest, item count, and commit identity, without retaining another
conversation history.

Stores validate the existing archive and occurrence-id uniqueness before
publishing an append. Corrupted payloads or duplicate ids fail without
advancing the revision. A tail read remains a bounded observation and does
not prove the integrity of older items outside that window.

For a revision requiring full validation, SQLite walks the manifest once
from head to parent. It checks payloads in chronological order within each
bounded batch. When an append needs occurrence IDs, the reader reverses
the collected IDs after validating the chain. Inline histories retain their
original order so legacy IDs still use the same positions.

These checks cost work proportional to the existing history. Incremental
writes reduce rewritten data; they do not promise constant-time saves.

A new SQLite run with a verified archive receipt can reuse the previous
run's partial manifest page when writing its first checkpoint. The next
append can use the resulting page from the same cache. The store evicts
superseded heads and retains at most 256 partial pages. Reads still verify
the stored bytes independently.

An append only removes the previous partial manifest page, and only when no
other run of the thread references it. A full sweep for orphaned segments, for
example after forks or replaced runs, is explicit:
`store.collect_garbage(namespace, thread_id)`. Run it from maintenance, not on
the hot path.

`SQLiteCheckpointStore(path)` uses WAL and `synchronous="FULL"` by default,
preserving per-commit synchronization. Explicitly pass `synchronous="NORMAL"`
to skip per-commit fsync while retaining WAL recovery across process crashes.
With `NORMAL`, recent commits may be lost after an OS crash or power loss.

With `group_commit=True` (the default), concurrent appends are encoded in the
caller's thread and queued to one writer thread per store. The writer
publishes everything queued in a single transaction, isolating each append
in its own savepoint: a stale or invalid append fails alone, while a failed
commit fails the whole batch. Closing the store first stops new submissions,
drains accepted appends without holding the connection lock, and then closes
the connection. `aappend_state` awaits that writer instead of
holding an executor thread, so dozens of subagents do not exhaust the default
thread pool while they wait for the connection.

An async Agent using the built-in SQLite reader restores a timeline in
batches of up to 128 occurrences. At each boundary the reader ends its own
transaction and releases the connection lock before yielding to the event
loop. It checks the state digest, schema version and local and external change
counters inside the next snapshot. A mismatch discards the partial result
and starts one uninterrupted read. A caller-owned transaction stays intact.

For multiple distinct references, SQLite walks a bound JSON array with
`json_each` and looks up each payload by its composite primary key. This
avoids building another temporary index for an `IN` list. Single references,
keys containing embedded NULs and connections without `json_each` keep the
parameterized `IN` query. The manifest determines occurrence order.

SQLite records a private `_messages.payload_size_hint` alongside the inline
entries or manifest. Writers count each encoded occurrence, including repeated
references. Appends carry the previous estimate forward and charge the delta.
Legacy prefixes and deferred rows can be uncounted, and JSON text contributes
its character count. The estimate only decides whether to start a bounded
handoff. The reader still enforces the actual budget and validates the archive
when it declines a transfer. The hint is outside the manifest digest.

For validation without a handoff, a compatible native `msgspec-ext` wheel can
check compact MessagePack frames inside the same SQLite read transaction.
A left join returns missing positions and all unrecognized rows to the usual
error checks and decoder. The optional extension loads on the private
connection when Python supports connection-local extension controls.
Without it, validation consumes the regular indexed cursor.

Both checkpoint stores verify each manifest segment's content hash before
decoding it. For entries with `item_id`, `item_ref` and an optional `turn` flag,
a typed msgspec JSON decoder checks the page shape, entry bounds and
identifiers. Every required field contributes one colon to the JSON bytes.
After accounting for each decoded `turn` flag, an exact count leaves no room for
an extra or duplicate key. Colons in strings can increase the count, so
the reader checks ambiguous pages by re-encoding them. If the bytes differ,
the original parser checks for duplicate keys and preserves extensions.
Parent references and chain counts remain subject to the same checks on both paths.

For a snapshot limited to recent turns, SQLite walks the manifest from
newest to oldest within a single read transaction. It skips entries through
the requested cursor and fetches each included payload by its indexed
reference. One older manifest entry tells the reader whether to return a
cursor. Its payload stays on disk until the next page is requested. This
trades more indexed queries on long turns for bounded read-ahead when tool
results are large. Full reads still check all payloads.

SQLite marks new turn events with `turn: true` in their occurrence entries.
This lets paginated HTTP and coding session observers skip the payloads for
turn start, pause, resume and completion events that ChatML would discard.
The reader still considers every occurrence when locating the cursor and
checking for an older page. A page containing only turn events can therefore
produce an empty ChatML result. Entries without the flag use the ordinary
read path, including older checkpoints. Direct history reads, replay and
forks still restore the full trajectory. A projected page does not check the
integrity of a skipped payload.

When scrolling a segmented history, each SQLite store remembers up to
32 cursor positions for 60 seconds after their last use. Positions expire
on access. Each records the validated segment reference and cumulative
count for a requested or returned cursor. During pagination the store can
also retain two validated manifest segments of at most 24 KiB each before
decoding. It reads the rows again and reuses decoded entries only when the
reference and bytes match. It rechecks parent links and the cursor on every
read. Completing a traversal or closing the store releases these segments.
The cache holds occurrence metadata only, never message payloads.

Positions are scoped to the connection, namespace, thread, run state digest
and SQLite change counters, including the schema version. Writes can thus
make even an unrelated position miss. A first jump to an unknown position
walks from the head. Caller-owned transactions, connections exposed to
writable blobs and identifiers longer than 128 characters bypass reuse.
The cursor remains the ordinary item ID across requests and restarts.

When admission only needs run metadata, a completed or interrupted run
can reuse a verified segmented archive from the same SQLite store. This
requires the same namespace, thread and manifest, unchanged SQLite change
counters and schema, and the native writer and reader. Admission then
skips the payload scan and retains no rows for handoff. The Agent reads
and validates the payloads during cooperative restoration. A new connection,
a caller-owned transaction or a stale receipt disables this shortcut.

Without that receipt, metadata-only admission validates each distinct
message payload once per page as rows arrive. It checks every reference
without rebuilding the timeline. The optional handoff retains encoded rows
within its remaining 512 KiB budget, restores manifest order and charges each
occurrence, including duplicates. Exceeding the budget drops the entire
handoff and validation continues through the remaining rows. A full read
still decodes each occurrence independently.

For a segmented history whose entry count alone exceeds the 512 KiB handoff
budget, the service can validate pages before taking the admission lock.
It rechecks the same snapshot identity under the lock before trusting the
validation. The proof contains no message bodies. Restoration still fetches
the items. A run requiring command receipt reconciliation takes the normal
validation path.

The native async Agent can submit a detached full snapshot to an executor.
The writer takes ownership of this snapshot and still checks the revision
inside the SQLite transaction. Cancellation waits for the write outcome so
the Agent can acknowledge a successful commit before cancellation propagates.
Public synchronous commits retain their defensive copy.

To probe event loop responsiveness offline, run

```bash
uv run python scripts/benchmark_checkpoint_loop.py --sessions 16 --turns 1000 --rounds 20
```

The first session continues a seeded history. The remaining sessions start
with short prompts. Each has its own SQLite checkpoint database. They share
a service journal and use local model replies. The probe reports batch time,
RSS before and after a final garbage collection, and percentiles of the
worst delay of a 1 ms timer in each measured batch.
Page size limits the number of items per step. Large individual items, a
changed snapshot or many runnable sessions can still cause long pauses.

Every `Agent(agent_dir=...)` in a process that uses the same directory shares
one `SQLiteAgentBackend`: one checkpoint connection and therefore one writer.
Subagents inherit their parent's store through the execution context.

The SQLite writer keeps per-save CPU and I/O low:

- New message payloads use MessagePack by default. The built-in SQLite codecs
  prepare each new payload once and reuse the temporary tree for both the
  canonical content-addressed reference and the stored frame. The encoder
  accepts exact `dict` and `list` containers with string keys and JSON scalars.
  Non-native values, non-finite floats and integers outside the MessagePack
  range use the existing JSON conversion. The writer can also select JSON
  for every new item with `item_codec="json"`.
- Content addresses hash the sorted JSON bytes directly. When hashing
  or storing an item, the encoder can use temporary non-ASCII string values
  of at least 512 characters. This limits UTF-8 caches attached to the
  original Python strings. The temporary text budget is 262,144 characters
  per encoding. Larger values continue through the ordinary encoder.
  Containers are copied only along paths to replaced strings. This applies
  to initial encoding and to append hashing while the Agent owns the history.
  Once mutable references escape, the Agent must rehash the entire prefix
  on each append attempt. These repeated checks let CPython cache UTF-8
  on the original strings to avoid converting the same text on every save.
  Both writers derive the same content addresses from canonical JSON.
- When streaming resumes from a private SQLite history, the first asynchronous
  checkpoint copies the item list and new records. It shares the decoded
  prefix with the writer. Mutable access detaches those records before an
  edit can reach the pending write. Custom serializers and exposed histories
  keep the full snapshot path.
- While a stream is active, a matching SQLite receipt can supply an open
  interval known to contain no IDs from the private history. The stream
  retains those two bounds instead of a set of every previous ID. Its first
  batch checks collisions within the batch. An ID on or outside either
  bound, or an edit during normalization, restores full collision checking.
  SQLite independently validates the append inside its transaction.
- The first shared stream checks the format of every occurrence. The
  in-memory SQLite receipt records how many passed native normalization
  unchanged. An append or a new run reusing that exact prefix inherits a
  copy of the count. Later streams inspect only the suffix. Reopening the
  store, replacing the prefix or using a custom reasoning normalizer
  requires a full check. A failed check never advances the count.
- On a private asynchronous restore, a current SQLite archive receipt for
  the same manifest also proves that occurrence IDs are unique. The reader
  can skip rebuilding their set. The native decoder checks each payload
  and creates a fresh dictionary per occurrence, so restoration can add
  IDs directly and skip a second mapping check. Stream format validation counts actual
  turn starts alongside its boundary, so the next turn only counts starts
  in the remaining suffix. Stored turn indices are never used as counts.
  Exposing or editing the restored timeline discards that shortcut.
- When an asynchronous SQLite append validates occurrence IDs, the stream
  finalizer can publish the same private history without building a second
  ID set. It requires the exact commit receipt, a matching fingerprint and
  an unchanged item count. An edit, a stale receipt or a custom ID restorer
  keeps the ordinary validation path.
- After a private asynchronous restore, SQLite can retain one segmented
  manifest descriptor and database change counters. This applies both to
  a newly opened store and to a switch from another thread or namespace.
  Private restores that overlap across conversations keep separate receipts
  until the first write attempt, exposure or release of the private owner.
  Each receipt holds a descriptor and change counters, without message bodies.
  Detached callers can use only the latest descriptor. The first fresh run
  checks the counters under `BEGIN IMMEDIATE`. A write by another conversation
  still invalidates earlier receipts.
  For segmented histories with an available fingerprint, SQLite stores a
  checksum binding the descriptor to that fingerprint in the same transaction.
  The writer fingerprints the incoming prefix and verifies the checksum only
  for the same private read. Exposing or editing the history invalidates the
  read token. Other reads and older records reconstruct the descriptor from
  the items. A match lets the writer save only the suffix. The check takes linear
  time and temporarily collects occurrence IDs to detect duplicates. The
  store retains neither the messages nor the ID set for this optimization.
  An edited prefix or a changed database falls back to a full snapshot.
  When a private restore falls back, the native writer still computes every
  payload reference and checks all occurrence IDs. If the private receipt
  has expired, the writer can validate each JSON item once for both hashes.
  The history fingerprint includes the occurrence ID. The payload address
  excludes it so repeated content still shares a row. Within the transaction,
  it looks up existing keys in batches of up to 128 and encodes only the
  missing payloads. This preserves the existing conflict policy. Stores
  with triggers keep the ordinary insert path.
- On subsequent runs, a matching private fingerprint lets the writer check
  item shapes only in the suffix. It also skips comparing suffix IDs with
  every old ID when they fall inside a verified empty interval. IDs are still
  checked for duplicates within the suffix. An out-of-order ID outside the
  interval triggers a prefix scan. Mutable histories still require hashing
  the full prefix.
- A new item row is inserted without reading it back; only a conflicting ref
  is re-read and compared.
- No index duplicates a primary key, and `checkpoint_commits` is a
  `WITHOUT ROWID` table in new databases. That cuts the WAL written per save
  by about 17%.

To measure the effect of encoding on the original message strings, run

```bash
uv run python scripts/benchmark_checkpoint_writes.py --turns 1000 --payload-bytes 27000 --unicode --runs 5
```

On CPython, `initial_text_growth_bytes` measures how much the initial strings
grew during the first commit, including cached UTF-8 representations. The
later `python_peak_bytes` measurement covers a separate warmed commit.

SQLite readers accept either JSON text or a versioned MessagePack BLOB in
`checkpoint_message_items.item`. SQLite returns text as `str` and binary
rows as `bytes`. The MessagePack writer encodes the tagged array
`[1, payload]` with msgspec. The decoder validates the version, object
shape, string keys and JSON values. A typed decoder handles common nesting
depths in one pass. Deeper tool arguments use recursive validation. Unknown
versions and malformed rows fail before an append can publish.

Duplicate occurrences share a row across writer configurations. Manifest
pages, event rows and run records keep their existing encodings. The admission handoff
charges actual object sizes for both text and binary rows. Selecting another
writer never converts existing rows.

Use the offline benchmark to compare the same synthetic history in both formats.

```bash
uv run python scripts/benchmark_checkpoint_poll.py --restore continue --nested --item-codec msgpack
uv run python scripts/benchmark_checkpoint_poll.py --restore continue --nested --item-codec json
```

The seed process closes its connection before measurement. `item_bytes`
counts encoded payload bytes and `database_bytes` measures the entire
SQLite file. Smaller values may occupy the same number of pages.

Item payloads are not compressed. With WAL and `synchronous=NORMAL` a save
costs mostly CPU, not disk, and compressing would add CPU to every save.

When an Agent run ends, its cleanup code can still hold the message history.
On Linux with glibc, msgflux schedules `malloc_trim` on a background thread
one second after the most recent run completion. This gives the Agent time
to release its inputs and lets nearby turns reuse heap pages. All Agents in
a process share the schedule. The worker checks for
active Agent contexts before starting a trim. An overlapping run postpones
the scan until the last context exits and the delay elapses again. Continuous
activity can therefore keep pages resident. A scan that has already started
can overlap a new request.

The trim returns free heap pages to the OS. Python's automatic garbage
collection continues as usual. The next turn may need to fault those pages
back in. Set `MSGFLUX_MALLOC_TRIM=0` before starting the process to disable
trimming. Platforms without `malloc_trim` skip this work.

To compare idle RSS in fresh processes with the same SQLite history, run

```bash
uv run python scripts/benchmark_service_history.py --sessions 1 --turns 1000 --payload-bytes 27000 --idle-ms 1500
MSGFLUX_MALLOC_TRIM=0 uv run python scripts/benchmark_service_history.py --sessions 1 --turns 1000 --payload-bytes 27000 --idle-ms 1500
```

The probe samples `before_idle_rss_bytes` and `after_idle_rss_bytes` while
the session stays loaded, before forcing garbage collection for the usual
`idle_rss_bytes` measurement. The wait is a sampling window. It does not
guarantee that a background trim finished.

Keep extension durable state small. It is rewritten on every save. Anything
that is already in the timeline (for example tool outputs) should be referenced,
not copied.

### Streaming boundary

Providers emit arbitrary delta shapes, but checkpoints only accept coherent
timeline items. `ChatStreamAccumulator` builds ordered reasoning, assistant
message, and tool-call items while deltas are emitted to the caller normally.
At completion, failure, or interruption, the Agent appends one accumulator
snapshot and then the matching turn event. It does not persist every token and
does not rebuild the same response from a second aggregate string.

While a call streams, the history and tool aggregator share one argument
buffer per output index. The history lock protects appends and snapshot
reads. Individual fragments are joined in batches of 256. A snapshot
consolidates the received prefix into an immutable string that subsequent
reads can reuse. Later deltas leave previous snapshots unchanged. A final
Responses argument string replaces the partial value when authoritative.

The model publishes ordinary strings through `ToolCallAggregator.tool_calls`.
If a caller reads that mapping before completion, later deltas update the
published dictionaries eagerly so retained references stay current. The
history continues buffering independently in that case.

Reasoning items can carry portable `text` and `summary` plus opaque
`provider_state`. Opaque state is round-tripped unchanged only to the provider
that produced it. It may contain encrypted reasoning, reasoning details,
redacted thinking, or signatures; it can also live on a tool-call item when a
provider attaches its signature there.

## Context Propagation

Execution context should live outside `Agent` and outside `Module`, in a shared
context module.

The context should be entered at orchestration boundaries such as:

- `Agent.forward(...)`
- `Inline(...)`
- background task runners
- supervised parallel workers

Recommended context fields:

- `thread_id`
- `run_id`
- `parent_run_id`
- `root_run_id`
- `checkpoint_store`

### Precedence

Context resolution should follow this order:

1. explicit call argument
2. component-local configured value
3. inherited runtime context
4. generated fallback

This is what allows nested execution to inherit by default while still letting
the caller override identity explicitly.

## Root Agent

The root agent should run under a stable `thread_id`.

Its `run_id` should identify the current logical turn or execution.

Example:

```text
namespace = agent:research_root
thread_id = user_42
run_id = run_f13a2b
```

If the process crashes and the host re-dispatches that same run:

- same `thread_id`
- same `run_id`

the agent checks the store and resumes from the last saved boundary.

## Background Subagent

A background subagent should have its own `thread_id`. Sharing the root
agent's `thread_id` would mix two independent conversation histories and make
their checkpoint lifecycles unnecessarily dependent.

Its `run_id` should be the `task_id`. The lineage fields connect the child to
the execution that launched it.

Example:

```text
namespace = agent:research_worker
thread_id = worker_ab12cd34
run_id = task_ab12cd34
parent_run_id = run_f13a2b
root_run_id = run_f13a2b
```

This keeps two things true at once:

- the worker has an isolated conversation and checkpoint namespace
- the worker is resumable by its own task identity and remains linked to the
  root through lineage metadata

If the process collapses and the task is re-dispatched, the worker enters with
the same `(namespace, thread_id, run_id)` and resumes automatically if a
checkpoint exists.

## When A Subagent Needs More Input

The task does not need a special `blocked` status to represent "waiting for a
decision from the root".

Instead, the worker can finish the current task with a structured output such
as:

```python
{
    "kind": "needs_input",
    "question": "Should I preserve compatibility with the legacy parser?",
    "checkpoint": {
        "thread_id": "worker_ab12cd34",
        "run_id": "task_ab12cd34",
    },
}
```

That keeps the responsibilities clean:

- the subagent stops cleanly
- the root decides whether to continue it
- continuation uses the same checkpoint identity

For runtime-managed background agents, the root usually does not need to build
that continuation call by hand. It can call `task_message(task_id=..., message=...)`.
The task store metadata points back to the tool, selected child agent, thread,
checkpoint namespace, and child run id. The dispatcher reconstructs the tool
call and passes the new message while preserving:

- the subagent's `thread_id`
- the task id as child `run_id`
- the original parent/root lineage
- the same checkpoint store

This makes `task_message` a routing operation, not a second task lookup API.
The resumed child still relies on the checkpoint store to decide whether it is
recovering an interrupted run or starting from the current task state.

## Inline And Nested Inline

`Inline` should use the same durability key:

```text
(namespace, thread_id, run_id)
```

A child inline should inherit the parent's `thread_id` by default.

It should get its own `run_id`, while also recording:

- `parent_run_id`
- `root_run_id`

Example:

```text
parent inline:
  thread_id = user_42
  run_id = run_parent

child inline:
  thread_id = user_42
  run_id = run_child
  parent_run_id = run_parent
  root_run_id = run_parent
```

This keeps identity tree-shaped without collapsing parent and child into the
same checkpoint stream.

## Parallel Functional Workers

Parallel execution needs stable child identities so one failed worker can be
retried or resumed without waiting for the others.

The recommended composition is:

```text
child_run_id = <parent_run_id>:<scope_id>:<item_key>
```

### `scope_id`

`scope_id` answers:

- where in the flow did this child come from?

Examples:

- `s2`
- `s4.body.s1`
- `translate_batch`

### `item_key`

`item_key` answers:

- which child inside that scope is this?

Examples:

- `w0`
- `customer_42`
- `translator`

Together they avoid collisions:

- `scope_id` distinguishes different parallel sites
- `item_key` distinguishes siblings in the same site

### Example

```text
parent run_id = run_a1b2c3

workers:
run_a1b2c3:s2:w0
run_a1b2c3:s2:w1
run_a1b2c3:s2:w2
run_a1b2c3:s2:w3
```

If only `w1` fails:

- the supervisor increments `attempt` for `w1`
- re-dispatches only `run_a1b2c3:s2:w1`
- the worker checks its checkpoint and resumes if possible

The other workers continue normally.

## Why `key_fn(item)` Can Exist

For data-driven parallelism, index-based identities are sometimes too weak.

If item order can change between retries or restarts, replay by index becomes
fragile. A caller-supplied key function can provide a stable `item_key`.

Example:

```text
item_key = customer_42
```

instead of:

```text
item_key = 3
```

This is optional. Fixed-order worker lists can still use generated keys like
`w0`, `w1`, and so on.

## Persistence Provider Selection

Provider selection should stay outside runtime modules.

The host or bootstrap layer should decide which checkpoint backend to use and
inject that store into the components that need it.

Examples of future configuration names:

- `MSGFLUX_CHECKPOINT_PROVIDER`
- `MSGFLUX_CHECKPOINT_PATH`

The important rule is that `ToolLibrary`, `Agent`, and `Inline` should receive
stores, not own provider selection themselves.

## Summary

The durability model should stay simple:

- use `(namespace, thread_id, run_id)` as the checkpoint identity
- keep `attempt` out of the key
- derive resume from the presence of a checkpoint, not from a public boolean
- keep `TaskStore` and `CheckpointStore` separate
- use `task_id` as the `run_id` for background subagents
- derive stable child run ids in parallel execution from `scope_id` and `item_key`

That contract is enough to support:

- agent replay
- background subagent recovery
- nested inline inheritance
- one-for-one worker replay in parallel execution

without adding a large public surface too early.
