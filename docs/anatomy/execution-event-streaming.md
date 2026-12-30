# Execution Event Streaming

This page describes the internal event path behind `Module.stream_events()` and
`Agent.watch(thread_id)`. The public usage contract lives in the
[Agent event-streaming guide](../learn/nn/agent/event-streaming.md).

## Design Goals

The runtime needs to support two related but different operations:

- start an execution and consume all of its events with `stream_events()`;
- attach to an existing thread, reconstruct its current presentation state,
  and consume only future events with `watch()`.

The implementation preserves these invariants:

1. reasoning, reasoning summaries, and assistant output retain provider order;
2. nested agents and background tasks remain observable;
3. reconnecting cannot lose an event between snapshot capture and subscription;
4. events are not duplicated merely because both APIs are active;
5. live events are not persisted as a second conversation history;
6. no subscriber queue or completed projection is retained without need.

## Layered Flow

The event path has four layers:

```text
provider stream
    ↓
ModelStreamResponse ordered LM journal
    ↓
Module/Agent lifecycle adapter
    ↓
_EventSink
    ├── direct _AsyncEventChannel → stream_events()
    └── process-local EventHub    → watch(thread_id)
```

Each layer has a narrow responsibility:

- `ModelStreamResponse` preserves provider event order without knowing about
  agents, threads, or presentation.
- `Module` and `Agent` convert model events into execution lifecycle events.
- `_EventSink` adds execution identity and timestamps exactly once.
- `EventHub` reduces events into live thread state and fans them out to active
  watchers.

## Ordered Model Events

Providers do not expose reasoning uniformly. A streaming response may contain:

```text
reasoning.delta
reasoning_summary.delta
output.delta
```

The old channel-specific consumers remain available, but consuming those
queues concurrently cannot reconstruct cross-channel order. For that reason,
`BaseStreamResponse` also owns a response-local ordered journal of
`LMStreamEvent` objects.

Each channel keeps its original deque when a consumer connects. A reader that
finds the deque empty registers for a wakeup under the channel lock. The first
publication wakes the reader, and further chunks in the same burst stay in the
deque without scheduling a callback per chunk. The end marker follows the
accepted chunks in that same deque.

Every producer call such as `add_reasoning()`, `add_reasoning_summary()`, or
`add()` appends one event to that journal. `consume_events()` first replays the
events already produced and then follows future events until the response
settles.

The journal is multicast rather than a single-consumer queue. This matters for
normal streamed Agent calls: the runtime can consume the response to publish
thread events while application code independently consumes or replays the same
`ModelStreamResponse`. The journal belongs to the response object and disappears
with it; it is not a global or durable event log.

The response collects text or byte chunks and joins them on a read of
`response.data`, including final settlement. A direct assignment replaces
the buffered content. The history accumulator separately joins text fields
when creating a snapshot, preserving earlier snapshots as more deltas arrive.
Consumers that need each delta should iterate the stream. Reading the full
output after every delta still requires copying the growing result.

The journal stores one frozen `LMStreamEvent` struct per published entry.
Readers share those objects. Replaying a closed journal needs no subscriber
or wakeup event. The journal retains the payloads until the response is
released so late readers can replay them.

Each reader keeps its own position in the journal. A reader that catches up
registers for a wakeup under the same lock that protects appends and closure.
The next append or close wakes it once, even if more events arrive before it
resumes. Readers drain up to 64 events at a time and yield control after a full
batch so a live HTTP watcher can send queued frames during a burst. Slow
watchers still have independent buffer limits.

When the producer runs on the reader's loop, it sets the wakeup event directly.
A producer on another loop or a worker thread schedules the wakeup on the
reader's loop.

The async model HTTP transport also yields control after 32 buffered items.
Halfway through a burst it schedules a counter reset. If the producer or
consumer suspends before reaching the limit, the reset runs and avoids an
extra pause. This gives readers and cancellation callbacks a chance to run
even when a single network read contains many events.

## Lifecycle Adaptation

`Module._aconsume_event_response()` maps ordered LM events into public execution
events:

| LM event | Execution event |
| --- | --- |
| `output.delta` | `message.delta` |
| `reasoning.delta` | `reasoning.delta` |
| `reasoning_summary.delta` | `reasoning_summary.delta` |

For streamed responses, `model.response` is registered as a consumer finalizer.
It is emitted only after the stream settles, when response type, token usage,
latency, and TTFT are available. Non-streaming responses emit their available
reasoning and summary immediately before `model.response`.

Intermediate model responses that select a tool are drained before the tool is
executed. Consequently the observable order remains:

```text
model.request
reasoning_summary.delta
model.response
tool.start
tool.end
```

This prevents tool-loop reasoning from becoming an opaque internal detail.
A policy rejection instead produces one `tool.blocked` event with the public
arguments and reason. Because the implementation never starts, it does not
produce `tool.start` or `tool.end`.

## Event Identity

`_EventSink.emit()` creates the immutable `ExecutionEvent`. It adds:

- a UTC ISO 8601 timestamp;
- the current `run_id`;
- a nested `source_path` built from `event_source()` contexts;
- thread, namespace, parent-run, and root-run identity on `run.start`.

Context that remains stable for the run is intentionally carried by
`run.start`, rather than repeated on every token delta. A nested path can look
like:

```text
agent:root
agent:root → tool_library:root_tools → agent:reviewer
background:research → agent:researcher
```

There is no public `sequence` field. Consumers use iterator order. A durable
event log, if introduced later, would need its own storage-level sequence and
replay semantics instead of persisting a redundant in-memory ordinal.

## Direct Execution Streams

`stream_events()` creates an `_AsyncEventChannel` and runs the module under its
sink. Every emitted event is delivered to that channel and also published once
to the shared hub.

The iterator owns the execution it starts. If its consumer closes early, the
runtime requests cancellation through the execution's abort signal and cancels
the local async task. On success it finishes with `message.end`, `turn.end`, and
`run.end`; on failure it emits `run.error` before re-raising.

The local channel ends with its root execution. It therefore cannot by itself
follow a background task that outlives the root. That is the role of a thread
watcher.

## Publication Without `stream_events()`

An Agent run installs a hub-only sink even when it is called through `call()` or
`acall()`. This is required because a watcher may attach after the run starts.
Waiting until the first watcher appears would make earlier partial state
impossible to reconstruct.

A non-streaming result emits its terminal message and run boundaries before the
call returns. A `ModelStreamResponse` is finalized by a detached event consumer:

- async calls retain an `asyncio.Task` until it settles;
- sync calls run the consumer through the shared executor with a copied
  `contextvars` context.

Because the model journal is multicast, this detached consumer does not steal
chunks from application code.

## Process-Local Event Hub

`EventHub` is an internal process-wide service keyed by `thread_id`. Every
publication performs two actions under one reentrant lock:

1. reduce the event into the thread's live projection;
2. enqueue the same event for the thread's current watchers.

It does not retain completed events. When no run, tool, or background task is
active, the projection is removed as soon as the final watcher unsubscribes.
When no watcher exists, no subscriber queue is allocated.

The live projection contains only state required to open a UI mid-execution:

- active runs and their namespaces;
- accumulated assistant output;
- clear-text reasoning and reasoning summaries;
- running tool calls and their arguments;
- unsettled background tasks and their latest progress.

Streaming chunks are kept as lists and joined only when a snapshot is created.
This avoids quadratic string concatenation while still providing complete
partial text to reconnecting clients.

## Atomic Watch Subscription

The unsafe form of reconnect is:

```text
load snapshot ── event occurs ── subscribe
                         ↑ event is lost
```

`ThreadWatcher.__aenter__()` instead asks the hub to load durable messages,
capture the live projection, and register the watcher while holding the same
lock used for publication:

```text
hub lock
  ├── load latest ChatMessages
  ├── copy active runs, tools, and tasks
  └── register subscriber
release lock
```

Publishers that arrive during this operation wait for the lock and then enqueue
their events to the newly registered watcher. Events are buffered in its async
queue until iteration begins.

The returned `ThreadSnapshot` combines two kinds of state:

- durable conversation messages loaded from the Agent's checkpoint store;
- ephemeral process-local state reduced by the hub.

Leaving the context unsubscribes only that watcher. It does not cancel, pause,
or resume the observed execution, and the watcher does not terminate
automatically at `run.end` because another run or background task may continue
on the same thread.

## HTTP Snapshot Encoding

The HTTP snapshot endpoint uses `encode_snapshot()`. On native `msgspec-ext`
builds, plain observer histories project directly into JSON parts through the
optional ChatML projector, and watch snapshots stream bounded UTF-8 blocks into
the initial SSE frame without building the complete snapshot byte string.
Other histories, custom methods and non-native installs fall back to the
portable path in `encode_snapshot()`: convert the runtime snapshot with
`msgspec.to_builtins()`, including the supported `ChatMessages` hook, validate
the `SnapshotRecord` schema, then encode JSON. The schema supplies the wire
version and retains the same fields and nested JSON representations as the
portable projection.

The fast path avoids encoding the full history into temporary JSON and
decoding another copy of its strings before sending it. The `snapshot_record()`
helper remains available to consumers that need an independent portable record.

Each observation still receives a complete snapshot. Snapshot capture,
subscription ordering, bounded event queues, and detach behavior are unchanged.
HTTP compression runs after serialization; it reduces transferred bytes while
the decoded snapshot still occupies memory proportional to its contents.

An HTTP observer calls `ThreadWatcher.release_snapshot()` once the initial
snapshot blocks or fallback frame have been prepared, including when encoding
raises or the request is cancelled. The watcher can then continue consuming
events without retaining that history. This explicit ownership release keeps
the in-process `watcher.snapshot` behavior unchanged for other callers,
including snapshots already retained by application code.

The snapshot endpoint and the first watch frame prepare their detached snapshot
in a worker thread. If the request is cancelled while preparing it, the handler
joins the worker before releasing watcher state. HTTP compression keeps
small bodies synchronous and moves bodies of 64 KiB or more to a worker thread
so large snapshots do not hold the service loop during gzip or zstd compression.
Queued watch events are framed in batches of 32; after yielding 128 frames the
stream yields once so a large backlog cannot monopolize the loop while the
consumer stays ahead of burst producers.

For a reproducible probe run:

```bash
uv run python scripts/benchmark_service_http_loop.py --rounds 3
```

## Nested Agents And Background Tasks

Nested modules inherit the active event sink through `contextvars`.
`event_source()` extends their `source_path`, and run identity separates
parallel or nested work without creating another public event stream.

Background work crosses an executor boundary, so `BackgroundTaskDispatcher`
reinstalls a hub sink and its execution context in the worker. Task state
transitions produce:

```text
task.start   # dispatched or requeued
task.update  # running or progress changed
task.end     # completed, failed, paused, or interrupted
```

An agent running as a background task publishes its nested model, reasoning,
message, and tool events through that sink. The task projection remains active
after the root Agent reaches `run.end`, allowing a later watcher to reconnect
and continue observing it.

## Bounded Service Activity

The service reduces the stream it already consumes into a small worker-owned
activity projection. It keeps at most eight control-event labels and updates
the latest observed timestamp for deltas without retaining their payloads.
An explicit interruption request records its first request time separately.
This adds no subscriber queue, checkpoint history or durable event journal.

The activity endpoint reads admission identity and this projection without
acquiring a session or loading checkpoint state. Ages use a monotonic clock;
event timestamps retain the original event clock. The projection disappears
with its worker. It is diagnostic evidence about observed boundaries rather
than a stack trace, proof of quiescence or a replacement for recovery inspection.

## Service Read Offload

Result, inspection, status, run-list, thread-list, health and activity reads
move ordinary SQLite checkpoint and journal lookups off the service event loop
for built-in stores. Built-in SQLite checkpoint reads use the cooperative
reader, which releases the snapshot lock between manifest pages and closes
partial progress on cancellation. If the saved snapshot changes mid-read or
history cannot be reused, the reader discards partial progress and performs its
fallback regular read synchronously while holding the store lock; only the
normal page path yields between pages.

Other synchronous checkpoint stores and journal or metadata projections run in
worker threads; custom stores that expose `aload_state` are awaited through
their own async implementation. Offloaded reads are joined before releasing a
session lease or the service lock, so cancellation cannot close resources while
a worker still uses them. Custom store and agent hooks called from those
workers must be thread-safe, as they already were for async Agent checkpoint
writes.

Final-answer projection scans ordinary trailing message records when the
history has stable unique item IDs, before falling back to the full ChatML
projector for tool, reasoning, legacy or malformed shapes. It keeps the same
answer contract; complex or malformed checkpoints still use the projected path.
For a reproducible probe run:

```bash
uv run python scripts/benchmark_service_read_loop.py --rounds 3 --lock
```

## Durability Boundary

Execution events are presentation and observability data. They are deliberately
not written to `CheckpointStore`:

- `ChatMessages` remains the durable interaction timeline;
- task stores remain authoritative for durable background-task state;
- the hub contains only current in-process presentation state;
- reconnect after process restart begins from durable state and receives only
  newly produced events.

This avoids duplicating assistant messages in both conversation history and an
event log. It also keeps future replay design independent from live websocket
delivery.

The built-in hub does not coordinate multiple Python processes. Deployments
with several workers must route a thread to one process or bridge events through
an external broker. Such a broker can reuse `ExecutionEvent`, but it should not
be hidden inside `CheckpointStore`.

## Main Implementation Files

| File | Responsibility |
| --- | --- |
| `src/msgflux/_private/response.py` | Ordered, multicast LM event journal |
| `src/msgflux/nn/events.py` | Model-response event adaptation and compact metrics |
| `src/msgflux/nn/modules/module.py` | Lifecycle boundaries, direct streams, and detached consumers |
| `src/msgflux/runtime/events.py` | Event shape, sink, timestamps, and source identity |
| `src/msgflux/runtime/event_hub.py` | Live projections, atomic watch subscription, and fan-out |
| `src/msgflux/runtime/background.py` | Background execution context and task publication |
| `src/msgflux/tasks/handle.py` | Task progress and terminal transition events |

## Delivery latency

The native ASGI adapter frames compact JSON bytes directly with fixed SSE event
names and CRLF delimiters. JSON encoding escapes line breaks in payloads.
This avoids converting each payload to text and back to bytes.

The HTTP stack applies OpenTelemetry, optional CORS, bearer authentication
and optional compression in that order. CORS handles browser preflight before
authentication. The router compiles request decoders when registering routes.
Streaming responses race the writer against a disconnect listener. Closing
either side cancels and joins the other task. The writer explicitly closes
the records generator even if cancellation interrupts an ASGI send.

The local daemon specifies TCP explicitly on its pre-bound socket so asyncio
enables TCP_NODELAY for accepted connections. This avoids delayed writes
when the snapshot and the first events arrive close together.

The HTTP watch endpoint sends the snapshot separately. Each subsequent write
contains up to 32 complete SSE frames in publication order. The server takes
only events already queued when it reads the first event. It never waits to
fill a batch. Buffer limits still count individual events.

### Measure the HTTP adapter

Run the same script in separate processes for each adapter and event loop.
For example, the following command uses the Python standard library loop.

```bash
MSGFLUX_EVENT_LOOP=asyncio uv run --extra service python scripts/benchmark_service_sse.py
```

The benchmark sends 50 warm-up requests and 500 measured requests over one
loopback connection. Each response includes a fresh snapshot and 128 queued
deltas from a synthetic event source. The client validates the frame count and
CORS response, then reports a digest of all response bodies for comparison.
Compare first-byte and completion times separately. RSS values cover the server
process after garbage collection and are available on Linux with procfs. The
benchmark excludes model inference, SQLite work and client memory.

### Measure durable checkpoint observation

Run these commands separately to compare an idle observer reconnecting with
a cursor and an observer requesting a full snapshot.

```bash
uv run python scripts/benchmark_checkpoint_poll.py
uv run python scripts/benchmark_checkpoint_poll.py --snapshot
```

A child process seeds 2,048 messages with 4 KiB payloads in a temporary SQLite
database. The reader reports latency over 20 reads, RSS before and after GC on
Linux, and SQL statement count and peak Python allocations in separate probes.
Use `--cache-kib 512` to vary only the reader's SQLite page cache target.
The diagnostic `PRAGMA shrink_memory` runs after timing. A change in RSS also
depends on allocator behavior, so it cannot measure live SQLite pages directly.
This benchmark covers `watch_commits` storage reads, separate from HTTP SSE.

### Measure checkpoint validation before prompt admission

```bash
uv run python scripts/benchmark_checkpoint_poll.py --admission
```

This mode seeds a completed run and measures the Agent service check performed
before it admits a new prompt. It excludes HTTP, journal writes and model work.
The reader uses the same separate writer process and memory probes as the
checkpoint observation benchmark.

For normalized SQLite checkpoints the service validates every manifest entry
and payload in one read transaction. The built-in validator can discard each
batch after validation when there are no workspace command receipts. It walks
the manifest from newest to oldest so each page is read once, fetching payloads
in batches of up to one manifest page. Missing or malformed payloads still block
admission. The number of reads still grows with history length.

Command reconciliation needs the full timeline to match tool outputs to their
intent offsets. Custom validators and stores also keep their full checkpoint
read. The Agent still restores the conversation for execution.

### Measure Agent history restoration

```bash
uv run python scripts/benchmark_checkpoint_poll.py --restore continue
uv run python scripts/benchmark_checkpoint_poll.py --restore resume
```

Both commands seed 512 turns by default. Each turn has a start, a user message,
an assistant reply and a closing event. Set `--items` to a multiple of four
to change the timeline length. The payload size applies to each message.

The first command loads a completed conversation for a new run. The second
restores a paused run and resumes the last turn. Both include SQLite reads,
validation and ChatMessages hydration. They exclude model execution, HTTP and
the admission journal. Each full read visits the manifest pages once and
reverses the resulting list in place to recover chronological order.
Restoration still needs memory proportional to the full conversation.

To measure the cost of nested objects, add `--nested` to either command. For
example, this probe resumes a paused run with multipart content and model usage
metadata on each message.

```bash
uv run python scripts/benchmark_checkpoint_poll.py --restore resume --nested
```

### Ownership of restored messages

The SQLite reader decodes a fresh JSON payload for each occurrence, including
occurrences that reference the same stored row. When the Agent continues or
resumes a thread, it can give the decoded list and metadata directly to
`ChatMessages`. The Agent still checks the shape of the conversation and
`ChatMessages` still restores legacy IDs and rejects duplicate IDs. Changes
made by the Agent or a hook stay local until a checkpoint is saved.

This transfer requires an exclusive read. The built-in SQLite store opts in
only when the original readers are in use. Wrapped readers, other stores and
custom checkpoint validators can retain a snapshot, so their histories are
copied before mutation. Ordinary hydration also copies by default. This keeps
nested content, tool arguments and metadata independent of borrowed snapshots.

When publishing a staged conversation after a successful save, the built-in
`ChatMessages._to_state()` already creates an independent snapshot. The target
can adopt that snapshot while the staged conversation remains isolated. The
same rule applies to stream settlement and automatic compaction. Custom
serializers still use defensive hydration.

### Passing validated SQLite rows to a worker

A new prompt needs a valid checkpoint before admission. The worker then opens
a fresh snapshot to continue the conversation. For completed or interrupted
runs without command receipts, the built-in SQLite reader can pass the
original JSON strings and occurrence IDs between these two reads. Admission
still validates every item. The worker reads the latest state and checks the
connection, namespace, thread, state digest, connection change count and
SQLite data version inside its snapshot. A mismatch causes a regular read,
even if the change was to an unrelated thread.

Each service can hold one pending transfer. The estimated budget is 512 KiB
for strings, tuples and list slots. It does not cap the memory required by
SQLite or the running Agent. If the history exceeds the budget or lacks
occurrence IDs, the reader drops the entire transfer and finishes validation.
Busy slots, borrowed validation transactions and custom readers use the
regular path. The worker consumes the rows once, decoding each occurrence
independently. Failed admission, scheduling errors and worker termination
also release unused rows. Idle sessions keep no transfer for the next prompt.

Run each probe in a separate process. The first pair compares sequential
prompts across preloaded sessions. The next two commands exercise contention
for the slot and a history that exceeds the budget.

```bash
uv run python scripts/benchmark_service_history.py --baseline
uv run python scripts/benchmark_service_history.py
uv run python scripts/benchmark_service_history.py --batch 16
uv run python scripts/benchmark_service_history.py --sessions 2 --turns 512 --payload-bytes 4096
```

The probe seeds the database in a child process and uses a local model reply.
Compare payload query counts and batch completion times at the same batch
size. An offered transfer may be discarded if a write intervenes. On Linux
the probe also reports RSS after garbage collection with sessions loaded,
idle, released and after closing both stores. Resident memory can stay high
even with zero pending rows.

### Measuring repeated saves in one run

After the first full checkpoint, the built-in Agent can check the live
history against its tracker without copying the committed prefix. It detaches
the new items before hashing them. Only that detached suffix and the control
updates reach the writer. A prefix edit falls back to a complete snapshot.
Custom serializers and checkpoint builders continue to receive independent
snapshots.

For an exclusively owned `ChatMessages` timeline, the first incremental save
hashes the committed prefix and the detached suffix. The timeline remembers
one SHA-256 state and the number of items covered. On subsequent appends with
that count, the Agent copies the hash state and feeds it only the new items.
Every save compares the resulting prefix digest to the acknowledged run
tracker. The memo describes the local timeline. It cannot acknowledge a write
or advance the store revision.

Indexing, iteration and raw list access expose mutable items. A caller can
retain a nested reference across saves, so exposure disables reuse for that
timeline even if the first save detects no edits. Insertion, replacement,
scope switches and custom copy hooks also take the full validation path.
Built-in synchronous readers can inspect items privately when they retain no
mutable references. Response metadata added to an already hashed item clears
the saved state. A fresh transfer from a store that guarantees exclusive
ownership starts with an empty memo.

Adding an item without an explicit occurrence ID uses the process counter
directly. When a batch supplies an explicit ID, the first such item triggers
the existing collision check, including IDs generated earlier in that batch.
The checkpoint writer still validates occurrence identity independently.

SQLite verifies prior payloads with indexed queries in bounded batches.
For a revision check, the cursor decodes each distinct payload in a batch
and releases its text before reading the next row. Occurrence IDs remain in
manifest order. Legacy entries without IDs use the normal restoration path
to derive their IDs. Full history reads still restore each occurrence.

After validating a segmented archive, the built-in SQLite store can reuse that
work for the next append. It remembers one committed base and an open interval
between two item IDs known to contain no existing ID. The upper bound can be
absent. Each bound is limited to 128 characters. A new process can generate
IDs below those in an older run, so both bounds matter. The store checks
uniqueness within the delta and moves the lower bound to its greatest ID.

Inside `BEGIN IMMEDIATE`, the store checks the exact base, local
`total_changes`, `schema_version` and external `data_version`. It samples the
next values before commit and publishes them only after commit. Triggers,
additional databases on the connection, changed counters, a different base or
IDs outside the interval require a fresh scan. Opening a writable blob on the
private connection disables reuse because these writes bypass the counters.
The store assumes writes go through SQLite and its normal locking
and change tracking. This check cannot detect out-of-band file corruption.
Full loads always read and validate the history.

The offline probe below seeds one run, adds a message before each save and
checks the conversation after reopening the database. It reports the first
save after seeding separately (`first_ms`, `first_store_ms`), then medians
over the following rounds (`total_ms`, `store_ms`, `agent_ms`). The store
breakdown is available for appends. The probe times only the save and
measures peak Python allocations on a separate iteration. The first two
cases keep the same total filler text while increasing the number of turns.
The third forces a full replacement by editing the first user message.

```bash
uv run python scripts/benchmark_checkpoint_appends.py --turns 512 --payload-bytes 40960
uv run python scripts/benchmark_checkpoint_appends.py --turns 4096 --payload-bytes 5120
uv run python scripts/benchmark_checkpoint_appends.py --turns 512 --edit
```

For a fixed text token count, pass a local Qwen3 tokenizer file. The optional
probe checks each synthetic text part before timing. It excludes chat templates,
special tokens, metadata and the messages added during the measured run.
This measures storage costs independently of inference and model context limits.

```bash
uv run --with tokenizers python scripts/benchmark_checkpoint_appends.py --turns 1000 --text-tokens 10000000 --tokenizer-json /path/to/tokenizer.json
```

### Reusing SQLite pages across runs

A continued conversation starts a new run with its own stream and revision.
The first save has no same-run append tracker. For segmented histories, the
built-in SQLite store remembers one successful commit's base, manifest
descriptor, content digest and database change counters. The retained record
contains no messages or list of occurrence IDs.

While holding the SQLite writer transaction, the store checks the namespace,
thread, local changes and SQLite data version. It also compares the digest of
the incoming prefix with the committed digest. A hook can change nested tool
arguments without changing an occurrence ID, so checking IDs alone would
lose edits. One pass over the canonical JSON yields both the prefix and full
digests. The Agent can reuse the latter to initialize its tracker only for
the exact base returned by that commit.

When the checks pass, the store calculates content addresses and issues
payload inserts only for new occurrences. It checks incoming IDs against
the prefix, shares complete manifest pages and rewrites a partial tail if
needed. The earlier run keeps its original pages. A rollback leaves the last
successful record intact. A changed prefix, intervening database write, new
connection, missing IDs or unsupported item values use the regular full
write. Same-run revisions keep their existing integrity checks.

The SQL work for a matching prefix scales with the suffix. Checking a mutable
timeline and copying the checkpoint still take time proportional to history
length. The following probes compare an append-only conversation with one
whose first user message changes on every turn.

```bash
uv run python scripts/benchmark_checkpoint_writes.py --turns 512
uv run python scripts/benchmark_checkpoint_writes.py --turns 512 --edit
```

Each timed iteration adds four items, commits a new run and prepares the
Agent tracker. The probe measures peak Python allocations and counts SQL
insert attempts in two separate untimed iterations. It verifies the final
checkpoint against the supplied messages. The probe excludes model inference,
service admission and Agent staging.

### Measure SQLite admission memory

Run each case in a fresh process so the previous request cannot change the
allocator's starting state. The second command creates an active request first
and verifies that the store rejects another request for the same thread.

```bash
uv run python scripts/benchmark_service_admission.py
uv run python scripts/benchmark_service_admission.py --busy
```

The default prompt contains 8 MiB of ASCII text. Use `--payload-bytes` to
change it. Timing excludes prompt creation, GC and closing the database.
On Linux the script samples RSS before creating the prompt, after dropping it
and running GC, and after closing the store. Allocators may keep freed pages
resident even after the connection closes.

The store hashes prompts longer than 32,768 characters in chunks, preserving
the original JSON fingerprint. A successful insert reuses the input string
in the admission record. SQLite can keep the last parameters of a cached
statement after both successful and rejected inserts. For long prompts the
store rebinds that statement to nulls while the transaction is active. The
query selects zero rows for a null thread ID, so no second row is written.

### Measure prompt admission over HTTP

Use separate processes for session startup, preloaded sessions and memory
sampling. These examples use the same event loop for all three runs.

```bash
MSGFLUX_EVENT_LOOP=asyncio uv run --extra service python scripts/benchmark_service_prompt.py --mode cold
MSGFLUX_EVENT_LOOP=asyncio uv run --extra service python scripts/benchmark_service_prompt.py --mode ready
MSGFLUX_EVENT_LOOP=asyncio uv run --extra service python scripts/benchmark_service_prompt.py --mode memory --payload-bytes 8388608
```

The client sends authenticated requests over loopback TCP from a separate
process. The service binds threads to a temporary SQLite admission journal.
The service runs an Agent with a fixed local reply. After one warm-up run,
`cold` includes loading the session and `ready` loads it before the timed
request. Both use fresh threads and measure the time from sending the prompt
to reading the HTTP 202 response. The benchmark checks completion and releases the session
outside that interval. These timings exclude waiting for model output.

The default timing workload sends 25 batches of four 4 KiB prompts. Adjust
`--rounds`, `--concurrency` and `--payload-bytes` to vary the workload.
The script reports p50, p95 and p99. Use enough requests to estimate the tail
and repeat each run when comparing versions.

Memory mode pauses one batch at the session factory until every prompt has
been decoded. It samples live Python allocations and Linux RSS there, then
releases the batch and samples again after session cleanup and GC. The
Python peak includes execution. This deliberately synchronizes requests
and enables allocation tracing, so the script omits latency percentiles.
On Linux, `process_peak_rss_bytes` covers the server process lifetime,
including warm-up. RSS can include freed pages retained by the allocator.

### Measure repeated prompts on active sessions

Use `active` to keep one loaded session per client connection for all batches.
The first command exercises four concurrent sessions. The second isolates
the cost of growing a single conversation with SQLite checkpoints enabled.

```bash
MSGFLUX_EVENT_LOOP=asyncio uv run --extra service python scripts/benchmark_service_prompt.py --mode active
MSGFLUX_EVENT_LOOP=asyncio uv run --extra service python scripts/benchmark_service_prompt.py --mode active --checkpoints --concurrency 1 --rounds 64
```

Each round sends a distinct request ID on each thread and waits for all
workers to settle before the next round. The service releases the sessions
after the final round. The optional `--checkpoints` flag stores conversation
history in a second temporary database, separate from the admission journal.

Compare the early and late medians over the first and last quarter of rounds.
Admission ends at the HTTP 202 response. Batch completion includes the client
process round trip and all worker execution through the terminal receipts.
Measuring both reveals when work shifts past the response and when the total
time also drops.
