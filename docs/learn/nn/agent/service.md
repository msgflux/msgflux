# Embedded Agent Service

`AgentService` owns Agent executions independently of clients observing them.
A TUI or application can submit an input, disconnect its watcher, and attach
again while the run continues. No HTTP framework is required for this API.
The optional [HTTP/SSE adapter](service-http.md) exposes it to separate processes.
The [local service launcher](service-local.md#register-agents-from-toml) can
register named coding agents or custom Python factories from TOML at startup.
It can initialize a default configuration containing ready-to-use coding agents;
each AgentSession and its resources remain lazy per thread.

## Service, Agent Session, And Coding Session

| Component | Responsibility | Lifetime |
| --- | --- | --- |
| `AgentSession` | Supplies an Agent and its live dependencies: checkpoint/task stores, inbox, scope factory, and resource cleanup callback. | Created by the trusted host factory for one service thread. |
| `AgentService` | Owns executions across threads, persists admissions, and coordinates observation, interruption, steering, recovery, and shutdown. | Remains alive while clients attach or detach. |
| [`CodingSession`](coding-session.md) | Provides the application's API for one coding conversation: prompt, stream, history, observation, and run controls. | Creates an embedded service or attaches to a host-owned service. |

The service resolves each thread's `AgentSession` through its registered factory.
The factory receives the immutable `ServiceThread` binding, including its
`thread_id`, `agent_id`, and optional project `cwd`.
A `CodingSession` then delegates execution to that service using its thread ID.
Multiple coding facades can observe the same thread. They share the existing
checkpoint history and admission journal.

Both execution APIs use `prompt()`. On the service, callers supply `thread_id`
and a stable `request_id`; a coding session already identifies its thread and
can generate the request ID when one is omitted. Both return an admission receipt
once the input is recorded and work is scheduled. Use `wait()` for the settled
receipt, `watch()` for snapshot and future events, or `CodingSession.stream()`
for a finite iterator of one run's events. The `CodingSession` facade exposes
asynchronous `receipt()`, `runs()`, `latest_run()`, and `inspect_run()` queries so local and
service-backed sessions have the same interface. Run listings contain service
`RunSummary` records; checkpoint state remains host-local through its synchronous
`saved_state()` method. `AgentService.receipt()` itself remains synchronous for
trusted in-process host code. `CodingSession.snapshot()` and `watch()` expose
portable `SnapshotRecord` and `EventRecord` values, including when the facade is
attached to a local service. The lower-level `AgentService.snapshot()` and
`watch()` continue to use native `ThreadSnapshot` and `ExecutionEvent` values.
`CodingSession.stream()` remains a local convenience and yields `EventRecord`;
there is no corresponding stream method on the remote session client.

For operational recovery, `await service.inspect_run(thread_id, run_id)` returns
a `RunInspection` with the optional admission `receipt`, `checkpoint_status` and
`checkpoint_revision`, whether a `local_worker` is present, whether
`requires_quiescence` is set, `approval_phase`, `approval_request_count`,
`background_tasks` summaries, and human-readable `reasons`. Each task summary
contains `task_id`, `tool_name`, `status`, `updated_at`, and `error`. These
summaries are selected from the TaskStore for the thread and tasks whose
`root_run_id` or `parent_run_id` matches the inspected run. They omit task
results, progress metadata, arguments, and ownership claims. This inspection is
observational: it excludes raw checkpoint state, prompts, and owner IDs, and it
does not provide a `safe_to_resume` decision. `requires_quiescence` means the
trusted host still needs to establish that the old worker stopped; the
inspection itself is not that assertion.

Task summaries read persisted TaskStore state, independently of
`watch().snapshot.background_tasks`. A `queued` or `running` status after
restart does not prove a worker is alive, and a completed foreground checkpoint
does not imply its detached background tasks have completed. Reconcile task
ownership through the task recovery workflow before taking action.

The admission journal and checkpoint store are separate. Their statuses or
revisions can disagree, and inspection reads them at different times rather than
as one atomic snapshot. Treat `reasons` as diagnostic evidence, then reconcile
the underlying state and re-inspect before taking an action. Approval phase and
pending count are summaries only; use the host-authorized approval review flow
to inspect and decide individual requests. `approval_request_count` counts
requests in the saved batch, including requests with recorded decisions.
The `background_tasks` field is a tuple of lightweight `TaskSummary` records,
not a claim that those tasks are currently executing. Use the task store and
[background task recovery workflow](tools/background-tasks.md#inspecting-and-coordinating-recovery)
for durable task inspection and recovery.

## Read Recent Local Activity

For lightweight monitoring, use the activity projection instead of reconstructing
the checkpoint used by recovery inspection:

```python
activity = await service.run_activity(thread_id, receipt.run_id)
print(activity.status, activity.local_worker)
print(activity.last_event_type, activity.seconds_since_event)
print(activity.interrupt_requested, activity.seconds_since_interrupt)
```

This example reads the admission status, the latest event observed by this
service and the age of an interruption request. `AgentServiceClient.run_activity()`
returns the same `RunActivity` record over HTTP. Neither path loads the Agent,
hydrates conversation history, submits input, or resumes the run.

`recent_events` contains at most eight control-event summaries. Deltas update
the latest event and its age without replacing those summaries. The summaries
contain event type, timestamp, bounded source labels and a tool name when
available; they omit prompts, tool arguments, outputs and token text. Diagnostic
labels may be shortened to keep the projection bounded.

An event's age describes the last observed boundary, not the current stack or
proof of a stalled execution. An interruption request can remain pending while
cooperative cleanup finishes. Live activity is process-local: after the worker
settles or the service restarts, the projection returns durable admission status
with `local_worker=False`, empty summaries and no invented activity timestamps.
The interruption state is then `None`, since this process has no live signal
to inspect. Absence of a local worker does not establish another owner's
quiescence.
Use `inspect_run()` for recovery evidence and the result endpoints for answers.

## Prompt And Observe

The host registers a factory that creates a separate Agent for each thread.
`AgentSession` supplies its live dependencies; `SQLiteServiceStore` records
admission identities independently of conversation checkpoints.

```python
import asyncio
from pathlib import Path

import msgflux as mf
import msgflux.nn as nn
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.runtime import AgentSession
from msgflux.runtime.service import AgentService, SessionCachePolicy, SQLiteServiceStore


async def main():
    journal = SQLiteServiceStore()  # :memory: for this example
    service = AgentService(
        store=journal,
        default_agent="main",
        cache_policy=SessionCachePolicy(max_loaded=64, idle_timeout=300.0),
    )

    def create_session(thread):
        model = mf.Model.chat_completion("openai/gpt-6-luna")
        agent = nn.Agent(
            name="main",
            model=model,
            checkpoint_store=InMemoryCheckpointStore(),
            config={"stream": True},
        )
        return AgentSession(agent, on_close=model.aclose)

    service.register("main", create_session)
    thread = await service.open_thread(cwd=Path.cwd())
    try:
        async with service.watch(thread.thread_id) as observer:
            print(observer.snapshot.messages)
            receipt = await service.prompt(
                thread.thread_id,
                "Explain this project briefly.",
                request_id="explain-project-1",
            )
            async for event in observer:
                if event.type == "message.delta":
                    print(event.data["delta"], end="", flush=True)
                elif event.type in {"run.end", "run.error", "run.paused"}:
                    if event.run_id == receipt.run_id and len(event.source_path) == 1:
                        break
        settled = await service.wait(thread.thread_id, receipt.request_id)
        print(settled.status)
    finally:
        await service.aclose()
        journal.close()


asyncio.run(main())
```

Set `OPENAI_API_KEY` before running. The watcher captures a snapshot and subscribes
to future events through `Agent.watch()`. The service consumes the producer's
`stream_events()` internally, so observation does not own execution. Child Agents
may emit their own terminal events; the example filters by run and root source.

The example uses memory-backed stores and does not survive a process restart.
Use a file-backed journal and persistent checkpoint/inbox/task stores when the
application needs persistence. Nothing is written to the home directory by default.

### Share A Persistent Backend

A trusted factory can create Agents that borrow one host-owned
`SQLiteAgentBackend`. The service still creates one `AgentSession` per thread
and uses the backend's shared checkpoint, task, inbox, and approval stores:

```python
import asyncio
from pathlib import Path

import msgflux as mf
import msgflux.nn as nn
from msgflux.runtime import SQLiteAgentBackend
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore


async def main():
    state_root = Path.home() / ".msgflux-shared"
    state_root.mkdir(parents=True, exist_ok=True)
    backend = SQLiteAgentBackend(state_root)
    journal = SQLiteServiceStore(state_root / "service.sqlite3")
    service = AgentService(store=journal, default_agent="main")

    def create_session(thread):
        model = mf.Model.chat_completion("openai/gpt-4.1-mini")
        agent = nn.Agent(name="main", model=model, backend=backend)
        return AgentSession(agent, on_close=model.aclose)

    service.register("main", create_session)
    thread = await service.open_thread("main", thread_id="service-thread-1")
    try:
        receipt = await service.prompt(
            thread.thread_id,
            "Remember the marker silver fern.",
            request_id="remember-1",
        )
        settled = await service.wait(thread.thread_id, receipt.request_id)
        print(settled.status)
    finally:
        await service.aclose()
        journal.close()
        backend.close()


asyncio.run(main())
```

The factory creates a fresh model and Agent for each loaded thread binding.
`AgentSession` keeps the model outside the backend's lifecycle; `on_close`
releases it when that binding is closed. The service borrows the journal and
does not close it. Close `service` before `backend` so loaded sessions release
their binding leases first; `backend.close()` then closes the four shared
connections. See [Shared SQLite Backend](resources.md#shared-sqlite-backend)
for the layout, task isolation, and direct Agent usage rules.

## Admission And Concurrency

`prompt()` returns after its admission record is committed and its worker is
scheduled. The returned receipt initially has status `accepted`; `receipt()` or
`wait()` waits for the locally owned attempt to settle. If the same attempt is
resumed before its receipt is observed, the waiter follows its replacement
worker instead of returning an active receipt. A paused attempt with no local
replacement returns its paused receipt. If the worker is cancelled and its
journal is settled, `wait()` returns that terminal receipt. Cancelling the caller
waiting on `wait()` still raises `CancelledError` and leaves the worker running.
Worker settlement failures continue to propagate. A thread can have one
foreground execution at a time, while different threads run concurrently.

A repeated `(thread_id, request_id)` with the same input returns the same run.
Changing the prompt under the same identity raises `ServiceConflictError`.
Use a stable client-generated request ID for retries; correlation IDs are not
implicitly idempotency keys. Claims and finalization compare a journal revision
and owner, so a late finalization cannot replace a newer attempt.

The service generates a fresh run ID by default. Pass an explicit `run_id` when
an external protocol or caller already owns the durable execution identity. The
same identity rules apply: repeating `(thread_id, request_id)` with the same
input returns the existing receipt, while supplying a different explicit
`run_id` conflicts. An explicit `run_id` must be unique across service
admissions and must not already exist as a checkpoint in the target thread.

```python
receipt = await service.prompt(
    thread_id,
    "Run the tests",
    request_id="tests-1",
    run_id="tests-run-1",
)
```

Admission also checks the latest checkpoint before scheduling new work. If a
workspace command receipt has an uncertain outcome, `prompt()` raises
`ServiceRecoveryRequiredError` with the reconciliation reason and does not
admit or start another run. Recovery checks report the same error when a command
receipt still needs host reconciliation. Reconcile the command through the
trusted workspace host, then retry admission or recovery. An approval request
raised during a run is different: the run settles as `paused` and can be reviewed
and resumed through the approval flow.

A local command that reaches its deadline or output limit can record a
`terminated` receipt when the executor confirms the leader's exit status,
closed output pipes and an empty owned process group. The tool reports the
timeout or capture error, and the Agent can issue a subsequent command.
Missing termination evidence or a failure to persist the terminal receipt
leaves an uncertain outcome requiring reconciliation. Interrupted commands
are never retried automatically.

Set `AgentService(default_agent="main", ...)` to let `open_thread()` create a
thread without an explicit agent ID. The selected default must be registered.
A service with no configured default requires an explicit ID for a new thread;
it does not choose the first registered agent. Reopening a known `thread_id`
without an ID retains the stored agent, even if the default has changed. An
explicit conflicting ID is rejected. The HTTP client follows these same rules.

`open_thread()` records its logical binding without constructing an Agent. Its
optional `cwd` must be an absolute path to an existing directory; it is resolved to an
absolute canonical host path and becomes part of the immutable thread binding.
Reopening an existing thread without `cwd` returns its stored binding, while a
different explicit `cwd` conflicts. The path identifies a project location; it
does not grant filesystem or process permissions. Those remain factory-owned.
The factory runs when submission or a cold snapshot first needs the session.
Factory failure must release resources it acquired; successful sessions remain
loaded until the host releases them or shuts down the service. Registering the
same mutable Agent for different threads is rejected.

Existing SQLite journals gain the optional `cwd` column automatically. Older
threads keep `cwd=None`; opening them does not infer a workspace from the
frontend's current directory. A coding factory requiring a root must reject
such a binding. Open a new thread with an explicit root to start a new coding
conversation there.

## Disconnect, Wait, And Interrupt

Closing a watcher or cancelling `wait()` leaves execution running. Attaching a
watcher briefly loads the thread binding to capture its snapshot and subscribe
atomically, then drops its references to the Agent and stores. The watcher does
not pin those resources, so the host can release an idle binding while the
watcher remains open. The consumer can drain events already queued, and later
events published for that thread reach the same watcher after a fresh binding
loads. Live deltas are process-local; they are not a persistent event replay
cursor. A new snapshot query for an unloaded thread still calls the registered
factory to load its trusted dependencies.

`AgentService.aclose()` first stops admissions and drains its foreground workers,
then detaches only watchers attached through that service. Closing their queues
preserves already published events, so consumers can drain those events and
then reach the end of the iterator. Standalone watchers created directly from
an Agent or EventHub are not owned by the service and remain open.

```python
receipt = await service.prompt(thread_id, "Run the tests", request_id="tests-1")
# The client can detach while the service remains alive.
snapshot = await service.snapshot(thread_id)
await service.interrupt(thread_id, receipt.run_id)
settled = await service.wait(thread_id, receipt.request_id)
```

This example requests cooperative cancellation of one explicit run. It does not
interrupt another thread or an old run merely because it was previously selected.
`interrupt()` returns `False` if that run has no local worker.

## Steering And Dependencies

```python
await service.steer(thread_id, receipt.run_id, "Use the existing test runner")
```

Steering publishes to the selected execution's existing AgentInbox. The Agent
places the message at its normal model-request boundary. This API does not
implement a follow-up queue or dedupe retries of steering messages.

Use `steer_thread()` when the caller does not already know whether the thread is
busy:

```python
result = await service.steer_thread(thread_id, "Focus on integration tests")
if result.status == "queued":
    print("delivered to run", result.run_id, result.notification_id)
else:
    print("started run", result.run_id, result.request_id)
```

The service decides between two outcomes while holding its admission lock:

| `status` | Meaning | Identity returned |
| --- | --- | --- |
| `queued` | The thread's live run accepted the content in its AgentInbox | `run_id`, `notification_id` |
| `started` | The thread was idle and the content became a new prompt | `run_id`, `request_id` |

A genuinely idle thread (no live worker) admits a new prompt, so this call can
start a run. Existing admission guards still apply: a paused or failed run that
requires recovery, unresolved workspace command receipts, an unowned worker, a
run draining an interruption request, a run that already sealed its inbox for
finalization, and a thread being compacted all raise an error instead of being
bypassed. `queued` is never reported unless the run's inbox actually accepted
the message; the caller may retry a `ServiceBusyError` after the run settles.
Two concurrent steers on one idle thread start at most one worker: the winner
gets `started` and the other gets `queued`, or a retryable busy error if the
inbox already closed during finalization.

Neither outcome is idempotent. This entry point writes no notification journal
and deduplicates nothing, so do not resend after an uncertain transport failure:
inspect the thread (`runs()` or an observer) and decide explicitly. Contrast this
with `prompt(..., request_id=...)`, whose durable request identity makes a
repeated call return the same run.

For a workspace, create one binding in the host factory and reuse it in the
scope factory:

```python
from msgflux.runtime import AgentWorkspace, AgentSession


def create_session(thread):
    if thread.cwd is None:
        raise ValueError("This coding service requires a project cwd")
    workspace = AgentWorkspace.local(thread.cwd)
    agent = make_agent(thread.thread_id)  # host-defined Agent factory
    return AgentSession(
        agent,
        scope_factory=lambda scope: scope.with_overrides(workspace=workspace),
        on_close=workspace.aclose,
    )
```

The base scope inherits the Agent's configured workspace. The scope factory
can supply current workspace, permissions and principal. It
preserves the thread and service-owned run identity. `checkpoint_store`,
`task_store` and `agent_inbox` can also be supplied to `AgentSession`. A checkpoint
store must agree with one already configured on the Agent. The API does not
serialize factories, resources, credentials, or grants.

The service does not construct a local workspace from `cwd` automatically.
The factory can also use that host project directory with an existing Docker
backend and `AgentWorkspace.open()`. Tools still receive `AgentWorkspace` through
the same dependency injection, regardless of the chosen backend.

This thread-opening API identifies a directory on the service host; it does not
accept backend selection, connection credentials, container options, or an
exclusively remote filesystem path. Per-thread backend profiles and remote
locations require a future persisted workspace configuration. A host changing
its factory's backend must explicitly address existing thread and checkpoint
bindings rather than silently moving a conversation to another environment.

### Durable thread deliveries

A host can enqueue work for a thread without keeping its agent in memory.
After registering the factories, call `start()` on embedded services to resume
pending inputs from a file-backed `SQLiteServiceStore`. The HTTP app starts
dispatch during ASGI startup. Enqueuing also wakes the dispatcher.

```python
from time import time

await service.start()
delivery = await service.enqueue_delivery(
    thread_id,
    "Review the new issue",
    source="issue_tracker",
    deduplication_key="project-42/issue-17/opened",
    payload={"issue": 17},
    expires_at=time() + 3600,
)
print(delivery.delivery_id, delivery.status)
```

This records one input per thread, source and key. Replaying the same key
returns the existing delivery. Keep instructions in `content` and pass
untrusted event data separately in `payload`. The service stores both in the
journal, so exclude secrets. Times are Unix seconds. The dispatcher retries
blocked admissions with backoff and skips expired work. Deleting the thread
removes its deliveries.

Delivery means acceptance by the live inbox or admission of an idle prompt.
It does not confirm that the agent consumed the message. An idle admission
uses the delivery ID as its request ID. Live messages carry that ID as their
notification ID and deduplication key within the run. A crash between inbox
publication and journal confirmation can still cause redelivery in another
run. Make externally visible actions idempotent. Run one dispatcher per
journal and call `await service.aclose()` before closing the store.

After an abrupt exit, an unfinished dispatch retains its 60-second lease.
When the lease expires, the dispatcher checks for a committed admission
receipt before applying the attempt limit. A receipt settles the delivery
even on the final attempt. Without one, unexpired work is retried if budget
remains or moved to the dead letter queue. Check the run separately before
repeating a tool with external effects.

### Retry limits and dead letters

The dispatcher tries a delivery up to eight times, starting with a one-second
delay and doubling it up to 60 seconds. Busy threads and recovery gates consume
attempts without bypassing approvals. An exhausted input becomes a
`dead_letter` and stays in the journal. Expired work stops without replay.

```python
from msgflux.runtime.service import AgentService, DeliveryPolicy

service = AgentService(
    store=store,
    delivery_policy=DeliveryPolicy(max_attempts=5, initial_delay=2, max_delay=30),
)
```

This example gives each delivery five attempts. A local service can set the
same values in its manifest.

```toml
[delivery]
max_attempts = 5
initial_delay = 2
max_delay = 30
max_active_runs = 32
max_agent_event_runs = 4
```

The last two settings show the defaults. The dispatcher defers starting a
new run when 32 root workers are active across the service, or when an
agent already has four running conversations routed by agent subscriptions.
Direct user prompts can exceed these thresholds. Messages for a running
thread can still steer it. At global capacity, idle
deliveries stay in SQLite until a slot opens. Live steering, lease recovery
and expiration remain eligible. A per-agent deferral, a race during agent
loading or a pool above 999 workers uses the retry path with `initial_delay`
without spending the failure budget.
These settings limit admission, not the size of the persistent queue.

Inspect dead letters after correcting a factory failure or resolving a
recovery gate. The following example lists at most 20 and retries one by ID.

```python
failed = await service.list_deliveries(failed=True, limit=20)
for item in failed:
    print(item.delivery_id, item.thread_id, item.attempts, item.last_error)
if failed:
    result = await service.retry_delivery(failed[0].delivery_id)
    print(result.status)
```

Only unexpired dead letters with no committed admission can be retried.
Requeueing starts a new retry budget with the same delivery identity and a
cumulative attempt counter. It cannot rerun a failed model call. Use
`inspect_delivery(id)` to read the current status, error code, retry time and
run ID when available. `agents_status()` returns counts for registered agents
and `agent_activity(agent_id, limit=50)` lists recent deliveries. These
metadata views omit prompts, payloads and exception messages.

## Run Identity And Host Bindings

`receipt_for_run(thread_id, run_id)` locates the admission associated with a saved
execution. Applications can normally use prompt/watch without accessing live
dependencies. A trusted host that needs the live `AgentSession` acquires a lease:

```python
lease = await service.acquire_session(thread_id)
try:
    session = lease.session
    print(session.namespace)
finally:
    await lease.aclose()
```

The lease pins that loaded binding until `aclose()`. Do not keep the session or
its Agent, stores, inbox, or workspace after releasing the lease. A
service-backed [CodingSession](coding-session.md) facade stores the service and
thread identity and does not pin an Agent; its ordinary prompt, watch, history,
and recovery operations remain available across a release.

`await service.release_session(thread_id)` closes and evicts an idle loaded
binding, returning `True`; an already unloaded thread returns `False`. The
service raises `ServiceBusyError` while a foreground worker, lease, or
delegated task is using the binding. An attached watcher does not pin the
binding after its initial snapshot and subscription are captured. Cleanup
failure quarantines the binding and raises `ServiceRecoveryRequiredError` with
the cleanup cause, so a new factory result cannot overlap an incompletely
closed generation. Release preserves the durable thread binding, admissions,
checkpoints, tasks, approvals, and history; the next operation loads a fresh
Agent from the registered factory. It does not delete a thread or reset its run
IDs.

Host cleanup callbacks are not repeated automatically after failure, because
their effects may already have happened. A successful callback is also not
repeated when closing another owned store fails. The host must resolve a
quarantined binding's failed cleanup before replacing its resources.

## Automatic Session Cache Policy

`AgentService` defaults to `SessionCachePolicy(max_loaded=64, idle_timeout=300.0)`.
This bounds how many live thread bindings stay loaded and releases safely idle
bindings after five minutes. Configure the policy at service construction:

```python
from msgflux.runtime.service import AgentService, SessionCachePolicy

service = AgentService(
    store=journal,
    cache_policy=SessionCachePolicy(max_loaded=64, idle_timeout=300.0),
)
```

Each field controls one mechanism. Set `max_loaded=None` to disable the capacity
limit while keeping the timeout, or `idle_timeout=None` to disable the timeout
while keeping the capacity limit. Set `cache_policy=None` to disable both and
manage release manually. `max_loaded` must be positive when set. A timeout of
`0.0` requests release as soon as the binding is safely idle; it does not wait
for a watcher to drain its event buffer.

At capacity, the service first looks for an idle least-recently-used binding to
release before loading an unloaded thread for an operation. A foreground run,
host lease, delegated task, or unfinished stream finalizer prevents release;
the service does not cancel that work to make room. A completed task record
alone does not establish that its stream finalization has finished. If no
binding can safely be released, the operation
fails before its factory is called or an input is admitted. Cleanup failures
remain quarantined and continue to count against capacity until the host
resolves them. Loading, closing, and quarantined bindings also consume capacity,
so concurrent factories cannot exceed the configured limit.
Automatic release closes only resources owned by the session cleanup contract;
it does not delete thread history or other durable state. Model and workspace
objects remain host-owned unless the host supplies cleanup for them through the
session callback.

The policy applies to factory-created service bindings. An embedded
`CodingSession(agent)` retains its supplied Agent for that facade's lifetime and
disables automatic cache release. `AgentService.aclose()` stops its cache timer
and shuts down loaded bindings; the service borrows its admission journal and
leaves it open.

## Reopen And Recover

Use `SQLiteServiceStore("service.sqlite3")` to retain bindings and admissions.
Re-register trusted factories in a new service before opening an existing thread.
Persistent Agent checkpoints are a separate requirement; a journal alone cannot
reconstruct a started execution.

```python
receipt = service.receipt(thread_id, request_id)
# The host has inspected/reconciled any uncertain effects and established that
# the old worker stopped; clients cannot manufacture that evidence.
receipt = await service.resume(thread_id, request_id, worker_stopped=True)
```

An admission still `accepted` can start without replaying an earlier execution.
An attempt marked `running` after a crash requires quiescence and a checkpoint.
Without a checkpoint its outcome stays uncertain, so the service refuses to
resend the original prompt. A paused or failed run resumes under its existing
run ID and Agent's workspace, approvals and command-receipt validation. Only the
latest unfinished checkpoint can resume.

The [local daemon](service-local.md#recover-approvals-after-a-crash) can establish
old-owner quiescence for paused, unexecuted approval batches through registered
lifetime locks. This is a host capability; embedded services and HTTP clients
cannot infer it from elapsed time or a disconnected socket. Restart alone never
resumes an approval batch.

If command-receipt validation finds an uncertain command, recovery raises
`ServiceRecoveryRequiredError` with the concrete reason and schedules no worker.
The host must reconcile that command before retrying recovery; elapsed time alone
does not establish its outcome.

A terminal checkpoint written before the journal settled can reconcile its
receipt without another model call. These are separate transactions, not a
global transaction across checkpoint, task and admission stores. Store fencing
does not prevent a surviving old process from performing external effects.

`resume_checkpoint(thread_id, run_id, worker_stopped=...)` recovers by durable run
identity. If that checkpoint predates the admission journal, the host must first
establish quiescence and supply `worker_stopped=True`. The service validates the
checkpoint and records its existing identity before recovery; the original prompt
is not reconstructed. A terminal checkpoint settles without another model call.

Call `inspect_run()` before explicit recovery to see the observed admission,
checkpoint and outstanding reasons. The host still decides whether it has
reconciled the effects and can assert worker quiescence; inspection cannot make
that decision on the host's behalf.

## Shutdown And Ownership

`aclose()` stops admission, requests cooperative cancellation, joins foreground
workers and invokes session `on_close` callbacks. Cancelling its waiter leaves
shutdown running; another `aclose()` waits for the same operation. The service
borrows stores and does not close them automatically.

Close callbacks release factory-owned resources and must account for delegated
work using those resources. Non-cooperative code can delay shutdown. The service
is bound to one event loop; its journal operations are local synchronous SQLite
transactions. Network serving and daemon startup are separate integrations.
When factories use a host-owned [shared backend](resources.md#shared-sqlite-backend),
`aclose()` releases loaded sessions' binding leases. Close the backend after the
service; the backend does not close the journal, models, or workspaces.

## Manual Conversation Compaction

`await service.compact(thread_id)` compacts the latest paused or failed checkpoint
without changing its run status or admitting work. Pass `run_id=...` to verify
that a known run is still the latest admission. The service excludes concurrent
work on that thread while allowing other threads to proceed. Pending approvals
remain unchanged; uncertain effects require reconciliation.

See [manual compaction](compaction.md#compact-a-saved-execution-manually) for the
SDK contract and [HTTP compaction](service-http.md#compact-a-paused-or-failed-run)
for the endpoint and session client examples.

## Bind A Model To A Thread

Factories can opt into thread-level model selection through registration metadata:

```python
from msgflux import Model
from msgflux.nn import Agent
from msgflux.runtime.service import AgentConfiguration, AgentService, AgentSession

def create_worker(thread):
    return AgentSession(Agent(
        name="worker",
        model=Model.chat_completion(thread.model),
    ))

service = AgentService()
service.register(
    "worker",
    create_worker,
    configuration=AgentConfiguration(
        model="provider/default-model",
        supports_model_override=True,
    ),
)
thread = await service.open_thread("worker", model="provider/selected-model")
```

This factory constructs the model specified by the thread binding. New threads
use the explicit model or the registered default; reopening preserves the
stored choice. A conflicting explicit model is rejected. Factories that do
not declare support reject explicit overrides instead of silently ignoring them.
The built-in coding factory already supports this contract.

Legacy bindings with no recorded model remain readable and return `model=None`.
Registration inspection describes defaults; the thread binding describes the
selection saved for that conversation.

### Measure dormant threads

Run the benchmark from a development checkout with the service and test dependencies installed.

```bash
uv run --extra service python tests/benchmarks/dormant_service.py
```

The script samples process RSS, SQLite files, asyncio tasks and loaded sessions
after registering 1,000 factories, opening 10,000 threads and scheduling 5,000
future deliveries. Counts are cumulative and include the benchmark task. The
factories reject unexpected activation. No model or external listener runs.
Compare stages in the same process because RSS includes interpreter and SQLite
allocations and may remain elevated after shutdown.

### Measure competing agents

Run the same workload in separate processes to compare default instrumentation
with local tracing and in-memory metric aggregation.

```bash
uv run --extra service python -m tests.benchmarks.service_contention
uv run --extra service python -m tests.benchmarks.service_contention --otel
```

Each command submits eight rounds of eight agents on distinct threads with
four admission slots, a 50 ms retry interval and an 80 ms simulated model.
The JSON report includes time to first model call, total elapsed time, RSS,
peak concurrent model calls, attempts and completions per agent. The second
run also checks attempt counts against the exported metrics. It excludes
network exporters. Repeat both commands and compare medians on an idle host.
Use `--agents`, `--rounds`, `--cap` and `--retry` (seconds) to vary contention.
