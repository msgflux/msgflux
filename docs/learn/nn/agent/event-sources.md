# Event sources

A subscription connects a named source to an agent or a thread. An event
can start a run on an idle thread or steer an existing run. The service owns
the subscription while the agent is out of memory.

## Server-sent events

The SSE adapter connects to a trusted HTTP(S) endpoint with a GET request.
It uses the SSE `event` field to select messages. The default event name for
a frame without that field is `message`. The adapter parses JSON data when
possible and otherwise preserves the text. Comments and empty payloads do
not wake agents.

```python
from msgflux.runtime.service.sse import SSEEventSource

source = SSEEventSource(
    url="https://example.org/feed",
    headers_env={"Authorization": "FEED_AUTH"},
    read_timeout=60,
    max_event_size=1_048_576,
)
service.register_event_source("alerts", source)
await service.subscribe_thread(
    "thread_123", source="alerts", server="alerts", event="notice",
    filters={"priority": "high"},
)
```

This example registers the source on an existing service before starting
listeners. A matching `notice` can wake `thread_123` if its JSON payload
contains `"priority": "high"`. The environment variable `FEED_AUTH` supplies
the complete header value, including the authentication scheme. The URL
and headers come from the host. Subscription arguments cannot override them.
Treat incoming data as untrusted input.

The first subscription opens the connection. Listeners on the same source
at the same replay position can share it. The last listener closes it. Each
listener can buffer 16 frames. If it falls behind, it drains the accepted
frames and reconnects from its saved cursor. Other listeners keep reading.

Use a distinct SSE `id` on every event for durable delivery. The service
sends its saved cursor as `Last-Event-ID` when reconnecting. Replay depends
on server support. Without IDs the adapter assigns random event identifiers
and cannot recover missed events. SSE inherits the last ID when later frames
omit it, so mixing identified and unidentified frames can cause duplicates
to be suppressed. Event age starts when the adapter receives the frame.

The read timeout is the maximum idle interval between incoming bytes, in
seconds. Servers can send periodic comments to keep a quiet stream open.
The byte limit applies to each event. Invalid streams, oversized events and
permanent HTTP errors suspend the listener. Transient errors report retry
hints from `Retry-After` or the SSE `retry` field to the service.

## Configure a local service

Add a named source to your existing service manifest. Replace the endpoint
with a trusted feed and set `FEED_AUTH` in the service environment. The
following subscription assumes a configured agent named `worker`.

```toml
[event_sources.alerts]
type = "sse"
url = "https://example.org/feed"
headers_env = { Authorization = "FEED_AUTH" }
read_timeout = 60
max_event_size = 1048576

[[agents.worker.subscriptions]]
source = "alerts"
event = "notice"
filters = { priority = "high" }
```

Restart the service to load the alias. The service registers the source before
restoring subscriptions. Loading the declaration alone opens no connections.
The `worker` subscription routes matching events to its inbox.

For a runtime subscription instead, keep the source declaration, omit the
`[[agents.worker.subscriptions]]` section and choose one of these commands.

```bash
msgflux agents subscribe worker --source alerts --event notice
msgflux threads subscribe thread_123 --source alerts --event notice --once
```

The first command subscribes the worker's inbox. The second sends one notice
to an existing thread. For non-MCP subscriptions the CLI and manifest use
the source name as the server when omitted. MCP subscriptions still require
an explicit server. The Python and HTTP subscription APIs require both fields.

## Configure, preview and monitor feeds

```bash
msgflux events add builds --type sse --url https://ci.example.com/feed \
  --header-env Authorization=CI_AUTH
msgflux events list
msgflux events inspect builds --json
msgflux events listen builds --event build.failed --limit 1 --json
```

These commands use the local service config. Pass `--config PATH` to
choose another file. The first adds a named endpoint. Set `CI_AUTH` to
the complete Authorization header value, including any scheme. The next
two display metadata without URLs or credentials. The last opens its own
stream, prints the first matching payload and exits without creating an
agent or changing the service cursor. Treat previews as sensitive output.

```bash
msgflux events status --json
```

After restarting the service, use this command to query the authenticated
`GET /v1/events/status` route. It reports registered sources, listener
counts by state and the last event receipt time in this process. A source
with no listeners stays idle. One connection can serve multiple listeners.
The Python service and HTTP client expose `await client.event_source_status()`.

## Use a dedicated account token

For a feed that accepts bearer authentication, store its token in a named
account. Use the complete endpoint URL, including its path and query.

```python
from getpass import getpass
from msgflux.accounts import Accounts

url = "https://ci.example.com/events"
accounts = Accounts()
accounts.set_event_token(url, getpass("Feed token: "), "ci")
```

This stores a private credential for the exact URL under the `ci` account.
Use `Accounts(root)` if your service uses a custom `defaults.accounts_dir`.

```bash
msgflux events add builds --url https://ci.example.com/events --auth ci
```

This sets `auth = "ci"` on the SSE declaration. Connections use HTTPS
except on loopback. The adapter reads the token at connection time and
sends a bearer header. A 401 triggers one more lookup and one retry only
if the token changed. A missing or rejected token suspends the listener.
Do not also configure an Authorization header through `headers_env`.

Rotate with `set_event_token` or remove with
`accounts.remove_event_token(url, "ci")`. Changes apply on the next
connection. Neither operation changes the credentials used by models.

## Verify recovery with a live bot

With `mcp-server-filesystem` on your PATH and an OpenCode Go account named
`work`, run this opt-in test from the repository root. It makes a paid model call.

```bash
MSGFLUX_LIVE_ACCOUNT=work MSGFLUX_LIVE_MCP=1 uv run --extra service pytest -q tests/integration/test_live_service_mcp.py -k sse_window
```

The local SSE endpoint replays an event after the service restarts. The test
checks that the service resumes with `Last-Event-ID`, combines two distinct
events into one delivery and wakes the bot once. The bot must read a random
marker through the filesystem MCP server to complete the test.

## Measure filtered SSE fan-out

From a development checkout, run a loopback feed against a temporary SQLite
journal in WAL mode.

```bash
uv run --extra service python -m tests.benchmarks.sse_fanout --listeners 1000
```

All listeners share a connection and reject the same event. The benchmark
checks that each cursor advances without loading an agent. It reports
transaction commits, elapsed time and the longest gap between heartbeats
scheduled every 5 ms. Compare repeated runs on the same filesystem.

To measure accepted events as well as cursor updates, run the same feed
with coalescing enabled.

```bash
uv run --extra service python -m tests.benchmarks.sse_fanout --listeners 256 --coalesce
```

Each listener stores the event in a separate five-minute window. The benchmark
verifies the number of persisted subscriptions before closing the service.

The service writes up to 64 subscription cursors in one SQLite transaction
per event-loop turn. Each listener waits for that transaction before reading
its next page. A failed commit rolls back the group and listeners retry from
their previous cursors. A listener cancelled before the flush skips its write.
This grouping applies to both agent and thread subscriptions. It does not
combine event bodies or change how many times a bot is asked to run.

When multiple listeners are active, coalescing subscriptions can commit up
to 16 event writes together across threads and existing agent routes. Each
subscription keeps its own window and waits for the commit before processing
its next event. A rejected member rolls back to its own SQLite savepoint. If
the transaction fails, listeners retry from their previous cursors. A new
agent route receives its first event immediately. Within one service,
listeners targeting the same agent wait for each other's writes before
checking the agent's quotas. A waiting listener checks expiration when its
turn arrives. Different agents can share a commit without sharing windows or
cursors.

While processing a page, a listener gives other ready tasks a turn between
events after roughly 8 ms of work. A single database write can take longer.
The cursor still advances only after the page is handled. If the listener
stops midway, a source that supports replay can resend the page. The journal
uses event IDs to deduplicate deliveries already accepted for the thread.

## Measure merge windows

```bash
uv run --extra service python -m tests.benchmarks.event_merge --events 256 --payload-bytes 2048 --runs 3
```

This local benchmark feeds one subscription with synthetic events and checks
the order and count of all claimed members. It compares 16, 64 and 256 event
windows in memory and on a temporary SQLite WAL file. The report separates
ingestion time (`median_ms`) from claiming the batches (`claim_ms`).
The measurements exclude network, model and cursor checkpoint latency.

For `merge`, the listener stores each member once with its position in
the window. SQLite commits the member, deduplication key and updated window
metadata together. The service reconstructs the ordered `events` list when
it claims the delivery. Direct journal callers requesting a complete
`ThreadDelivery` also receive the full payload, including on replay.

Opening an older journal upgrades its schema automatically. An open window
can retain its original inline events and append new members in order.
Back up the journal before upgrading. Older versions cannot reconstruct
windows written with the new layout.
