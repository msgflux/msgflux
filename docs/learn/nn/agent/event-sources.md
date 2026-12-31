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
