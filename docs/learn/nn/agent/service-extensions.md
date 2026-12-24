# Service Extensions

Service extensions add optional capabilities and HTTP routes to an existing
[AgentService](service.md) host. They are separate from
[Agent extensions](extensions.md): an Agent extension adds hooks or tools to an
Agent, while a service extension attaches to the HTTP/SSE service application
and its lifecycle.

Installing a package that provides a service extension does not expose any
endpoint. The host must explicitly select the extension when creating the app or
through the local service configuration. When no extension is selected, no
extension routes exist.

The extension receives the service during registration, may register routes on
the native ASGI router, and participates in the application's startup and
shutdown lifecycle. Extension routes run behind the same bearer authentication,
compression, CORS, and telemetry middleware as the built-in service routes.

## Create An Extension

Subclass `ServiceExtension` and implement the optional hooks you need. The
following example registers a route that returns a JSON response with custom
headers and an SSE route that streams one event with custom headers.

```python
from msgflux.runtime.service.extensions import ServiceExtension
from msgflux.runtime.service.http import EventStream, Response


class DiagnosticsExtension(ServiceExtension):
    def __init__(self, label: str = "diagnostics"):
        self.name = "diagnostics"
        self.label = label
        self.started = False
        self.service = None

    def on_register(self, service):
        self.service = service

    def register_http(self, router):
        @router.route("GET", "/ext/diagnostics/status")
        async def status() -> Response:
            return Response(
                b'{"status":"ok"}',
                headers=(
                    (b"x-diagnostics-label", self.label.encode("utf-8")),
                    (b"cache-control", b"no-store"),
                ),
            )

        @router.route("GET", "/ext/diagnostics/stream")
        async def stream() -> EventStream:
            async def events():
                yield b'event: message\r\ndata: {"ready":true}\r\n\r\n'

            return EventStream(events(), headers=((b"x-stream", b"diagnostics"),))

    async def on_startup(self):
        self.started = True

    async def aclose(self):
        self.started = False
```

`register_http` receives the service `Router`. A route handler may return a
`Response`, an `EventStream`, or any custom object with an async
`send(receive, send)` ASGI method. `Response` and `EventStream` accept a
`headers` tuple; header names are matched case-insensitively and custom values
override the defaults. For example, overriding `content-type` on `Response`
replaces the default `application/json`.

### Raw Query Strings

Regular routes decode declared keyword-only query arguments with the host's
typed conversion. When a protocol binding needs to preserve protocol-specific
query syntax or duplicate names, opt in with `raw_query=True` and declare
`query_string: bytes`:

```python
from msgflux.runtime.service.http import Response, parse_query_pairs


@router.route("GET", "/ext/search", raw_query=True)
async def search(query_string: bytes) -> Response:
    pairs = parse_query_pairs(query_string)
    return Response(b'{"received":true}')
```

`raw_query=True` passes the raw ASGI query bytes without the host's typed
decoding. `query_string` is reserved for this injection; using it as a path
parameter is rejected at registration. `parse_query_pairs()` enforces the
host's 64-field limit by default and returns ordered `(name, value)` pairs with
duplicates preserved; the route decides whether duplicate names are allowed
and maps errors to its protocol envelope.

### Route Authentication

Extension routes inherit the service bearer token by default. Declare a route
policy with `auth=` to authenticate extension traffic separately. A handler
receives an `AuthIdentity` only when it declares a keyword-callable parameter
annotated explicitly as `identity: AuthIdentity`:

```python
from msgflux.runtime.service.http import AuthIdentity, Response, PUBLIC_ROUTE_AUTH


class HarnessAuth:
    def __init__(self, tokens):
        self.tokens = tokens

    def authenticate(self, headers):
        authorization = headers.get(b"authorization")
        for token, harness_id in self.tokens.items():
            if authorization == f"Bearer {token}".encode():
                return AuthIdentity(id=harness_id)
        return None


@router.route("POST", "/a2a", auth=HarnessAuth({"secret": "harness-a"}))
async def rpc(identity: AuthIdentity) -> Response:
    return Response(b"{}")


@router.route("GET", "/.well-known/agent-card.json", auth=PUBLIC_ROUTE_AUTH)
async def card() -> Response:
    return Response(b"{}")
```

Route policies only accept or reject requests for that route; the native
AgentService API keeps using the service token. `PUBLIC_ROUTE_AUTH` explicitly
allows unauthenticated access for a route such as a public Agent Card. A policy
must return an `AuthIdentity` or `None`. Routes reject `identity` path-parameter
collisions and positional-only injection signatures at registration. Query
parameters cannot override injected values, while other names such as
`query_string` remain available to typed handlers. Duplicate `Authorization`
headers are rejected before a protected route policy is called.

## Attach Extensions Programmatically

Pass selected extension instances to `create_service_app`:

```python
from msgflux.runtime.service.http import create_service_app

app = create_service_app(
    service,
    token="secret",
    extensions=[DiagnosticsExtension(label="local")],
)
```

`on_register` and `register_http` run while the application is constructed.
`on_startup` runs before the ASGI server accepts traffic, and `aclose` runs on
lifespan shutdown in reverse registration order. If startup fails, extensions
are closed before the failure is reported. Extension instances are owned by the
application that binds them; pass fresh instances to separate applications.

## Select Installed Extensions In Configuration

Packages can expose service extensions through the
`msgflux.service_extensions` entry point group:

```toml
[project.entry-points."msgflux.service_extensions"]
diagnostics = "demo_service_extensions:create_diagnostics"
```

Select an extension explicitly in the local service configuration:

```toml
[service_extensions.diagnostics]
factory = "demo_service_extensions:create_diagnostics"

[service_extensions.diagnostics.options]
label = "local"
```

Each configured `[service_extensions.<name>]` entry is selected. If `factory`
is omitted, the catalog resolves the installed `msgflux.service_extensions`
entry point with the same name. Listing metadata does not import plugin code;
only selected extensions are imported and constructed. A selected extension
that is not installed, has ambiguous entry points, or has invalid constructor
options fails validation or startup with an error naming the extension and
factory.

`msgflux config validate` validates selected service extension factories and
options without constructing extension instances. The local service runner
creates selected extensions at startup and passes them to the HTTP application;
the extension routes are available only while that daemon is running.

## Lifecycle And Security

| Hook | When it runs |
|------|--------------|
| `on_register(service)` | During `create_service_app`, before routes are served |
| `register_http(router)` | Immediately after `on_register`; register routes here |
| `on_startup()` | Before the ASGI lifespan reports startup complete |
| `aclose()` | During ASGI lifespan shutdown; also used to clean up failed startup |

Extension routes inherit the service's existing bearer authentication and
request limits. The shared bearer token does not provide per-user authorization;
an extension that exposes sensitive data or operations must document and enforce
its own access policy. See [Agent Service Over HTTP](service-http.md) for the
native routes and [Agent Service](service.md) for the execution model.
