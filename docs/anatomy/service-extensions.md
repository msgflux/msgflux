# Service Extensions

Service extensions are optional ASGI/HTTP capabilities attached to an existing
`AgentService` application. The core contract lives in
`msgflux.runtime.service.extensions`; it does not depend on any particular
extension implementation.

## Discovery And Selection

- `ServiceExtensionCatalog` discovers metadata from the
  `msgflux.service_extensions` entry point group and configured factory
  overrides.
- The catalog is metadata-only until an extension is selected. Configured
  entries in `[service_extensions.<name>]` are the selection set; installed
  entry points alone never expose routes.
- `load_service_manifest` resolves configured names and stores the catalog on
  `ServiceManifest`. `msgflux config validate` imports selected factories and
  binds options without invoking them.
- The local runner creates fresh selected extension instances and passes them to
  `create_service_app`.

## Registration And Lifecycle

`create_service_app(..., extensions=...)` creates a
`ServiceExtensionInstallation`, validates unique non-empty names, calls
`on_register(service)` followed by `register_http(router)` for each extension,
and drives `on_startup()` and `aclose()` through the ASGI lifespan. Extension
routes are registered on the same `Router` as built-in routes, after the core
routes, so duplicate routes fail at construction. The existing authentication,
compression, CORS, and telemetry middleware wrap extension routes unchanged.

Startup failure closes extensions in reverse order before the ASGI lifespan
reports `lifespan.startup.failed`. Cleanup is idempotent for an installation so
lifespan shutdown and the runner's app-construction failure path cannot release
an extension twice.

## Route Authentication

`Router.route(..., auth=policy)` accepts an object with an
`authenticate(headers)` method returning `AuthIdentity` or `None`.
`PUBLIC_ROUTE_AUTH` explicitly marks an unauthenticated route. Routes without a
policy keep the host service bearer token, and the authenticated identity is
injected into handlers that declare a keyword-callable parameter annotated
exactly as `identity: AuthIdentity`. Registration rejects path-parameter
collisions, positional-only injection signatures, and identity injection on
public routes. Query names are excluded from query parsing only when that name
is actually injected, so typed handlers can still use `query_string` without
`raw_query=True`. Protected routes reject duplicate `Authorization` headers
before invoking a custom policy. Authentication runs before request body/query
decoding.

## Raw Query Access

`Router.route(..., raw_query=True)` requires the handler to declare
`query_string: bytes` and skips host typed query decoding for that route.
`parse_query_pairs(query_string)` centralizes the host's 64-field limit and
returns ordered pairs without collapsing duplicates, so a protocol binding can
apply its own uniqueness and error-envelope rules. Raw request-body access is
not part of this hook.

## Responses And Headers

The ASGI primitives support custom headers on `Response` and `EventStream`.
Header names are normalized to lowercase and custom values override default
headers with the same name. Route handlers may also return a custom ASGI
response object implementing `async def send(receive, send)`; `dispatch` awaits
that method directly.
