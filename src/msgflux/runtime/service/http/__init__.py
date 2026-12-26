"""Native AgentService HTTP/SSE transport; server dependencies are optional."""

from msgflux.runtime.service.http.asgi import (
    MAX_QUERY_FIELDS,
    EventStream,
    Response,
    Router,
    parse_query_pairs,
)
from msgflux.runtime.service.http.auth import (
    PUBLIC_ROUTE_AUTH,
    AuthIdentity,
    RouteAuth,
)
from msgflux.runtime.service.http.client import (
    AgentServiceClient,
    AgentServiceHTTPError,
    AgentServiceProtocolError,
    RemoteThreadWatcher,
)
from msgflux.runtime.service.http.config import ServiceHTTPConfig
from msgflux.runtime.service.http.factory import create_service_app
from msgflux.runtime.service.http.records import (
    EventRecord,
    HealthRecord,
    MCPServerRecord,
    MCPServersResponse,
    MCPToolsResponse,
    ServiceInspection,
    ShutdownRequest,
    ShutdownResponse,
    SnapshotRecord,
)
from msgflux.runtime.service.http.session import AgentSessionClient

__all__ = [
    "AgentServiceClient",
    "AgentSessionClient",
    "AgentServiceHTTPError",
    "AgentServiceProtocolError",
    "AuthIdentity",
    "EventStream",
    "PUBLIC_ROUTE_AUTH",
    "MAX_QUERY_FIELDS",
    "parse_query_pairs",
    "RemoteThreadWatcher",
    "Response",
    "RouteAuth",
    "Router",
    "create_service_app",
    "ServiceHTTPConfig",
    "EventRecord",
    "SnapshotRecord",
    "HealthRecord",
    "MCPServerRecord",
    "MCPServersResponse",
    "MCPToolsResponse",
    "ServiceInspection",
    "ShutdownRequest",
    "ShutdownResponse",
]
