"""Local process discovery and startup for AgentService backends."""

from msgflux.runtime.service.local.discovery import (
    connect_local_service,
    inspect_local_service,
    restart_local_service,
    stop_local_service,
)
from msgflux.runtime.service.local.records import LocalServiceStatus
from msgflux.runtime.service.local.runner import (
    build_manifest_service,
    serve_local_service,
)

__all__ = [
    "LocalServiceStatus",
    "build_manifest_service",
    "connect_local_service",
    "inspect_local_service",
    "restart_local_service",
    "stop_local_service",
    "serve_local_service",
]
