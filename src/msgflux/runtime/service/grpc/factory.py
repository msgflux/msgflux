"""Lazy loading of the optional gRPC AgentService server dependency."""

from collections.abc import Callable

from msgflux.runtime.service import AgentService
from msgflux.runtime.service.grpc.config import ServiceGrpcConfig


def create_service_server(
    service: AgentService,
    *,
    token: str,
    config: ServiceGrpcConfig | None = None,
    address: str = "127.0.0.1:0",
    close_service: bool = False,
    event_buffer_limit: int | None = 1024,
    instance_id: str | None = None,
    on_shutdown: Callable[[], None] | None = None,
):
    """Create the gRPC server; install msgflux[service] for server support."""
    try:
        from msgflux.runtime.service.grpc.server import (  # noqa: PLC0415
            create_service_server as create_server,
        )
    except ModuleNotFoundError as error:
        if error.name and error.name.startswith("grpc"):
            raise ImportError(
                "Install gRPC service support with: uv add 'msgflux[service]'"
            ) from error
        raise
    return create_server(
        service,
        token=token,
        config=config,
        address=address,
        close_service=close_service,
        event_buffer_limit=event_buffer_limit,
        instance_id=instance_id,
        on_shutdown=on_shutdown,
    )
