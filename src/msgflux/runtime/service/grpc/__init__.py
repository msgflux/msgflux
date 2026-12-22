"""AgentService gRPC transport; server dependencies are optional."""

from msgflux.runtime.service.grpc.config import ServiceGrpcConfig
from msgflux.runtime.service.grpc.factory import create_service_server
from msgflux.runtime.service.grpc.records import ServiceGrpcInspection

_CLIENT_EXPORTS = {
    "AgentServiceGrpcClient",
    "AgentServiceGrpcError",
    "AgentServiceProtocolError",
    "GrpcThreadWatcher",
}

__all__ = [
    "AgentServiceGrpcClient",
    "AgentServiceGrpcError",
    "AgentServiceProtocolError",
    "GrpcThreadWatcher",
    "ServiceGrpcConfig",
    "ServiceGrpcInspection",
    "create_service_server",
]


def __getattr__(name: str):
    if name in _CLIENT_EXPORTS:
        try:
            from msgflux.runtime.service.grpc import client  # noqa: PLC0415
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith("grpc"):
                raise ImportError(
                    "Install gRPC service support with: uv add 'msgflux[service]'"
                ) from error
            raise
        value = getattr(client, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
