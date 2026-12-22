"""AgentService gRPC transport; server dependencies are optional."""

from msgflux.runtime.service.grpc.config import ServiceGrpcConfig
from msgflux.runtime.service.grpc.factory import create_service_server
from msgflux.runtime.service.grpc.records import ServiceGrpcInspection

__all__ = [
    "ServiceGrpcConfig",
    "ServiceGrpcInspection",
    "create_service_server",
]
