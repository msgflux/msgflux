"""Dependency-free gRPC policy for embedded and remote AgentService hosts."""

import msgspec

DEFAULT_MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class ServiceGrpcConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Limits applied to both server and client gRPC message frames."""

    max_message_bytes: int = DEFAULT_MAX_MESSAGE_BYTES

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_message_bytes, bool)
            or not isinstance(self.max_message_bytes, int)
            or self.max_message_bytes <= 0
        ):
            raise ValueError("max_message_bytes must be a positive integer")
