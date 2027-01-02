"""Isolation capability negotiation, not an operating-system sandbox."""

import msgspec

_MECHANISMS = frozenset({"filesystem", "network", "process", "resource_limits"})


def _mechanisms(values):
    if isinstance(values, (str, bytes)):
        raise TypeError("Isolation mechanisms must be a collection")
    result = frozenset(values)
    if not result <= _MECHANISMS:
        raise ValueError("Unknown isolation mechanism")
    return result


class SandboxRequirements(msgspec.Struct, frozen=True):
    mechanisms: frozenset[str] = msgspec.field(default_factory=frozenset)

    def __post_init__(self):
        msgspec.structs.force_setattr(self, "mechanisms", _mechanisms(self.mechanisms))


class SandboxCapabilities(msgspec.Struct, frozen=True):
    """Trusted backend declarations; a successful check is not enforcement."""

    mechanisms: frozenset[str] = msgspec.field(default_factory=frozenset)

    def __post_init__(self):
        msgspec.structs.force_setattr(self, "mechanisms", _mechanisms(self.mechanisms))

    def require(self, requirements: SandboxRequirements) -> None:
        if not isinstance(requirements, SandboxRequirements):
            raise TypeError("Expected SandboxRequirements")
        missing = requirements.mechanisms - self.mechanisms
        if missing:
            raise PermissionError(
                f"Unsupported isolation mechanisms: {', '.join(sorted(missing))}"
            )
