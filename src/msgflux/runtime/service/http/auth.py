"""Route-level authentication policies for AgentService HTTP extensions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import msgspec

AUTH_IDENTITY_SCOPE_KEY = "msgflux.auth.identity"


class AuthIdentity(msgspec.Struct, frozen=True):
    """Authenticated principal delivered to a route handler or authorizer."""

    id: str
    scheme: str = "bearer"

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("AuthIdentity.id must be a non-empty string")
        if not isinstance(self.scheme, str) or not self.scheme.strip():
            raise ValueError("AuthIdentity.scheme must be a non-empty string")


class RouteAuth(Protocol):
    """Authenticate one HTTP route from its ASGI request headers."""

    def authenticate(self, headers: Mapping[bytes, bytes]) -> AuthIdentity | None:
        """Return the authenticated identity, or ``None`` to reject the request."""
        ...


class _DefaultRouteAuth:
    pass


class _PublicRouteAuth:
    pass


DEFAULT_ROUTE_AUTH = _DefaultRouteAuth()
PUBLIC_ROUTE_AUTH = _PublicRouteAuth()

__all__ = [
    "DEFAULT_ROUTE_AUTH",
    "PUBLIC_ROUTE_AUTH",
    "AuthIdentity",
    "RouteAuth",
]
