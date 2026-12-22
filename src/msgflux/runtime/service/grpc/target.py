"""Loopback validation helpers for AgentService gRPC endpoints."""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit


def _ipv6_host(value: str) -> str | None:
    end = value.find("]")
    if end < 0:
        return None
    host = value[1:end]
    rest = value[end + 1 :]
    if rest and not (rest.startswith(":") and rest[1:].isdigit()):
        return None
    return host or None


def _host_port(value: str) -> str | None:
    if value.startswith("["):
        return _ipv6_host(value)
    if value.count(":") == 1:
        host, _, port = value.partition(":")
        if not host or not port.isdigit():
            return None
        return host
    if ":" in value:
        return None
    return value or None


def target_host(target: str) -> str | None:
    """Return the host portion of a gRPC target or bind address."""
    if not isinstance(target, str):
        return None
    value = target.strip()
    if not value:
        return None
    if "://" in value:
        parsed = urlsplit(value)
        if parsed.scheme != "grpc" or not parsed.netloc:
            return None
        value = parsed.netloc
    return _host_port(value)


def is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_loopback_target(target: str) -> bool:
    host = target_host(target)
    return host is not None and is_loopback_host(host)


__all__ = ["is_loopback_host", "is_loopback_target", "target_host"]
