"""Trusted event adapters for a service, including externally packaged sources."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import msgspec

from msgflux.runtime.service.records import ServiceConflictError
from msgflux.runtime.service.store import validate_identifier

if TYPE_CHECKING:
    from msgflux.runtime.service.subscriptions import EventSource


class EventSourceStatus(msgspec.Struct, frozen=True):
    """Listener counts and last receipt time in this process. No credentials."""

    source: str
    subscriptions: int
    active: int
    retrying: int
    suspended: int
    last_event: float | None


class EventSourceError(Exception):
    """A source can suspend a listener or supply a minimum retry delay in seconds."""

    def __init__(
        self, message: str, *, retryable: bool = True, retry_after: float | None = None
    ):
        super().__init__(message)
        if retry_after is not None and (
            not math.isfinite(retry_after) or retry_after < 0
        ):
            raise ValueError("retry_after must be finite and non-negative")
        self.retryable = retryable
        self.retry_after = retry_after


class EventSourceRegistry(Mapping):
    """Per-service adapters. No resources are acquired by lookup or listing."""

    def __init__(self):
        self._sources: dict[str, EventSource] = {}
        self._owned = {}
        self._closed = False

    def register(self, name: str, source: EventSource, *, owned: bool = False) -> None:
        if self._closed:
            raise RuntimeError("Event source registry is closed")
        validate_identifier(name, "name")
        if not callable(source):
            raise TypeError("source must be callable")
        if name in self._sources:
            raise ServiceConflictError("Event source already registered")
        if owned:
            if not callable(getattr(source, "aclose", None)):
                raise TypeError("Owned sources require aclose()")
            self._owned[id(source)] = source
        self._sources[name] = source

    def __iter__(self):
        return iter(self._sources)

    def __len__(self):
        return len(self._sources)

    def __getitem__(self, name: str) -> EventSource:
        return self._sources[name]

    async def aclose(self):
        """Release shared adapters once after all subscription tasks have stopped."""
        self._closed = True
        self._sources.clear()
        errors = []
        while self._owned:
            _, source = self._owned.popitem()
            try:
                await source.aclose()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("Event source cleanup failed", errors)
