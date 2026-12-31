"""Read a trusted SSE endpoint on behalf of AgentService subscriptions."""

from __future__ import annotations

import asyncio
import math
import os
import re
from collections.abc import AsyncGenerator
from contextlib import aclosing
from time import time
from typing import Literal
from uuid import uuid4

import httpx2
import msgspec

from msgflux.models.http_transport import _retry_after_seconds
from msgflux.runtime.service.event_sources import EventSourceError
from msgflux.runtime.service.subscriptions import EventPage, SourceEvent, Subscription


class SSEConfig(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """One trusted, fixed endpoint. Header values stay outside the manifest."""

    url: str
    type: Literal["sse"] = "sse"
    headers_env: dict[str, str] = msgspec.field(default_factory=dict)
    read_timeout: float = 60.0
    max_event_size: int = 1_048_576

    def __post_init__(self):
        try:
            url = httpx2.URL(self.url)
        except httpx2.InvalidURL:
            raise ValueError("Invalid SSE URL") from None
        if (
            url.scheme not in ("https", "http")
            or not url.host
            or url.userinfo
            or url.fragment
        ):
            raise ValueError(
                "Expected an HTTP(S) SSE URL without credentials or fragment"
            )
        if self.read_timeout <= 0 or not math.isfinite(self.read_timeout):
            raise ValueError("read_timeout must be positive and finite")
        if self.max_event_size <= 0:
            raise ValueError("max_event_size must be positive")
        reserved = {
            "accept",
            "host",
            "connection",
            "content-length",
            "transfer-encoding",
            "last-event-id",
        }
        for key, env in self.headers_env.items():
            if (
                not re.fullmatch(r"[A-Za-z0-9_-]+", key)
                or key.lower() in reserved
                or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env)
            ):
                raise ValueError("Invalid or reserved SSE header or environment name")
            reserved.add(key.lower())

    def create(self) -> SSEEventSource:
        """Build a separate connection pool for this source alias."""
        return SSEEventSource(
            self.url,
            headers_env=self.headers_env,
            read_timeout=self.read_timeout,
            max_event_size=self.max_event_size,
        )

    def headers(self, cursor: str | None) -> dict:
        headers = {}
        for key, env in self.headers_env.items():
            value = os.getenv(env)
            if not value or not value.isascii() or not value.isprintable():
                raise EventSourceError(
                    "Missing or invalid SSE header value", retryable=False
                )
            headers[key] = value
        if cursor:
            if not cursor.isprintable():
                raise EventSourceError("Invalid SSE cursor", retryable=False)
            headers["Last-Event-ID"] = cursor.encode()
        return headers


def _check_response(response):
    status = response.status_code
    if status != 200:
        delay = _retry_after_seconds(response.headers)
        raise EventSourceError(
            f"SSE endpoint returned HTTP {status}",
            retryable=status in {408, 425, 429} or status >= 500,
            retry_after=delay if delay is not None and math.isfinite(delay) else None,
        )
    media = response.headers.get("content-type", "").partition(";")[0]
    if media.strip().lower() != "text/event-stream":
        raise EventSourceError("Expected text/event-stream", retryable=False)


async def _read(config: SSEConfig, cursor: str | None):
    delay = None
    timeout = httpx2.Timeout(10, read=config.read_timeout)
    headers = config.headers(cursor)
    try:
        async with (
            httpx2.AsyncClient(timeout=timeout) as client,
            client.sse(
                config.url, headers=headers, max_event_size=config.max_event_size
            ) as stream,
        ):
            _check_response(stream.response)
            yield None, EventPage((), cursor)
            async for frame in stream:
                if frame.retry is not None and 0 <= frame.retry <= 2**53:
                    delay = frame.retry / 1000
                if not frame.data:
                    continue
                try:
                    data = msgspec.json.decode(frame.data)
                except msgspec.DecodeError:
                    data = frame.data
                item = SourceEvent(frame.id or uuid4().hex, time(), data)
                yield frame.event, EventPage((item,), frame.id or None)
    except (httpx2.SSEError, httpx2.DecodingError) as exc:
        raise EventSourceError(
            "Invalid or oversized SSE frame", retryable=False
        ) from exc
    except httpx2.RequestError as exc:
        raise EventSourceError("SSE connection failed", retry_after=delay) from exc
    raise EventSourceError("SSE stream ended", retry_after=delay)


class _Stream:
    """One upstream connection for listeners at a compatible replay position."""

    def __init__(self, config, cursor):
        self.cursor = cursor
        self.ready = False
        self.readers: set[asyncio.Queue] = set()
        self.task = asyncio.create_task(self._run(config))

    def _send(self, message):
        for reader in tuple(self.readers):
            if reader.qsize() >= 16:
                # Only this subscriber must replay from its last saved cursor.
                self.readers.remove(reader)
                reader.put_nowait(EventSourceError("SSE subscriber fell behind"))
            else:
                reader.put_nowait(message)

    async def _run(self, config):
        try:
            async with aclosing(_read(config, self.cursor)) as pages:
                async for name, page in pages:
                    self.ready = True
                    self.cursor = page.cursor
                    self._send((name, page))
                    if not self.readers:
                        return
                    await asyncio.sleep(0)
        except EventSourceError as error:
            self._send(error)
        except Exception:
            self._send(EventSourceError("SSE stream failed"))


class SSEEventSource:
    """Register a lazy GET stream shared by subscriptions to this endpoint."""

    def __init__(
        self,
        url: str,
        *,
        headers_env: dict[str, str] | None = None,
        read_timeout: float = 60,
        max_event_size: int = 1_048_576,
    ):
        self.config = msgspec.convert(
            {
                "url": url,
                "headers_env": headers_env or {},
                "read_timeout": read_timeout,
                "max_event_size": max_event_size,
            },
            type=SSEConfig,
        )
        self._streams: set[_Stream] = set()

    def __call__(self, subscription: Subscription, cursor: str | None):
        return self.listen(subscription.event, cursor)

    async def listen(
        self, event: str, cursor: str | None = None
    ) -> AsyncGenerator[EventPage, None]:
        """Select an SSE event by name, resuming at an optional Last-Event-ID."""
        stream = next(
            (s for s in self._streams if not s.task.done() and s.cursor == cursor),
            None,
        )
        if stream is None:
            stream = _Stream(self.config, cursor)
            self._streams.add(stream)
        reader = asyncio.Queue(maxsize=17)  # Reserve one slot for a replay error.
        stream.readers.add(reader)
        try:
            if stream.ready:
                yield EventPage((), stream.cursor)
            while True:
                message = await reader.get()
                if isinstance(message, EventSourceError):
                    raise message
                name, page = message
                if name is None or name == event:
                    yield page
                elif page.cursor != cursor:
                    yield EventPage((), page.cursor)
                cursor = page.cursor
        finally:
            stream.readers.discard(reader)
            if not stream.readers:
                self._streams.discard(stream)
                stream.task.cancel()
                await asyncio.gather(stream.task, return_exceptions=True)
