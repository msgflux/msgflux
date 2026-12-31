"""MCP Events push frames adapted to the same checkpoints as poll pages."""

import asyncio
from collections import deque
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Annotated

import msgspec

from msgflux.protocols.mcp.exceptions import MCPError, MCPTimeoutError
from msgflux.protocols.mcp.types import MCPEvent, MCPEventPage

if TYPE_CHECKING:
    from msgflux.protocols.mcp.client import MCPClient


class _Activation(msgspec.Struct, rename="camel"):
    heartbeat_ms: Annotated[int, msgspec.Meta(gt=0)]
    truncated: bool


class _PushBuffer:
    """Never block the shared stdio reader or silently evict a checkpoint."""

    def __init__(self):
        self.frames: deque[dict] = deque()
        self.ready = asyncio.Event()
        self.overflow = False

    def receive(self, frame: dict) -> None:
        if len(self.frames) >= 64:
            self.overflow = True
            return
        if not self.overflow:
            self.frames.append(frame)
            self.ready.set()

    async def next_frame(self, request: asyncio.Task, timeout: float) -> dict:
        if not self.frames and not request.done() and not self.overflow:
            self.ready.clear()
            async with asyncio.timeout(timeout):
                await self.ready.wait()
        if self.frames:
            return self.frames.popleft()
        if self.overflow:
            raise MCPError("MCP event stream backlog exceeded")
        if request.cancelled():
            raise MCPError("MCP event stream disconnected")
        response = request.result()
        if "error" in response:
            raise MCPError(f"Failed to stream events: {response['error']}")
        raise MCPError("MCP event stream ended")


async def push_pages(
    client: "MCPClient", params: dict
) -> AsyncGenerator[MCPEventPage, None]:
    """Expose activation, heartbeats and occurrences as ordered checkpoints."""
    buffer = _PushBuffer()
    request = asyncio.create_task(
        client._request("events/stream", params, on_notification=buffer.receive)
    )
    request.add_done_callback(lambda _: buffer.ready.set())
    timeout = getattr(client.transport, "timeout", 30.0)
    active = False
    try:
        while True:
            frame = await buffer.next_frame(request, timeout)
            method = frame["method"]
            body = frame["params"]
            cursor = msgspec.convert(body.get("cursor"), type=str | None)
            if method == "notifications/events/terminated":
                raise MCPError(f"MCP subscription terminated: {body.get('error')}")
            if method == "notifications/events/active":
                grant = msgspec.convert(body, type=_Activation)
                active = True
                timeout = grant.heartbeat_ms * 3 / 1000
                yield MCPEventPage([], grant.truncated, False, 0, cursor)
            elif not active:
                raise MCPError("Expected MCP event activation")
            elif method == "notifications/events/heartbeat":
                yield MCPEventPage([], False, False, 0, cursor)
            elif method == "notifications/events/event":
                item = msgspec.convert(body, type=MCPEvent)
                if item.name != params["name"] or not item.eventId:
                    raise MCPError("Invalid MCP event occurrence")
                yield MCPEventPage([item], False, False, 0, cursor)
            # Recoverable notifications/events/error leaves the stream open.
    except TimeoutError as error:
        raise MCPTimeoutError("MCP event stream timed out") from error
    except (KeyError, AttributeError, msgspec.ValidationError) as error:
        raise MCPError("Invalid MCP event notification") from error
    finally:
        request.cancel()
        await asyncio.gather(request, return_exceptions=True)
