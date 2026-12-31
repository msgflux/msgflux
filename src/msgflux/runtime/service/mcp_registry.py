"""Loop-local MCP connections owned by one AgentService."""

from __future__ import annotations

import asyncio
import contextvars
import math
import re
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from msgflux.protocols.mcp.factory import create_mcp_client
from msgflux.runtime.service.records import ServiceBusyError, ServiceConflictError

if TYPE_CHECKING:
    from msgflux.protocols.mcp import MCPClient, MCPTool
    from msgflux.runtime.service.store import SQLiteServiceStore


@dataclass(frozen=True, slots=True)
class MCPBinding:
    client: MCPClient
    tools: tuple[MCPTool, ...]


@dataclass(slots=True)
class _Entry:
    task: asyncio.Task[MCPBinding]
    users: int = 0


async def _open(config: dict) -> MCPBinding:
    client = create_mcp_client(config)
    try:
        await client.connect()
        return MCPBinding(client, tuple(await client.list_tools()))
    except BaseException:
        await client.disconnect()
        raise


async def _close(entry: _Entry) -> None:
    task = entry.task
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    if not task.cancelled() and task.exception() is None:
        await task.result().client.disconnect()


def _validate(config: dict) -> None:
    name = config.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]{0,127}", name):
        raise ValueError("Invalid MCP server name")
    startup = config.setdefault("startup", "lazy")
    scope = config.setdefault("scope", "service")
    if startup not in ("lazy", "eager", "disabled"):
        raise ValueError("Invalid MCP startup mode")
    if scope not in ("service", "workspace", "thread"):
        raise ValueError("Invalid MCP scope")
    if scope != "service" and startup == "eager":
        raise ValueError("Eager startup requires service scope")
    timeout = config.get("timeout", 30)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Invalid MCP timeout")
    transport = config.setdefault("transport", "stdio")
    field = {"stdio": "command", "http": "base_url"}.get(transport)
    if not field or not isinstance(config.get(field), str) or not config[field].strip():
        raise ValueError("Expected stdio command or HTTP base_url")
    if "auth" in config:
        raise ValueError("Managed servers require serializable headers")


class MCPRegistry:
    """Keep service connections warm and release scoped clients on last use."""

    def __init__(self, *, store: SQLiteServiceStore | None = None):
        self._store = store
        self._configs: dict[str, dict] = {}
        self._entries: dict[tuple[str, str | None], _Entry] = {}
        self._failed: set[str] = set()
        self._closing: set[asyncio.Task] = set()
        self._closed = False
        if store is not None:
            for config in store._mcp_servers():
                _validate(config)
                self._configs[config["name"]] = config

    def _require_open(self):
        if self._closed:
            raise RuntimeError("MCP registry closed")

    async def start(self) -> None:
        self._require_open()
        # Keep administration available when a persisted server is offline.
        # lease() records failures so operators can inspect and reconnect.
        await asyncio.gather(
            *(
                self.connect(name)
                for name, config in self._configs.items()
                if config["startup"] == "eager"
            ),
            return_exceptions=True,
        )

    async def add(self, config: dict) -> None:
        self._require_open()
        config = deepcopy(config)
        _validate(config)
        name = config["name"]
        if name in self._configs:
            raise ServiceConflictError("MCP server already exists")
        if self._store is not None:
            self._store._add_mcp_server(config)
        self._configs[name] = config
        if config["startup"] == "eager":
            await self.connect(name)

    def list(self) -> list[dict]:
        states = {}
        for (name, _), entry in self._entries.items():
            if not entry.task.done():
                states.setdefault(name, ("connecting", 0))
            elif not entry.task.cancelled() and not entry.task.exception():
                states[name] = ("connected", len(entry.task.result().tools))
        result = []
        for name, config in self._configs.items():
            status = "failed" if name in self._failed else "disconnected"
            if config["startup"] == "disabled":
                status = "disabled"
            status, count = states.get(name, (status, 0))
            result.append(
                {
                    "name": name,
                    "scope": config["scope"],
                    "startup": config["startup"],
                    "transport": config["transport"],
                    "status": status,
                    "tool_count": count,
                }
            )
        return result

    @asynccontextmanager
    async def lease(
        self,
        name: str,
        *,
        workspace_id: str | None = None,
        thread_id: str | None = None,
    ):
        self._require_open()
        config = self._configs[name]
        if config["startup"] == "disabled":
            raise ServiceConflictError("MCP server disabled")
        scope = config["scope"]
        identity = {"service": None, "workspace": workspace_id, "thread": thread_id}[
            scope
        ]
        if scope != "service" and not identity:
            raise ValueError(f"MCP server requires {scope} identity")
        key = (name, identity)
        entry = self._entries.get(key)
        if entry is None:
            # No await between lookup and publication. A cancelled waiter
            # cannot cancel discovery for another thread sharing the task.
            entry = _Entry(
                asyncio.create_task(_open(config), context=contextvars.Context())
            )
            self._entries[key] = entry
        entry.users += 1
        try:
            try:
                binding = await asyncio.shield(entry.task)
            except Exception:
                self._failed.add(name)
                raise
            self._failed.discard(name)
            yield binding
        finally:
            entry.users -= 1
            if (
                not entry.users
                and self._entries.get(key) is entry
                and (
                    identity is not None
                    or not entry.task.done()
                    or entry.task.cancelled()
                    or entry.task.exception() is not None
                )
            ):
                del self._entries[key]
                await self._retire(entry)

    async def _retire(self, entry):
        task = asyncio.create_task(_close(entry))
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
        await asyncio.shield(task)

    async def connect(self, name: str) -> None:
        async with self.lease(name):
            pass

    def _detach(self, name):
        self._require_open()
        if name not in self._configs:
            raise KeyError(name)
        if any(key[0] == name and entry.users for key, entry in self._entries.items()):
            raise ServiceBusyError("MCP server in use")
        self._failed.discard(name)
        return self._entries.pop((name, None), None)

    async def disconnect(self, name: str) -> None:
        entry = self._detach(name)
        if entry:
            await self._retire(entry)

    async def remove(self, name: str) -> None:
        entry = self._detach(name)
        try:
            if self._store is not None:
                self._store._remove_mcp_server(name)
            del self._configs[name]
        finally:
            if entry:
                await self._retire(entry)

    async def aclose(self) -> None:
        self._closed = True
        entries, self._entries = self._entries, {}
        results = await asyncio.gather(
            *self._closing,
            *(_close(entry) for entry in entries.values()),
            return_exceptions=True,
        )
        errors = [error for error in results if isinstance(error, Exception)]
        if errors:
            raise ExceptionGroup("MCP shutdown failed", errors)
