"""Loop-local MCP connections owned by one AgentService."""

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import math
import re
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from time import time
from typing import TYPE_CHECKING, Callable

import msgspec

from msgflux.logger import logger
from msgflux.protocols.mcp.factory import create_mcp_client
from msgflux.protocols.mcp.types import MCPTool
from msgflux.runtime.service.records import ServiceBusyError, ServiceConflictError

if TYPE_CHECKING:
    from msgflux.protocols.mcp import MCPClient
    from msgflux.runtime.service.store import SQLiteServiceStore


@dataclass(frozen=True, slots=True)
class MCPBinding:
    client: MCPClient | None
    tools: tuple[MCPTool, ...]
    fingerprint: bytes = b""
    acquire: Callable | None = None


@dataclass(slots=True)
class _Entry:
    task: asyncio.Task[MCPBinding]
    users: int = 0
    idle: asyncio.TimerHandle | None = None

    def cancel_idle(self):
        if self.idle is not None:
            self.idle.cancel()
            self.idle = None


def _cache_key(config: dict, identity: str | None) -> bytes:
    # Neither credentials nor raw workspace paths belong in the catalog key.
    return hashlib.sha256(
        msgspec.json.encode([config, identity], order="sorted")
    ).digest()


async def _open(config: dict, store, identity) -> MCPBinding:
    client = create_mcp_client(config)
    try:
        await client.connect()
        tools = tuple(await client.list_tools())
        if not config["schema_cache"] and config.get("idle_timeout") is None:
            return MCPBinding(client, tools)
        data = msgspec.json.encode(tools, order="sorted")
        if store is not None and config["schema_cache"]:
            store._save_mcp_catalog(
                config["name"],
                _cache_key(config, identity),
                data,
                time(),
                config["schema_ttl"],
            )
        return MCPBinding(client, tools, hashlib.sha256(data).digest())
    except BaseException:
        await client.disconnect()
        raise


async def _close(entry: _Entry) -> None:
    entry.cancel_idle()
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
    if type(config.setdefault("schema_cache", False)) is not bool:
        raise ValueError("Invalid MCP schema_cache")
    config.setdefault("schema_ttl", 86400)
    for field in config.keys() & {"schema_ttl", "timeout", "idle_timeout"}:
        value = config[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid MCP {field}")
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
                    "schema_cache": config["schema_cache"],
                    "schema_ttl": config["schema_ttl"],
                    "idle_timeout": config.get("idle_timeout"),
                }
            )
        return result

    def _resolve(self, name, workspace_id, thread_id):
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
        return config, identity

    @asynccontextmanager
    async def tool_lease(self, name, *, workspace_id=None, thread_id=None):
        """Borrow a catalog for the session and a live connection only on use."""
        config, identity = self._resolve(name, workspace_id, thread_id)
        scope = {"workspace_id": workspace_id, "thread_id": thread_id}
        if not config["schema_cache"] and config.get("idle_timeout") is None:
            async with self.lease(name, **scope) as live:
                yield live
            return

        # Avoid retaining the entire catalog or client in the suspended
        # generator after the Agent installs only its selected wrappers.
        yield await self._snapshot(name, identity, config, scope)

    async def _snapshot(self, name, identity, config, scope):
        cached = self._cached_tools(name, identity, config)
        if cached is None:
            async with self.lease(name, **scope) as live:
                tools, fingerprint = live.tools, live.fingerprint
        else:
            tools, fingerprint = cached
        acquire = partial(self._verified_lease, name, config, scope, fingerprint)
        return MCPBinding(None, tools, fingerprint, acquire)

    @asynccontextmanager
    async def _verified_lease(self, name, config, scope, fingerprint):
        if self._configs.get(name) is not config:
            raise ServiceConflictError("MCP server replaced; reload the session")
        async with self.lease(name, **scope) as current:
            if current.fingerprint != fingerprint:
                raise ServiceConflictError("MCP catalog changed; reload the session")
            yield current.client

    def _cached_tools(self, name, identity, config):
        entry = self._entries.get((name, identity))
        if entry is not None:
            task = entry.task
            if task.done() and not task.cancelled() and task.exception() is None:
                live = task.result()
                return live.tools, live.fingerprint
        if self._store is not None and config["schema_cache"]:
            data = self._store._mcp_catalog(name, _cache_key(config, identity), time())
            if data is not None:
                try:
                    tools = msgspec.json.decode(data, type=tuple[MCPTool, ...])
                    return tools, hashlib.sha256(data).digest()
                except msgspec.DecodeError:
                    # A corrupt or incompatible snapshot requires rediscovery.
                    pass
        return None

    @asynccontextmanager
    async def lease(
        self,
        name: str,
        *,
        workspace_id: str | None = None,
        thread_id: str | None = None,
    ):
        config, identity = self._resolve(name, workspace_id, thread_id)
        key = (name, identity)
        entry = self._entries.get(key)
        if entry is None:
            # No await between lookup and publication. A cancelled waiter
            # cannot cancel discovery for another thread sharing the task.
            entry = _Entry(
                asyncio.create_task(
                    _open(config, self._store, identity), context=contextvars.Context()
                )
            )
            self._entries[key] = entry
        entry.cancel_idle()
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
            if not entry.users and self._entries.get(key) is entry:
                await self._release_last(key, entry, config.get("idle_timeout"))

    async def _release_last(self, key, entry, timeout):
        task = entry.task
        if task.done() and not task.cancelled() and task.exception() is None:
            if timeout is not None:
                entry.idle = asyncio.get_running_loop().call_later(
                    timeout, self._expire, key, entry, context=contextvars.Context()
                )
                return
            if key[1] is None:
                return
        del self._entries[key]
        await asyncio.shield(self._retire(entry))

    def _expire(self, key, entry):
        if entry.users or self._entries.get(key) is not entry:
            return
        del self._entries[key]
        self._retire(entry).add_done_callback(self._observe_expiry)

    @staticmethod
    def _observe_expiry(task):
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.warning("MCP idle close failed: %s", type(error).__name__)

    def _retire(self, entry):
        task = asyncio.create_task(_close(entry), context=contextvars.Context())
        self._closing.add(task)
        task.add_done_callback(self._closing.discard)
        return task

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
        keys = [key for key in self._entries if key[0] == name]
        return [self._entries.pop(key) for key in keys]

    async def _retire_all(self, entries):
        if entries:
            await asyncio.shield(asyncio.gather(*(self._retire(e) for e in entries)))

    async def disconnect(self, name: str) -> None:
        await self._retire_all(self._detach(name))

    async def remove(self, name: str) -> None:
        entries = self._detach(name)
        try:
            if self._store is not None:
                self._store._remove_mcp_server(name)
            del self._configs[name]
        finally:
            await self._retire_all(entries)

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
