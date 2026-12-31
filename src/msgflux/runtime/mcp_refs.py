"""Managed MCP server references and loop-safe borrowed clients.

Agent code depends only on this lightweight module. The service registry owns
real MCP clients and connections; agents borrow a lease for the duration of a
session and release it through the ring-safe wrapper below.
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

from msgflux.runtime._loop import _await_on_loop


def _tool_names(value: Sequence[str] | None, field: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise TypeError(f"`{field}` must be a sequence of tool names, not a string")
    names = tuple(value)
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"`{field}` entries must be non-empty strings")
    return names


class MCPServerRef:
    """Reference a service-managed MCP server from an Agent.

    ``name`` is the registry server name and becomes the tool namespace. The
    optional filters and tool configuration apply only to this Agent; the
    underlying client and discovered catalog are shared by the registry.
    """

    __slots__ = ("_exclude_tools", "_include_tools", "_name", "_tool_config")

    def __init__(
        self,
        name: str,
        *,
        include_tools: Sequence[str] | None = None,
        exclude_tools: Sequence[str] | None = None,
        tool_config: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("MCPServerRef name must be a non-empty string")
        if name != name.strip():
            raise ValueError("MCPServerRef name must not have surrounding whitespace")
        include = _tool_names(include_tools, "include_tools")
        exclude = _tool_names(exclude_tools, "exclude_tools")
        if tool_config is not None:
            if not isinstance(tool_config, Mapping):
                raise TypeError("`tool_config` must be a mapping or None")
            normalized_config: dict[str, dict[str, Any]] = {}
            for tool_name, config in tool_config.items():
                if not isinstance(tool_name, str) or not tool_name.strip():
                    raise ValueError("`tool_config` keys must be non-empty strings")
                if not isinstance(config, Mapping):
                    raise TypeError(f"`tool_config[{tool_name!r}]` must be a mapping")
                normalized_config[tool_name] = dict(config)
            tool_config = normalized_config
        else:
            tool_config = {}
        self._name = name
        self._include_tools = include
        self._exclude_tools = exclude
        self._tool_config = tool_config

    @property
    def name(self) -> str:
        return self._name

    @property
    def include_tools(self) -> tuple[str, ...] | None:
        return self._include_tools

    @property
    def exclude_tools(self) -> tuple[str, ...] | None:
        return self._exclude_tools

    @property
    def tool_config(self) -> dict[str, dict[str, Any]]:
        return {name: dict(config) for name, config in self._tool_config.items()}

    def to_config(self) -> dict[str, Any]:
        """Return a plain config view without mutating the reference."""
        config: dict[str, Any] = {"name": self._name}
        if self._include_tools is not None:
            config["include_tools"] = list(self._include_tools)
        if self._exclude_tools is not None:
            config["exclude_tools"] = list(self._exclude_tools)
        if self._tool_config:
            config["tool_config"] = self.tool_config
        return config

    def __repr__(self) -> str:
        return (
            f"MCPServerRef({self._name!r}, "
            f"include_tools={self._include_tools!r}, "
            f"exclude_tools={self._exclude_tools!r})"
        )


@dataclass
class MCPRegistryContext:
    """Identity and registry made available while a service session is built."""

    registry: Any
    thread_id: str | None = None
    workspace_id: str | None = None


_CURRENT_MCP_REGISTRY: contextvars.ContextVar[MCPRegistryContext | None] = (
    contextvars.ContextVar("msgflux_mcp_registry_context", default=None)
)


@contextmanager
def mcp_registry_context(
    registry: Any,
    *,
    thread_id: str | None = None,
    workspace_id: str | None = None,
) -> Iterator[MCPRegistryContext]:
    """Expose the service MCP registry to Agent construction in this scope."""
    context = MCPRegistryContext(
        registry=registry, thread_id=thread_id, workspace_id=workspace_id
    )
    token = _CURRENT_MCP_REGISTRY.set(context)
    try:
        yield context
    finally:
        _CURRENT_MCP_REGISTRY.reset(token)


def get_mcp_registry_context() -> MCPRegistryContext | None:
    return _CURRENT_MCP_REGISTRY.get()


class _LeaseHandle:
    """Own one registry lease and release it on its registry event loop."""

    def __init__(self, lease: Any, loop: asyncio.AbstractEventLoop) -> None:
        self._lease = lease
        self._loop = loop
        self._lock = asyncio.Lock()
        self._released = False

    async def release(self) -> None:
        async def release_on_loop() -> None:
            async with self._lock:
                if self._released:
                    return
                lease = self._lease
                if lease is None:
                    self._released = True
                    return
                await lease.__aexit__(None, None, None)
                self._lease = None
                self._released = True

        await _await_on_loop(self._loop, release_on_loop)

    def release_from_sync(self, timeout: float = 30.0) -> None:
        """Release from a synchronous hook without deadlocking the service loop."""
        if self._loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            self._loop.create_task(self.release())
            return
        future = asyncio.run_coroutine_threadsafe(self.release(), self._loop)
        try:
            future.result(timeout=timeout)
        except BaseException:
            future.cancel()
            raise


class BorrowedMCPClient:
    """Proxy calls to a shared MCP client on the registry event loop."""

    def __init__(
        self,
        client: Any,
        loop: asyncio.AbstractEventLoop,
        handle: _LeaseHandle,
        bindings: dict | None = None,
        acquire=None,
    ) -> None:
        self._client = client
        self._loop = loop
        self._handle = handle
        self._bindings = bindings or {}
        self._acquire = acquire

    @property
    def target_loop(self) -> asyncio.AbstractEventLoop:
        return self._loop

    async def _invoke(self, method: str, *args: Any, **kwargs: Any) -> Any:
        if self._loop.is_closed():
            raise RuntimeError("The MCP registry event loop is closed")

        async def call() -> Any:
            if self._acquire is not None:
                if self._handle._released:
                    raise RuntimeError("MCP session lease released")
                async with self._acquire() as client:
                    return await getattr(client, method)(*args, **kwargs)
            return await getattr(self._client, method)(*args, **kwargs)

        return await _await_on_loop(self._loop, call)

    async def connect(self) -> None:
        """Borrowed clients never connect; the registry owns connection state."""
        return None

    async def disconnect(self) -> None:
        """Release this agent's borrow without disconnecting the shared client."""
        await self._handle.release()

    async def call_tool(
        self, name: str, arguments: Any = None, *args: Any, **kwargs: Any
    ):
        if fixed := self._bindings.get(name):
            arguments = {**(arguments or {}), **fixed}
        return await self._invoke("call_tool", name, arguments, *args, **kwargs)

    async def list_tools(self, *args: Any, **kwargs: Any):
        return await self._invoke("list_tools", *args, **kwargs)

    async def list_resources(self, *args: Any, **kwargs: Any):
        return await self._invoke("list_resources", *args, **kwargs)

    async def read_resource(self, *args: Any, **kwargs: Any):
        return await self._invoke("read_resource", *args, **kwargs)

    async def list_prompts(self, *args: Any, **kwargs: Any):
        return await self._invoke("list_prompts", *args, **kwargs)

    async def get_prompt(self, *args: Any, **kwargs: Any):
        return await self._invoke("get_prompt", *args, **kwargs)

    async def ping(self) -> bool:
        return await self._invoke("ping")


def make_borrowed_client(
    binding: Any, lease: Any, loop: Any, bindings: dict | None = None
):
    """Build the proxy/handle pair for a registry lease binding."""
    handle = _LeaseHandle(lease, loop)
    proxy = BorrowedMCPClient(
        binding.client, loop, handle, bindings, getattr(binding, "acquire", None)
    )
    return proxy, handle


def _managed_refs_extension(agent: Any) -> Any:
    library = getattr(agent, "tool_library", None)
    extensions = getattr(library, "extensions", None)
    if extensions is None:
        return None
    try:
        return extensions.get("mcp_servers_refs")
    except AttributeError:
        return None


def has_managed_mcp_refs(agent: Any) -> bool:
    extension = _managed_refs_extension(agent)
    return extension is not None and bool(getattr(extension, "has_refs", False))


async def bind_managed_mcp_servers(
    agent: Any,
    context: MCPRegistryContext | None,
    *,
    workspace_id: str | None = None,
) -> None:
    """Resolve and bind all managed MCP refs on an Agent after its factory."""
    extension = _managed_refs_extension(agent)
    if extension is None:
        return
    bind = getattr(extension, "bind", None)
    if bind is None:
        return
    await bind(context=context, workspace_id=workspace_id)


async def release_managed_mcp_servers(agent: Any) -> None:
    """Release all borrowed MCP leases owned by an Agent, idempotently."""
    extension = _managed_refs_extension(agent)
    if extension is None:
        return
    release = getattr(extension, "arelease", None)
    if release is not None:
        await release()


def wrap_session_mcp_cleanup(session: Any) -> None:  # noqa: C901
    """Ensure borrowed leases release when the service closes a session."""
    if getattr(session, "_mcp_refs_cleanup_wrapped", False):
        return
    if not has_managed_mcp_refs(getattr(session, "agent", None)):
        return
    original = getattr(session, "on_close", None)
    agent = getattr(session, "agent", None)

    async def close() -> None:
        release_error: BaseException | None = None
        try:
            await release_managed_mcp_servers(agent)
        except BaseException as error:
            release_error = error
        close_error: BaseException | None = None
        if original is not None:
            try:
                result = original()
                if inspect.isawaitable(result):
                    await result
            except BaseException as error:
                close_error = error
        if release_error is not None and close_error is not None:
            raise BaseExceptionGroup(
                "MCP lease release and session cleanup failed",
                [release_error, close_error],
            )
        if release_error is not None:
            raise release_error
        if close_error is not None:
            raise close_error

    session.on_close = close
    session._mcp_refs_cleanup_wrapped = True
