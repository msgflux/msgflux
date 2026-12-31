"""ToolLibrary extension for service-managed MCP server references."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from threading import RLock
from typing import Any, Iterable

from msgflux.nn.extensions.tool_library import ToolLibraryExtension
from msgflux.protocols.mcp import filter_tools
from msgflux.runtime.mcp_refs import (
    MCPRegistryContext,
    MCPServerRef,
    get_mcp_registry_context,
    make_borrowed_client,
)


def _project_bound_tools(tools, bindings):
    """Project only the affected schemas, leaving registry metadata shared."""
    if not bindings:
        return tools
    missing = bindings.keys() - {tool.name for tool in tools}
    if missing:
        raise ValueError(f"MCP bind targets unavailable tools: {sorted(missing)}")
    projected = []
    for tool in tools:
        bound = bindings.get(tool.name)
        if not bound:
            projected.append(tool)
            continue
        schema = dict(tool.inputSchema)
        properties = schema.get("properties", {})
        unknown = bound.keys() - properties.keys()
        if unknown:
            raise ValueError(
                f"Unknown bound arguments for {tool.name}: {sorted(unknown)}"
            )
        schema["properties"] = {
            key: value for key, value in properties.items() if key not in bound
        }
        if "required" in schema:
            schema["required"] = [key for key in schema["required"] if key not in bound]
        projected.append(replace(tool, inputSchema=schema))
    return projected


class ManagedMCPServersExtension(ToolLibraryExtension):
    """Borrow registry-managed MCP clients and add per-agent tool wrappers."""

    def __init__(self, refs: Iterable[MCPServerRef]) -> None:
        super().__init__("mcp_servers_refs")
        self.refs = tuple(refs)
        names: set[str] = set()
        for ref in self.refs:
            if not isinstance(ref, MCPServerRef):
                raise TypeError("Managed MCP refs must be MCPServerRef instances")
            if ref.name in names:
                raise ValueError(f"Duplicate managed MCP server reference {ref.name!r}")
            names.add(ref.name)
        self._context: MCPRegistryContext | None = None
        self._leases: list[tuple[str, Any, Any]] = []
        self._tool_names: list[str] = []
        self._namespaces: list[str] = []
        self._bound = False
        self._removed = False
        self._lock = RLock()

    @property
    def has_refs(self) -> bool:
        return bool(self.refs)

    @property
    def bound(self) -> bool:
        return self._bound

    def on_register(self, _library) -> None:
        context = get_mcp_registry_context()
        if context is None:
            raise RuntimeError(
                "MCPServerRef requires an AgentService MCP registry context; "
                "construct the Agent inside AgentService or use a plain MCP config"
            )
        self._context = context

    async def bind(  # noqa: C901
        self,
        *,
        context: MCPRegistryContext | None = None,
        workspace_id: str | None = None,
    ) -> None:
        with self._lock:
            if self._removed:
                raise RuntimeError("The managed MCP extension has been removed")
            if self._bound:
                return
            context = context or self._context or get_mcp_registry_context()
            if context is None:
                raise RuntimeError(
                    "MCPServerRef requires an AgentService MCP registry context"
                )
            if context.registry is None:
                raise RuntimeError(
                    "MCPServerRef requires an AgentService with an MCP registry"
                )
            if workspace_id is None:
                workspace_id = context.workspace_id
            if context.workspace_id is None and workspace_id is not None:
                context.workspace_id = workspace_id
            thread_id = context.thread_id
            registry = context.registry
            library = self.library

        loop = asyncio.get_running_loop()
        added_names: list[str] = []
        added_namespaces: list[str] = []
        acquired: list[tuple[str, Any, Any]] = []
        try:
            for ref in self.refs:
                tool_configs = ref.tool_config
                bindings = {
                    name: dict(config.pop("bind"))
                    for name, config in tool_configs.items()
                    if "bind" in config
                }
                lease = getattr(registry, "tool_lease", registry.lease)(
                    ref.name,
                    workspace_id=workspace_id,
                    thread_id=thread_id,
                )
                binding = await lease.__aenter__()
                proxy, handle = make_borrowed_client(binding, lease, loop, bindings)
                acquired.append((ref.name, proxy, handle))
                all_tools = tuple(getattr(binding, "tools", ()) or ())
                filtered = filter_tools(
                    list(all_tools),
                    list(ref.include_tools) if ref.include_tools is not None else None,
                    list(ref.exclude_tools) if ref.exclude_tools is not None else None,
                )
                filtered = _project_bound_tools(filtered, bindings)
                names: list[str] = []
                try:
                    for tool_info in filtered:
                        names.append(
                            library.add(
                                library.create_mcp_tool(
                                    name=tool_info.name,
                                    mcp_client=proxy,
                                    mcp_tool_info=tool_info,
                                    namespace=ref.name,
                                    config=tool_configs.get(tool_info.name, {}),
                                )
                            )
                        )
                    library.mcp_clients[ref.name] = {
                        "client": proxy,
                        "tools": filtered,
                        "tool_config": tool_configs,
                        "borrowed": True,
                    }
                    added_names.extend(names)
                    added_namespaces.append(ref.name)
                except BaseException:
                    for tool_name in reversed(names):
                        try:
                            library.remove(tool_name)
                        except ValueError:
                            pass
                    await handle.release()
                    acquired.pop()
                    raise
        except BaseException as bind_error:
            for tool_name in reversed(added_names):
                try:
                    library.remove(tool_name)
                except ValueError:
                    pass
            for namespace in reversed(added_namespaces):
                entry = library.mcp_clients.get(namespace)
                if entry is not None and entry.get("borrowed"):
                    library.mcp_clients.pop(namespace, None)
            for _name, _proxy, handle in reversed(acquired):
                try:
                    await handle.release()
                except Exception as cleanup_error:
                    bind_error.add_note(
                        "Managed MCP lease cleanup after bind failure also failed: "
                        f"{cleanup_error!s}"
                    )
            raise
        with self._lock:
            self._leases = acquired
            self._tool_names = added_names
            self._namespaces = added_namespaces
            self._bound = True

    async def arelease(self) -> None:
        """Release every borrowed lease without disconnecting shared clients."""
        with self._lock:
            leases = tuple(reversed(self._leases))
            self._leases = []
        errors: list[Exception] = []
        failed: list[tuple[str, Any, Any]] = []
        for entry in leases:
            try:
                await entry[2].release()
            except Exception as error:
                errors.append(error)
                failed.append(entry)
        if failed:
            with self._lock:
                self._leases.extend(reversed(failed))
        if errors:
            if len(errors) == 1:
                raise errors[0]
            raise ExceptionGroup("Managed MCP lease release failed", errors)

    aclose = arelease

    def _remove_tools(self, library) -> None:
        with self._lock:
            tool_names = tuple(reversed(self._tool_names))
            self._tool_names = []
            namespaces = tuple(reversed(self._namespaces))
            self._namespaces = []
        for tool_name in tool_names:
            try:
                library.remove(tool_name)
            except ValueError:
                pass
        for namespace in namespaces:
            entry = library.mcp_clients.get(namespace)
            if entry is not None and entry.get("borrowed"):
                library.mcp_clients.pop(namespace, None)

    async def aon_remove(self, library) -> None:
        self._removed = True
        self._remove_tools(library)
        await self.arelease()

    def on_remove(self, library) -> None:
        self._removed = True
        self._remove_tools(library)
        self._release_sync()

    def on_clear(self, _library) -> None:
        with self._lock:
            self._tool_names = []
            self._namespaces = []
        self._release_sync()

    def _release_sync(self) -> None:
        with self._lock:
            leases = tuple(reversed(self._leases))
            self._leases = []
        errors: list[Exception] = []
        failed: list[tuple[str, Any, Any]] = []
        for entry in leases:
            try:
                entry[2].release_from_sync()
            except Exception as error:
                errors.append(error)
                failed.append(entry)
        if failed:
            with self._lock:
                self._leases.extend(reversed(failed))
        if errors:
            raise (
                errors[0]
                if len(errors) == 1
                else ExceptionGroup("Managed MCP lease release failed", errors)
            )
