"""Public service-side exports for managed MCP references."""

from msgflux.runtime.mcp_refs import (
    MCPServerRef,
    bind_managed_mcp_servers,
    get_mcp_registry_context,
    mcp_registry_context,
    release_managed_mcp_servers,
)

__all__ = [
    "MCPServerRef",
    "bind_managed_mcp_servers",
    "get_mcp_registry_context",
    "mcp_registry_context",
    "release_managed_mcp_servers",
]
