"""MCP type definitions."""

from typing import Any, Dict, List, Optional

import msgspec


class MCPResource(msgspec.Struct):
    """Represents an MCP resource."""

    uri: str
    name: str
    description: Optional[str] = None
    mimeType: Optional[str] = None
    annotations: Optional[Dict[str, Any]] = None


class MCPTool(msgspec.Struct):
    """Represents an MCP tool."""

    name: str
    description: str
    inputSchema: Dict[str, Any]
    outputSchema: Optional[Dict[str, Any]] = None
    annotations: Optional[Dict[str, Any]] = None
    title: Optional[str] = None
    icons: Optional[List[Dict[str, Any]]] = None


class MCPPrompt(msgspec.Struct):
    """Represents an MCP prompt."""

    name: str
    description: str
    arguments: Optional[List[Dict[str, Any]]] = None


class MCPContent(msgspec.Struct):
    """Represents MCP content block."""

    type: str
    text: Optional[str] = None
    data: Optional[str] = None
    mimeType: Optional[str] = None
    uri: Optional[str] = None
    resource: Optional[Dict[str, Any]] = None
    annotations: Optional[Dict[str, Any]] = None
    raw: Optional[Dict[str, Any]] = None


class MCPToolResult(msgspec.Struct):
    """Result from tool execution."""

    content: List[MCPContent]
    isError: bool = False
    structuredContent: Any = None
    resultType: str = "complete"
    inputRequests: Optional[Dict[str, Any]] = None
    requestState: Any = None
