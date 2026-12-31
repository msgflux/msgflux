"""MCP type definitions."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class MCPResource:
    """Represents an MCP resource."""

    uri: str
    name: str
    description: Optional[str] = None
    mimeType: Optional[str] = None
    annotations: Optional[Dict[str, Any]] = None


@dataclass
class MCPTool:
    """Represents an MCP tool."""

    name: str
    description: str
    inputSchema: Dict[str, Any]
    outputSchema: Optional[Dict[str, Any]] = None
    annotations: Optional[Dict[str, Any]] = None
    title: Optional[str] = None
    icons: Optional[List[Dict[str, Any]]] = None


@dataclass
class MCPPrompt:
    """Represents an MCP prompt."""

    name: str
    description: str
    arguments: Optional[List[Dict[str, Any]]] = None


@dataclass
class MCPContent:
    """Represents MCP content block."""

    type: str
    text: Optional[str] = None
    data: Optional[str] = None
    mimeType: Optional[str] = None
    uri: Optional[str] = None
    resource: Optional[Dict[str, Any]] = None
    annotations: Optional[Dict[str, Any]] = None
    raw: Optional[Dict[str, Any]] = None


@dataclass
class MCPToolResult:
    """Result from tool execution."""

    content: List[MCPContent]
    isError: bool = False
    structuredContent: Any = None
    resultType: str = "complete"
    inputRequests: Optional[Dict[str, Any]] = None
    requestState: Any = None


@dataclass(slots=True)
class MCPEventType:
    """An event descriptor advertised by events/list."""

    name: str
    delivery: list[str]
    inputSchema: dict[str, Any]
    payloadSchema: dict[str, Any]
    description: str | None = None
    title: str | None = None


@dataclass(slots=True)
class MCPEvent:
    """One event occurrence. Its identity is scoped to a subscription."""

    eventId: str
    name: str
    timestamp: str
    data: dict[str, Any]


@dataclass(slots=True)
class MCPEventPage:
    """Poll batch or push frame with a watermark covering all events on this page."""

    events: list[MCPEvent]
    truncated: bool
    hasMore: bool
    nextPollMs: int
    cursor: str | None = None
