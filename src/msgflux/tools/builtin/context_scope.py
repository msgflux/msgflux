"""Built-in tools for opening and closing nested conversation scopes."""

from __future__ import annotations

from typing import Any

from msgflux.tools.config import tool_config


@tool_config(tool_kind="context_scope")
def open_context_scope(
    name: str,
    summary: str = "",
) -> dict[str, Any]:
    """Open a nested context branch and continue execution inside it."""
    return {
        "type": "context_scope_transition",
        "action": "open",
        "name": name or None,
        "summary": summary or None,
    }


@tool_config(tool_kind="context_scope")
def close_context_scope(
    name: str = "",
    summary: str = "",
) -> dict[str, Any]:
    """Return to the parent and discard the active branch transcript.

    Include the findings the parent needs in ``summary``.
    """
    return {
        "type": "context_scope_transition",
        "action": "close",
        "name": name or None,
        "summary": summary or None,
    }


__all__ = ["close_context_scope", "open_context_scope"]
