"""Opt-in tool for silent turn completion."""

from msgflux.tools.config import tool_config


@tool_config(tool_kind="end_turn")
def end_turn() -> str:
    """End the current turn without a final message when there is nothing to report."""
    return "Turn finished without a final message."
