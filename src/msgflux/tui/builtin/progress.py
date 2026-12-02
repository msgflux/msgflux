"""Present the built-in user progress tool as a transcript message."""

from msgflux.tools.builtin.send_user_message import (
    SEND_USER_MESSAGE_ACK,
    SendUserMessageTool,
)
from msgflux.tui.activity import ToolFailure, ToolMessage


def present_progress(outcome):
    if outcome.error is not None:
        return None
    if outcome.result != SEND_USER_MESSAGE_ACK:
        return ToolFailure(str(outcome.result)) if outcome.result is not None else None
    if isinstance(outcome.arguments, dict):
        message = outcome.arguments.get("message")
        if isinstance(message, str) and message.strip():
            return ToolMessage(message)
    return None


def setup(mfx):
    mfx.register_tool_presenter(
        SendUserMessageTool.name, present_progress, show_pending=False
    )
