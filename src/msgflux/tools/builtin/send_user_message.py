"""Send user-visible progress updates."""

from msgflux.runtime.events import _is_capturing_events

SEND_USER_MESSAGE_ACK = "Message sent to user. Continue the task."


class SendUserMessageTool:
    """Send progress to the user while the task continues.

    Args:
        message: Brief user-visible update; omit private reasoning.
    """

    name = "send_user_message"
    display_name = "Send User Message"
    annotations = {"message": str, "return": str}

    def __call__(self, message: str) -> str:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("`message` must contain non-empty user-visible text")
        if not _is_capturing_events():
            raise RuntimeError("send_user_message requires an active event stream")
        return SEND_USER_MESSAGE_ACK


__all__ = ["SendUserMessageTool"]
