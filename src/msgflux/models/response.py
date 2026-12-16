from typing import Any, Literal

from msgflux._private.response import BaseResponse, BaseStreamResponse, LMStreamEvent

__all__ = ["LMStreamEvent", "ModelResponse", "ModelStreamResponse"]


class ModelResponse(BaseResponse):
    response_type: Literal[
        "audio_embedding",
        "audio_generation",
        "audio_text_generation",
        "image_embedding",
        "image_generation",
        "image_text_generation",
        "moderation",
        "structured",
        "decision",
        "extraction",
        "tool_call",
        "transcript",
        "text_classification",
        "text_embedding",
        "text_generation",
        "text_reranked",
    ]


class ModelStreamResponse(BaseStreamResponse):
    response_type: Literal["audio_generation", "text_generation", "tool_call"]


def _stream_response_from_result(result: Any) -> ModelStreamResponse | None:
    """Find a model stream wrapped by a presentation response envelope."""
    if isinstance(result, ModelStreamResponse):
        return result
    if isinstance(result, dict):
        candidate = result.get("response")
        if isinstance(candidate, ModelStreamResponse):
            return candidate
    candidate = getattr(result, "response", None)
    return candidate if isinstance(candidate, ModelStreamResponse) else None
