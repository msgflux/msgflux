from __future__ import annotations

import warnings
from collections.abc import Mapping
from itertools import islice
from typing import TYPE_CHECKING, Any

import msgspec

from msgflux.models.chat_extensions import validate_chat_speed
from msgflux.models.compaction import ContextTokenEstimate, ModelCompaction

try:
    from msgspec_ext.json_guard import json_tree_size as _json_tree_size
except ImportError:
    _json_tree_size = None

if TYPE_CHECKING:
    from msgflux.chat_messages import ChatMessages
    from msgflux.tools.catalog import ToolCatalogView


def _tool_schema_size(catalog: ToolCatalogView | None) -> int | None:
    """Size standard tool parameters without exposing them to an encoder."""
    if catalog is None or _json_tree_size is None:
        return None
    from msgflux.tools.catalog import ToolCatalogEntry, ToolCatalogView  # noqa: PLC0415

    if type(catalog) is not ToolCatalogView:
        return None
    entries = catalog.visible_entries()
    if not all(type(entry) is ToolCatalogEntry for entry in entries):
        return None
    return _json_tree_size(
        [entry._function_schema(entry.input_schema) for entry in entries]
    )


def _context_estimate(size: int, tool_size: int | None) -> ContextTokenEstimate:
    if tool_size is not None:
        # Replace the four bytes of the JSON null placeholder.
        size += tool_size - len(b"null")
    # A conservative provider-independent estimate. Exact counters should
    # override this method rather than teaching Agent about tokenizers.
    return ContextTokenEstimate(
        input_tokens=max(1, (size + 2) // 3),
        source="heuristic",
    )


def _owned_context_size(model, messages, system_prompt, materialize):
    """Read the private history only while the native counter is on the stack."""
    from msgflux.chat_messages import ChatMessages  # noqa: PLC0415

    if (
        _json_tree_size is None
        or type(messages) is not ChatMessages
        or not messages._prefix.exclusive
        or getattr(materialize, "__func__", None)
        is not ChatMessages._native_materialize_context
        or getattr(messages._materialized_items, "__func__", None)
        is not ChatMessages._materializer
        or getattr(messages._context_view, "__func__", None)
        is not ChatMessages._native_context_view
        or messages._safe_copy is not ChatMessages._safe_copy_implementation
        or messages._is_compaction_operation is not ChatMessages._native_compaction
    ):
        return None
    envelope = _json_tree_size(
        {"system_prompt": system_prompt, "messages": [], "tools": None}
    )
    if envelope is None:
        return None
    with messages._runtime_lock:
        prefix = messages._prefix
        # Appends do not take the edit lock. Fix the boundary before checking
        # for compaction so a new operation cannot enter an unchecked suffix.
        items = messages._owned_items
        stop = len(items)
        operation = messages._latest_compaction()
        if not prefix.exclusive or len(items) != stop or messages._prefix is not prefix:
            return None
        size = _timeline_size(model, messages, prefix, items, stop, operation)
        return None if size is None else envelope - len(b"[]") + size


def _join_array_sizes(left: int, right: int) -> int:
    # Replace adjacent ][ with a comma only when both arrays have entries.
    if left == len(b"[]") or right == len(b"[]"):
        return max(left, right)
    return left + right - 1


def _timeline_size(model, messages, prefix, items, stop, operation):
    start, size = prefix.context_size
    view_size = len(b"[]")
    tail = None
    if operation is not None:
        # A provider switch can select another view at the same boundary.
        # Cache only the items after that boundary, never the selected view.
        view, boundary = messages._context_view(
            getattr(model, "provider", None), getattr(model, "api_mode", None)
        )
        if type(view) is not list:
            return None
        view_size = _json_tree_size(view)
        latest = prefix.compaction[1]
        if view_size is None or latest is None:
            return None
        if start <= latest:
            # A newer compaction replaces the previous prefix. Earlier
            # operations can still occur between the boundary and this one.
            tail = [
                items[i]
                for i in range(boundary, stop)
                if not messages._is_compaction_operation(items[i])
            ]
            size = len(b"[]")
    if start != stop:
        if tail is None:
            tail = items[start:stop] if start else items
        suffix = _json_tree_size(tail)
        if suffix is None or len(items) != stop:
            return None
        size = _join_array_sizes(size, suffix)
        prefix.context_size = stop, size
    return _join_array_sizes(view_size, size)


def validate_reasoning_effort(reasoning_effort: str | None) -> None:
    """Validate the provider-independent request-level effort value."""
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str) or not reasoning_effort.strip()
    ):
        raise TypeError("`reasoning_effort` must be a non-empty string or None")


def reasoning_effort_from_history(messages: Any) -> str | None:
    """Return the latest durable reasoning-effort update in a conversation."""
    if messages is None or isinstance(messages, (str, bytes)):
        return None
    # ChatMessages imports model codecs during initialization.
    from msgflux.chat_messages import ChatMessages  # noqa: PLC0415

    if type(messages) is ChatMessages:
        owner = messages._prefix
        items = messages._owned_items
        if owner.exclusive:
            start, previous = owner.effort
            stop = len(items)
            if start == stop:
                return previous
            effort = _latest_effort(islice(reversed(items), stop - start), previous)
            owner.effort = (stop, effort)
            return effort
        messages = items
    return _latest_effort(reversed(messages), None)


def _latest_effort(items, default):
    for item in items:
        if (
            (type(item) is dict or isinstance(item, Mapping))
            and item.get("type") == "model_configuration"
            and isinstance(item.get("reasoning_effort"), str)
        ):
            return item["reasoning_effort"]
    return default


class ChatCompletionModel:
    model_type = "chat_completion"

    _encoder: msgspec.json.Encoder = msgspec.json.Encoder()
    _decoders: dict[type, msgspec.json.Decoder] = {}

    def supports_reasoning_effort(self) -> bool:
        """Return whether request-level reasoning effort can be configured."""
        return False

    def set_speed(self, speed: str | None) -> ChatCompletionModel:
        """Set a provider-neutral request speed when supported by the client."""
        validate_chat_speed(speed)
        if speed is not None:
            provider = getattr(self, "provider", self.__class__.__name__)
            warnings.warn(
                f"Provider `{provider}` does not support `speed={speed!r}`; the "
                "setting was ignored.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def set_reasoning_effort(self, reasoning_effort: str | None) -> ChatCompletionModel:
        """Set request-level reasoning effort when supported by the client."""
        validate_reasoning_effort(reasoning_effort)
        if reasoning_effort is not None:
            provider = getattr(self, "provider", self.__class__.__name__)
            warnings.warn(
                f"Provider `{provider}` does not support request-level "
                "`reasoning_effort`; the setting was ignored.",
                UserWarning,
                stacklevel=2,
            )
        return self

    def supports_native_compaction(self) -> bool:
        """Return whether this provider/API exposes a native compact operation."""
        return False

    @property
    def context_capacity(self) -> int | None:
        """Return the known model context window, or None when unknown."""
        explicit = getattr(self, "context_length", None)
        if isinstance(explicit, int) and explicit > 0:
            return explicit
        profile = getattr(self, "profile", None)
        limits = getattr(profile, "limits", None)
        capacity = getattr(limits, "context", None)
        return capacity if isinstance(capacity, int) and capacity > 0 else None

    def count_context_tokens(
        self,
        messages: ChatMessages | list[Mapping[str, Any]],
        *,
        system_prompt: str | None = None,
        tool_catalog: ToolCatalogView | None = None,
    ) -> ContextTokenEstimate:
        """Estimate request input tokens when no exact provider counter exists."""
        payload: Any = messages
        materialize = getattr(messages, "materialize_context", None)
        tool_size = _tool_schema_size(tool_catalog)
        if tool_catalog is None or tool_size is not None:
            size = _owned_context_size(self, messages, system_prompt, materialize)
            if size is not None:
                return _context_estimate(size, tool_size)
        if callable(materialize):
            payload = materialize(
                provider=getattr(self, "provider", None),
                api_mode=getattr(self, "api_mode", None),
            )
        from msgflux.chat_messages import ChatMessages  # noqa: PLC0415

        if (
            type(payload) is ChatMessages
            and type(messages) is ChatMessages
            and getattr(materialize, "__func__", None)
            is ChatMessages.materialize_context
            and getattr(payload.to_items, "__func__", None) is ChatMessages.to_items
        ):
            # materialize_context already built a private list for this call;
            # avoid copying it a second time only for synchronous sizing.
            messages_payload = payload._owned_items
        else:
            to_items = getattr(messages, "to_items", None)
            if payload is not messages:
                to_items = getattr(payload, "to_items", None)
            messages_payload = to_items() if callable(to_items) else payload
        # Message types can force the encoder fallback even when the native
        # counter accepts every tool. Size tools independently in that case.
        payload_dict = {
            "system_prompt": system_prompt,
            "messages": messages_payload,
            "tools": tool_catalog.portable_schemas()
            if tool_size is None and tool_catalog
            else None,
        }
        size = _json_tree_size(payload_dict) if _json_tree_size is not None else None
        if size is None:
            try:
                size = len(msgspec.json.encode(payload_dict))
            except (TypeError, ValueError):
                size = len(repr((system_prompt, messages_payload)).encode())
                tool_size = None
        return _context_estimate(size, tool_size)

    async def acount_context_tokens(
        self,
        messages: ChatMessages | list[Mapping[str, Any]],
        *,
        system_prompt: str | None = None,
        tool_catalog: ToolCatalogView | None = None,
    ) -> ContextTokenEstimate:
        """Async counterpart to :meth:`count_context_tokens`."""
        return self.count_context_tokens(
            messages,
            system_prompt=system_prompt,
            tool_catalog=tool_catalog,
        )

    def compact_context(
        self,
        messages: ChatMessages | list[Mapping[str, Any]],
        *,
        system_prompt: str | None = None,
        native: bool = True,
    ) -> ModelCompaction:
        """Create a portable complete-summary view using this model."""
        _ = native
        response = self(
            messages=messages,
            system_prompt=self._compaction_system_prompt(system_prompt),
            stream=False,
        )
        return ModelCompaction(
            format="messages",
            items=[self._summary_message(response)],
            provider=getattr(self, "provider", None),
            api_mode=getattr(self, "api_mode", None),
            model_id=getattr(self, "model_id", None),
            usage=self._compaction_usage(response),
        )

    async def acompact_context(
        self,
        messages: ChatMessages | list[Mapping[str, Any]],
        *,
        system_prompt: str | None = None,
        native: bool = True,
    ) -> ModelCompaction:
        """Async portable compaction fallback."""
        _ = native
        response = await self.acall(
            messages=messages,
            system_prompt=self._compaction_system_prompt(system_prompt),
            stream=False,
        )
        return ModelCompaction(
            format="messages",
            items=[self._summary_message(response)],
            provider=getattr(self, "provider", None),
            api_mode=getattr(self, "api_mode", None),
            model_id=getattr(self, "model_id", None),
            usage=self._compaction_usage(response),
        )

    @staticmethod
    def _compaction_system_prompt(system_prompt: str | None) -> str:
        original = (
            f"\n\nOriginal agent instructions:\n{system_prompt}"
            if system_prompt
            else ""
        )
        return (
            "Create a complete, compact continuation state for the conversation. "
            "Preserve decisions, constraints, unresolved work, identifiers, tool "
            "results, and facts needed by a later model. Do not answer the latest "
            "request and do not add facts. Return only the continuation summary."
            f"{original}"
        )

    @staticmethod
    def _summary_message(response: Any) -> dict[str, str]:
        summary = getattr(response, "data", None)
        if not isinstance(summary, str) or not summary.strip():
            raise TypeError("Compaction model must return a non-empty text response")
        return {
            "role": "system",
            "content": (
                f"<conversation_summary>\n{summary.strip()}\n</conversation_summary>"
            ),
        }

    @staticmethod
    def _compaction_usage(response: Any) -> dict[str, Any] | None:
        metadata = getattr(response, "metadata", None)
        usage = getattr(metadata, "usage", None)
        if usage is None and isinstance(metadata, Mapping):
            usage = metadata.get("usage")
        return dict(usage) if isinstance(usage, Mapping) else None

    def _get_decoder(self, schema: type) -> msgspec.json.Decoder:
        """Return a cached Decoder for *schema*, creating it on first use."""
        decoder = self._decoders.get(schema)
        if decoder is None:
            decoder = msgspec.json.Decoder(schema)
            self._decoders[schema] = decoder
        return decoder

    def warmup_system_prompt(
        self,
        *,
        system_prompt: str | None,
        tool_catalog: ToolCatalogView | None = None,
    ):
        """Warm provider prompt/tool-schema caches without producing useful output."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support prompt warmup."
        )

    async def awarmup_system_prompt(
        self,
        *,
        system_prompt: str | None,
        tool_catalog: ToolCatalogView | None = None,
    ):
        """Async prompt warmup counterpart."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support prompt warmup."
        )


class BatchedChatCompletionModel:
    model_type = "batched_chat_completion"


class ModerationModel:
    model_type = "moderation"


# Classifiers


class AudioClassifierModel:
    model_type = "audio_classifier"


class ImageClassifierModel:
    model_type = "image_classifier"


class VideoClassifierModel:
    model_type = "video_classifier"


class TabularClassifierModel:
    model_type = "tabular_classifier"


class TextClassifierModel:
    model_type = "text_classifier"


class ZeroShotImageClassifierModel:
    model_type = "zero_shot_image_classifier"


class ZeroShotTextClassifierModel:
    model_type = "zero_shot_text_classifier"


# Embedders


class AudioEmbedderModel:
    model_type = "audio_embedder"


class ImageEmbedderModel:
    model_type = "image_embedder"


class TextEmbedderModel:
    model_type = "text_embedder"


# Audio Gen


class TextToSpeechModel:
    model_type = "text_to_speech"


class AudioToAudioModel:
    model_type = "audio_to_audio"


class TextToMusicModel:
    model_type = "text_to_music"


class VideoTextToAudioModel:
    model_type = "video_text_to_audio"


# Image Gen


class TextToImageModel:
    model_type = "text_to_image"


class ImageTextToImageModel:
    model_type = "image_text_to_image"


class ImageToImageModel:
    model_type = "image_to_image"


# Text Gen


class AudioTextToTextModel:
    model_type = "audio_text_to_text"


class SpeechToTextModel:
    model_type = "speech_to_text"


class ImageToTextModel:
    model_type = "image_to_text"


class OCRModel:
    model_type = "ocr"


class TextTranslationModel:
    model_type = "text_translation"


class VideoTextToTextModel:
    model_type = "video_text_to_text"


# Video Gen


class ImageTextToVideoModel:  # VideoGenModel
    model_type = "image_text_to_video"


class TextToVideoModel:  # VideoGenModel
    model_type = "text_to_video"


class VideoTextToVideoModel:  # VideoGenModel
    model_type = "video_text_to_video"


# 3D


class ImageTo3DModel:
    model_type = "image_text_to_3d"


class ImageTextTo3DModel:
    model_type = "image_text_to_3d"


class TextTo3DModel:
    model_type = "text_to_3d"


# Others


class AnyToAnyModel:
    model_type = "any_to_any"


class DepthEstimationModel:
    model_type = "depth_estimation"


class ImageSegmenterModel:
    model_type = "image_segmenter"


class MaskGenModel:
    model_type = "mask_gen"


class ObjectDetectorModel:
    model_type = "object_detector"


class VADModel:
    model_type = "vad"


class TabularRegressorModel:
    model_type = "tabular_regressor"


class TextRerankerModel:
    model_type = "text_reranker"
