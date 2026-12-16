import json
from typing import Any, Dict, Mapping

import msgspec

from msgflux.chat_messages import ChatMessages
from msgflux.core.dotdict import dotdict
from msgflux.models.chat_capabilities import ChatAPIModeCapabilities
from msgflux.models.chat_extensions import ChatRequestContext, ChatSpeedExtension
from msgflux.models.decision.api import (
    DecisionAPIAdapter,
    PreparedDecisionRequest,
    normalize_questions,
)
from msgflux.models.decision.api import (
    decode_answer_map as decode_decision_answer_map,
)
from msgflux.models.decision.base import DecisionHTTPModel
from msgflux.models.extraction.api import (
    ExtractionAPIAdapter,
    PreparedExtractionRequest,
)
from msgflux.models.extraction.api import (
    decode_answer_map as decode_extraction_answer_map,
)
from msgflux.models.extraction.base import ExtractionHTTPModel
from msgflux.models.openai_compatible import (
    OpenAICompatibleChatCompletion,
    OpenAIResponsesAPI,
)
from msgflux.models.provider_env import ProviderEnvBase
from msgflux.models.reasoning import (
    OpenRouterReasoningCodec,
    OpenRouterResponsesReasoningCodec,
)
from msgflux.models.registry import register_model
from msgflux.models.session import merge_session_headers
from msgflux.runtime.context import get_thread_id


class _BaseOpenRouter(ProviderEnvBase):
    """Configurations to use OpenRouter models."""

    provider: str = "openrouter"
    display_name: str = "OpenRouter"
    api_key_env: str = "OPENROUTER_API_KEY"
    base_url_env: str = "OPENROUTER_BASE_URL"
    base_url: str = "https://openrouter.ai/api/v1"


class OpenRouterSpeedExtension(ChatSpeedExtension):
    """Map speed preferences to OpenRouter fast mode or Nitro routing."""

    def accepts(self, owner: Any, value: Any) -> bool:
        if value == "ultrafast":
            return False
        if value == "nitro":
            return self._can_apply_nitro(owner.model_id)
        if value == "fast":
            return self._is_claude(owner.model_id) or self._can_apply_nitro(
                owner.model_id
            )
        return False

    def prepare_request(self, owner, request, context: ChatRequestContext):
        speed = owner.chat_settings.get("speed")
        if speed is None or context.operation == "token_count":
            return request
        params = dict(request.params)
        extra_body = dict(params.get("extra_body") or {})
        extra_body.pop("speed", None)
        if extra_body:
            params["extra_body"] = extra_body
        else:
            params.pop("extra_body", None)

        if speed == "fast" and self._is_claude(params.get("model", owner.model_id)):
            params["speed"] = "fast"
        else:
            params["model"] = self._with_nitro(params.get("model", owner.model_id))
        return msgspec.structs.replace(request, params=params)

    @staticmethod
    def _is_claude(model_id: str) -> bool:
        return "anthropic/claude" in model_id.lower()

    @staticmethod
    def _can_apply_nitro(model_id: str) -> bool:
        model_name = model_id.rsplit("/", maxsplit=1)[-1]
        return ":" not in model_name or model_name.endswith(":nitro")

    @staticmethod
    def _with_nitro(model_id: str) -> str:
        if model_id.endswith(":nitro"):
            return model_id
        return f"{model_id}:nitro"


@register_model
class OpenRouterChatCompletion(_BaseOpenRouter, OpenAICompatibleChatCompletion):
    """OpenRouter Chat Completion."""

    chat_extensions = (OpenRouterSpeedExtension(),)

    capabilities = OpenAICompatibleChatCompletion.capabilities.replace(
        api_modes=(
            *OpenAICompatibleChatCompletion.capabilities.api_modes,
            ChatAPIModeCapabilities(
                name="responses",
                adapter=OpenAIResponsesAPI(),
                reasoning_codec=OpenRouterResponsesReasoningCodec(),
                request_reasoning_effort=True,
            ),
        ),
        default_reasoning_codec=OpenRouterReasoningCodec(),
        reasoning_max_tokens=True,
    )

    def _build_generation_params(self, messages, *args, **kwargs):
        params = super()._build_generation_params(messages, *args, **kwargs)
        if (
            isinstance(messages, ChatMessages)
            and messages.thread_id
            and get_thread_id() is None
            and "session_id" not in (params.get("extra_body") or {})
        ):
            headers = dict(params.get("extra_headers") or {})
            headers.setdefault("x-session-id", messages.thread_id)
            params["extra_headers"] = headers
        return params

    @staticmethod
    def _with_session_headers(params: Dict[str, Any]) -> Dict[str, Any]:
        if "session_id" in (params.get("extra_body") or {}):
            return params
        return merge_session_headers(params, "x-session-id")

    def _adapt_responses_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        params = super()._adapt_responses_params(params)
        extra_body = dict(params.get("extra_body") or {})
        store = params.pop("store", None)
        if store is not None:
            provider_preferences = dict(extra_body.get("provider") or {})
            provider_preferences["zdr"] = not store
            extra_body["provider"] = provider_preferences

        reasoning_max_tokens = params.pop("reasoning_max_tokens", None)
        if reasoning_max_tokens is not None:
            if params.get("reasoning") is not None:
                raise ValueError(
                    "`reasoning_max_tokens` cannot be used together with "
                    "`reasoning_effort` for OpenRouter."
                )
            reasoning = dict(extra_body.get("reasoning") or {})
            reasoning["max_tokens"] = reasoning_max_tokens
            extra_body["reasoning"] = reasoning

        if extra_body:
            params["extra_body"] = extra_body

        params["extra_headers"] = {
            **(params.get("extra_headers") or {}),
            "HTTP-Referer": "msgflux.com",
            "X-Title": "msgflux",
        }
        return self._with_session_headers(params)

    def _adapt_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        extra_body = dict(params.get("extra_body") or {})
        plugins = []

        store = params.pop("store", None)
        if store is not None:
            provider_preferences = dict(extra_body.get("provider") or {})
            provider_preferences["zdr"] = not store
            extra_body["provider"] = provider_preferences

        if params.get("tool_choice") is None:
            if params.get("tools") is not None:
                params["tool_choice"] = "auto"
            else:
                params["tool_choice"] = "none"

        reasoning_effort = params.pop("reasoning_effort", None)
        reasoning_max_tokens = params.pop("reasoning_max_tokens", None)
        if reasoning_effort is not None and reasoning_max_tokens is not None:
            raise ValueError(
                "`reasoning_max_tokens` cannot be used together with "
                "`reasoning_effort` for OpenRouter."
            )
        if reasoning_effort is not None:
            extra_body["reasoning"] = {"effort": reasoning_effort}
        if reasoning_max_tokens is not None:
            extra_body["reasoning"] = {"max_tokens": reasoning_max_tokens}

        # For non-OpenAI models enable web-search plugin
        web_search_options = params.get("web_search_options", None)
        if web_search_options is not None and "openai" not in params["model"]:
            params.pop("web_search_options")
            web_pluging = {"id": "web"}
            web_pluging.update(web_search_options)
            plugins.append(web_pluging)

        if plugins:
            extra_body["plugins"] = plugins

        params["extra_body"] = extra_body
        params["extra_headers"] = {
            **(params.get("extra_headers") or {}),
            "HTTP-Referer": "msgflux.com",
            "X-Title": "msgflux",
        }
        return self._with_session_headers(params)


class OpenRouterDecisionAPI(DecisionAPIAdapter):
    """OpenRouter ``POST /systemone`` wire protocol (TypeSafe-compatible)."""

    name = "openrouter_systemone"
    endpoint = "/systemone"

    def prepare_request(
        self,
        owner: Any,
        *,
        state: Any,
        questions: Dict[str, Any],
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> PreparedDecisionRequest:
        normalized = normalize_questions(questions)
        for name, question in normalized.items():
            if question.question_type == "locate":
                raise ValueError(
                    "OpenRouter System One endpoints do not accept `locate` "
                    f"questions (question {name!r}); use the native "
                    "`perplexity` provider for locate"
                )
        params: Dict[str, Any] = {
            "model": owner.model_id,
            "state": state,
            "questions": {
                name: question.to_dict() for name, question in normalized.items()
            },
            "extra_headers": {
                **{str(k): str(v) for k, v in (extra_headers or {}).items()},
                "HTTP-Referer": "msgflux.com",
                "X-Title": "msgflux",
            },
        }
        if extra_body:
            params["extra_body"] = dict(extra_body)
        return PreparedDecisionRequest(
            api=self.name,
            endpoint=self.endpoint,
            params=params,
        )

    def decode_response(
        self,
        owner: Any,
        payload: Any,
        *,
        questions: Mapping[str, Any],
    ) -> dotdict:
        if not isinstance(payload, Mapping):
            raise ValueError("OpenRouter System One response must be a JSON object")
        answers = decode_decision_answer_map(payload.get("answers"), questions)
        result = dotdict(
            {
                "answers": answers,
                "model": payload.get("model") or owner.model_id,
                "usage": payload.get("usage"),
            }
        )
        provider = payload.get("provider")
        if isinstance(provider, str) and provider:
            result.provider = provider
        annotations = payload.get("annotations")
        if annotations is not None:
            result.annotations = annotations
        return result


@register_model
class OpenRouterDecision(_BaseOpenRouter, DecisionHTTPModel):
    """OpenRouter System One decision models.

    ``POST /api/v1/systemone`` with the TypeSafe-compatible request and
    response envelope. Exposes every System One / decision model OpenRouter
    routes (TypeSafe Jev, Cloudflare Clef, Perplexity Decider, Liquid D1,
    Inception Mercury Decide, OpenAI Luna Decisions, Gemini Decision 1, ...).
    """

    api_adapter = OpenRouterDecisionAPI()


def _openrouter_extraction_question(payload: Mapping[str, Any]) -> Dict[str, Any]:
    field_type = payload.get("type")
    instructions = payload.get("instructions")
    options = {
        key: value
        for key, value in payload.items()
        if key not in {"type", "instructions"}
    }
    if field_type == "list":
        items = options.pop("items", None)
        if not isinstance(items, str) or items not in {"text", "number", "date"}:
            raise ValueError(
                "OpenRouter Extractions does not support list items other "
                f"than text, number, or date; got {items!r}"
            )
        question_type = f"multi_extract_{items}"
    elif field_type in {
        "text",
        "number",
        "date",
        "time",
        "datetime",
        "duration",
        "estimate",
        "forecast",
    }:
        question_type = f"extract_{field_type}"
    else:
        raise ValueError(
            f"OpenRouter Extractions does not support {field_type!r} fields"
        )
    question: Dict[str, Any] = {"type": question_type}
    if instructions is not None:
        question["instructions"] = instructions
    if options:
        question["criteria"] = options
    return question


def _openrouter_data_url(url: str, *, kind: str) -> tuple[str, str]:
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        raise ValueError(
            f"OpenRouter extraction {kind} assets require base64 data URLs"
        )
    header, data = url.split(";base64,", 1)
    mime = header[5:].strip().lower()
    if not data:
        raise ValueError(f"OpenRouter extraction {kind} data URL has no bytes")
    return mime, data


def _openrouter_extraction_state(  # noqa: C901
    state: Any,
) -> tuple[str, dict[str, Any] | None]:
    if state is None:
        return "", None
    if isinstance(state, str):
        return state, None
    if isinstance(state, Mapping):
        return json.dumps(state, ensure_ascii=False), None
    if not isinstance(state, (list, tuple)):
        return str(state), None

    texts: list[str] = []
    assets: dict[str, Any] = {}
    for item in state:
        if isinstance(item, str):
            texts.append(item)
            continue
        if not isinstance(item, Mapping):
            texts.append(str(item))
            continue
        part_type = item.get("type")
        if part_type in {"text", "input_text"}:
            if item.get("text"):
                texts.append(str(item["text"]))
            continue
        if part_type in {"image_url", "input_image"}:
            image = item.get("image_url")
            url = image.get("url") if isinstance(image, Mapping) else image
            if url is None:
                url = item.get("image_url")
            mime, data = _openrouter_data_url(url, kind="image")
            formats = {
                "image/png": "png",
                "image/jpeg": "jpg",
                "image/jpg": "jpg",
                "image/webp": "webp",
            }
            fmt = formats.get(mime)
            if fmt is None:
                raise ValueError(
                    "OpenRouter extraction images must be PNG, JPEG, or WebP"
                )
            key = f"asset-{len(assets) + 1}"
            assets[key] = {
                "type": "image",
                "format": fmt,
                "data_base64": data,
            }
            continue
        if part_type == "file":
            file_part = item.get("file")
            if not isinstance(file_part, Mapping):
                raise ValueError("File part requires a `file` object")
            url = file_part.get("file_data") or file_part.get("url")
            mime, data = _openrouter_data_url(url, kind="document")
            if mime != "application/pdf":
                raise ValueError(
                    "OpenRouter extraction documents must be PDF data URLs"
                )
            key = f"asset-{len(assets) + 1}"
            assets[key] = {
                "type": "document",
                "format": "pdf",
                "data_base64": data,
            }
            continue
        if part_type in {"input_audio", "video_url"}:
            raise ValueError(
                "OpenRouter extraction models do not accept audio or video parts"
            )
        texts.append(json.dumps(item, ensure_ascii=False))
    if not assets:
        return "\n".join(texts), None
    if texts:
        texts.append("Assets: " + ", ".join(assets))
    return "\n".join(texts), assets


class OpenRouterExtractionAPI(ExtractionAPIAdapter):
    """OpenRouter ``POST /decisions`` value-question wire protocol."""

    name = "openrouter_extraction"
    endpoint = "/decisions"

    def prepare_request(
        self,
        owner: Any,
        *,
        state: Any,
        fields: Mapping[str, Mapping[str, Any]],
        reference_date: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> PreparedExtractionRequest:
        state_payload, assets = _openrouter_extraction_state(state)
        params: Dict[str, Any] = {
            "model": owner.model_id,
            "questions": {
                name: _openrouter_extraction_question(payload)
                for name, payload in fields.items()
            },
            "extra_headers": {
                **{str(k): str(v) for k, v in (extra_headers or {}).items()},
                "HTTP-Referer": "msgflux.com",
                "X-Title": "msgflux",
            },
        }
        if state_payload or not assets:
            params["state"] = state_payload
        if assets:
            params["assets"] = assets
        if reference_date is not None:
            params["reference_date"] = reference_date
        if extra_body:
            params["extra_body"] = dict(extra_body)
        return PreparedExtractionRequest(
            api=self.name,
            endpoint=self.endpoint,
            params=params,
        )

    def decode_response(
        self,
        owner: Any,
        payload: Any,
        *,
        fields: Mapping[str, Mapping[str, Any]],
    ) -> dotdict:
        if not isinstance(payload, Mapping):
            raise ValueError("OpenRouter extraction response must be a JSON object")
        answers = decode_extraction_answer_map(payload.get("answers"), fields)
        result = dotdict(
            {
                "answers": answers,
                "model": payload.get("model") or owner.model_id,
                "usage": payload.get("usage"),
            }
        )
        for key in ("truncated", "state_text", "provider"):
            if key in payload:
                result[key] = payload[key]
        return result


@register_model
class OpenRouterExtraction(_BaseOpenRouter, ExtractionHTTPModel):
    """OpenRouter extraction models through value questions.

    ``POST /api/v1/decisions`` with ``extract_*`` / ``multi_extract_*``
    questions. Exposes extraction models OpenRouter routes, including
    ``cloudflare/clairic``, Liquid D1, Perplexity Decider v1.3, Inception
    Mercury Decide, Schematron, and ScaleDown Extract. Text plus image/PDF
    assets are accepted; field types unsupported by OpenRouter's value
    questions raise a clear error before the request is sent.
    """

    api_adapter = OpenRouterExtractionAPI()
