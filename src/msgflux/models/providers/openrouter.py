from typing import Any, Dict, Mapping

import msgspec

from msgflux.chat_messages import ChatMessages
from msgflux.core.dotdict import dotdict
from msgflux.models.chat_capabilities import ChatAPIModeCapabilities
from msgflux.models.chat_extensions import ChatRequestContext, ChatSpeedExtension
from msgflux.models.decision.api import (
    DecisionAPIAdapter,
    PreparedDecisionRequest,
    decode_answer_map,
    normalize_questions,
)
from msgflux.models.decision.base import DecisionHTTPModel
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
        answers = decode_answer_map(payload.get("answers"), questions)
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
