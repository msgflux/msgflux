"""Perplexity Decisions API provider."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from msgflux.core.dotdict import dotdict
from msgflux.models.decision.api import (
    DecisionAPIAdapter,
    PreparedDecisionRequest,
    decode_answer_map,
    normalize_questions,
)
from msgflux.models.decision.base import DecisionHTTPModel
from msgflux.models.provider_env import ProviderEnvBase
from msgflux.models.registry import register_model


def _validate_state_media(value: Any) -> None:
    if isinstance(value, Mapping):
        part_type = value.get("type")
        if part_type in {"image_url", "input_image"}:
            image = value.get("image_url")
            url = image.get("url") if isinstance(image, Mapping) else image
            if url is None:
                url = value.get("image_url")
            if not isinstance(url, str) or not url.startswith("data:image/"):
                raise ValueError(
                    "Perplexity Decisions accepts base64 PNG, JPEG, or WebP "
                    "image data URLs only; remote URLs are rejected"
                )
            if not url.lower().startswith(
                (
                    "data:image/png;",
                    "data:image/jpeg;",
                    "data:image/jpg;",
                    "data:image/webp;",
                )
            ):
                raise ValueError(
                    "Perplexity Decisions supports PNG, JPEG, and WebP images only"
                )
            return
        if part_type in {"input_audio", "video_url", "file"}:
            raise ValueError(
                f"Perplexity Decisions does not accept {part_type!r} media parts"
            )
        for item in value.values():
            _validate_state_media(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_state_media(item)


class PerplexityDecisionAPI(DecisionAPIAdapter):
    """Perplexity ``POST /v1/decisions`` wire protocol."""

    name = "perplexity_decisions"
    endpoint = "/v1/decisions"

    def prepare_request(
        self,
        owner: Any,
        *,
        state: Any,
        questions: Mapping[str, Any],
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> PreparedDecisionRequest:
        normalized = normalize_questions(questions)
        for name, question in normalized.items():
            if question.question_type not in {"noul", "choice", "score", "locate"}:
                raise ValueError(
                    "Perplexity Decisions supports noul, choice, score, and "
                    f"locate questions; question {name!r} uses "
                    f"{question.question_type!r}"
                )
        _validate_state_media(state)
        if any(q.question_type == "locate" for q in normalized.values()):
            if not isinstance(state, str):
                raise ValueError(
                    "Perplexity `locate` questions require a plain string state"
                )
        params: dict[str, Any] = {
            "model": owner.model_id,
            "state": state,
            "questions": {
                name: question.to_dict() for name, question in normalized.items()
            },
        }
        if extra_body:
            params["extra_body"] = dict(extra_body)
        if extra_headers:
            params["extra_headers"] = {str(k): str(v) for k, v in extra_headers.items()}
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
            raise ValueError("Perplexity Decisions response must be a JSON object")
        answers = decode_answer_map(payload.get("answers"), questions)
        result = dotdict(
            {
                "answers": answers,
                "model": payload.get("model") or owner.model_id,
                "usage": payload.get("usage"),
            }
        )
        for extra_key in ("search_results", "fetched_results"):
            value = payload.get(extra_key)
            if value is not None:
                result[extra_key] = value
        return result


class _BasePerplexity(ProviderEnvBase):
    """Configurations for Perplexity models."""

    provider: str = "perplexity"
    display_name: str = "Perplexity"
    api_key_env: str = "PERPLEXITY_API_KEY"
    base_url_env: str = "PERPLEXITY_BASE_URL"
    base_url: str = "https://api.perplexity.ai"


@register_model
class PerplexityDecision(_BasePerplexity, DecisionHTTPModel):
    """Perplexity Decisions API (``pplx-decider-*``).

    ``POST /v1/decisions``. Supports ``noul``, ``choice``, ``score``, and
    ``locate`` (text spans with character offsets), text and images in state,
    and ``extra_body={"mode": "web_grounding"}`` for web-grounded decisions.
    """

    api_adapter = PerplexityDecisionAPI()


__all__ = ["PerplexityDecision"]
