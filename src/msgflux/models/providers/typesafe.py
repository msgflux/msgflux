"""TypeSafe System One provider (Jev)."""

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

_IMAGE_FORMATS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/jpg": "jpg",
}


def _parse_data_url(url: Any) -> tuple[str, str]:
    if not isinstance(url, str) or not url.startswith("data:") or ";base64," not in url:
        raise ValueError(
            "TypeSafe images must be inline base64 data URLs "
            "(data:image/png;base64,... or data:image/jpeg;base64,...); "
            "fetch remote URLs and pass image bytes instead"
        )
    header, data = url.split(";base64,", 1)
    mime = header[5:].strip().lower()
    if mime not in _IMAGE_FORMATS:
        raise ValueError(
            f"TypeSafe reads PNG or JPEG images only, given {mime or 'unknown'!r}"
        )
    if not data:
        raise ValueError("TypeSafe image data URL has no base64 bytes")
    return mime, data


def _extract_assets(value: Any, assets: dict[str, Any]) -> Any:
    """Replace canonical image parts with TypeSafe asset references."""
    if isinstance(value, Mapping):
        part_type = value.get("type")
        if part_type in {"image_url", "input_image"}:
            image = value.get("image_url")
            url = image.get("url") if isinstance(image, Mapping) else image
            if url is None and part_type == "input_image":
                url = value.get("image_url")
            mime, data = _parse_data_url(url)
            reference = f"<image-{len(assets) + 1}>"
            assets[reference] = {
                "type": "image",
                "format": _IMAGE_FORMATS[mime],
                "data_base64": data,
            }
            return reference
        if part_type in {"input_audio", "video_url", "file"}:
            raise ValueError(
                f"TypeSafe does not accept {part_type!r} media parts; "
                "it reads text, structured state, and PNG/JPEG images"
            )
        return {key: _extract_assets(item, assets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_extract_assets(item, assets) for item in value]
    return value


class TypeSafeDecisionAPI(DecisionAPIAdapter):
    """TypeSafe ``POST /v1/systemone`` wire protocol."""

    name = "typesafe_systemone"
    endpoint = "/v1/systemone"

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
        assets: dict[str, Any] = {}
        state_payload = _extract_assets(state, assets)
        body: dict[str, Any] = {
            "model": owner.model_id,
            "state": state_payload,
            "questions": {
                name: question.to_dict() for name, question in normalized.items()
            },
        }
        if assets:
            body["assets"] = assets
        headers = dict(extra_headers or {})
        if assets or any(
            question.question_type == "box" for question in normalized.values()
        ):
            headers.setdefault("TypeSafe-Danger-Zone-Images", "true")
        params = dict(body)
        if extra_body:
            params["extra_body"] = dict(extra_body)
        if headers:
            params["extra_headers"] = headers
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
            raise ValueError("TypeSafe response must be a JSON object")
        answers = decode_answer_map(payload.get("answers"), questions)
        return dotdict(
            {
                "answers": answers,
                "model": payload.get("model") or owner.model_id,
                "usage": payload.get("usage"),
            }
        )


class _BaseTypeSafe(ProviderEnvBase):
    """Configurations for TypeSafe AI models."""

    provider: str = "typesafe"
    display_name: str = "TypeSafe"
    api_key_env: str = "TYPESAFE_API_KEY"
    base_url_env: str = "TYPESAFE_BASE_URL"
    base_url: str = "https://api.typesafe.ai"


@register_model
class TypeSafeDecision(_BaseTypeSafe, DecisionHTTPModel):
    """TypeSafe System One decision models (Jev).

    ``POST /v1/systemone`` on ``https://api.typesafe.ai``. Supports ``noul``,
    ``choice``, ``score``, and ``box`` questions. Images travel as ``assets``
    referenced by placeholder strings and require the
    ``TypeSafe-Danger-Zone-Images: true`` header, which is added automatically.
    """

    api_adapter = TypeSafeDecisionAPI()


__all__ = ["TypeSafeDecision"]
