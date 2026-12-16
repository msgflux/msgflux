"""Cloudflare Workers AI System One (Clef) provider."""

from __future__ import annotations

from collections.abc import Mapping
from os import getenv
from typing import Any, Optional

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

_AUDIO_MIME_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
    "aac": "audio/aac",
    "aiff": "audio/aiff",
    "aif": "audio/aiff",
    "flac": "audio/flac",
    "ogg": "audio/ogg",
    "opus": "audio/opus",
    "webm": "audio/webm",
}


def _extract_media(  # noqa: C901
    value: Any, media: dict[str, list[str]]
) -> tuple[Any, bool]:
    """Strip canonical media parts from state into Clef media arrays."""
    if isinstance(value, Mapping):
        part_type = value.get("type")
        if part_type in {"image_url", "input_image"}:
            image = value.get("image_url")
            url = image.get("url") if isinstance(image, Mapping) else image
            if url is None:
                url = value.get("image_url")
            if not isinstance(url, str) or not url.lower().startswith("data:image/"):
                raise ValueError(
                    "Cloudflare decision models accept embedded base64 image "
                    "data URLs only; remote URLs are not fetched"
                )
            media["images"].append(url)
            return None, True
        if part_type == "input_audio":
            audio = value.get("input_audio")
            if not isinstance(audio, Mapping):
                raise ValueError("Cloudflare audio part requires `input_audio`")
            data = audio.get("data")
            if not isinstance(data, str):
                raise ValueError("Cloudflare audio part requires base64 `data`")
            if data.startswith("data:"):
                media["audio"].append(data)
            else:
                audio_format = str(audio.get("format") or "wav").lower().lstrip(".")
                mime = _AUDIO_MIME_TYPES.get(audio_format)
                if mime is None:
                    raise ValueError(
                        f"Unsupported Cloudflare audio format: {audio_format!r}"
                    )
                media["audio"].append(f"data:{mime};base64,{data}")
            return None, True
        if part_type == "video_url":
            video = value.get("video_url")
            url = video.get("url") if isinstance(video, Mapping) else video
            if not isinstance(url, str) or not url.lower().startswith("data:video/"):
                raise ValueError(
                    "Cloudflare decision models accept embedded base64 video "
                    "data URLs only; remote URLs are not fetched"
                )
            media["videos"].append(url)
            return None, True
        if part_type == "file":
            raise ValueError("Cloudflare decision models do not accept file parts")
        rebuilt = {}
        for key, item in value.items():
            converted, removed = _extract_media(item, media)
            if not removed:
                rebuilt[key] = converted
        return rebuilt, False
    if isinstance(value, (list, tuple)):
        rebuilt_list = []
        for item in value:
            converted, removed = _extract_media(item, media)
            if not removed:
                rebuilt_list.append(converted)
        return rebuilt_list, False
    return value, False


class CloudflareDecisionAPI(DecisionAPIAdapter):
    """Cloudflare Workers AI decision models wire protocol."""

    name = "cloudflare_workers_ai"
    endpoint = ""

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
        if len(normalized) > 64:
            raise ValueError("Cloudflare decision models accept at most 64 questions")
        for name, question in normalized.items():
            if question.question_type not in {"noul", "choice", "score"}:
                raise ValueError(
                    "Cloudflare decision models support noul, choice, and score "
                    f"questions; question {name!r} uses {question.question_type!r}"
                )
        media: dict[str, list[str]] = {"images": [], "audio": [], "videos": []}
        state_payload, root_removed = _extract_media(state, media)
        if root_removed or state_payload is None:
            state_payload = ""
        body: dict[str, Any] = {
            "model": owner.model_id.rsplit("/", 1)[-1],
        }
        if media["images"]:
            body["images"] = media["images"]
        if media["audio"]:
            body["audio"] = media["audio"]
        if media["videos"]:
            body["videos"] = media["videos"]
        body["state"] = state_payload
        body["questions"] = {
            name: question.to_dict() for name, question in normalized.items()
        }
        if extra_body:
            body["extra_body"] = dict(extra_body)
        if extra_headers:
            body["extra_headers"] = {str(k): str(v) for k, v in extra_headers.items()}
        account_id = getattr(owner, "account_id", None)
        endpoint = f"/accounts/{account_id}/ai/run/{owner.model_id.lstrip('/')}"
        return PreparedDecisionRequest(
            api=self.name,
            endpoint=endpoint,
            params=body,
        )

    def decode_response(
        self,
        owner: Any,
        payload: Any,
        *,
        questions: Mapping[str, Any],
    ) -> dotdict:
        if not isinstance(payload, Mapping):
            raise ValueError("Cloudflare decision response must be a JSON object")
        if "result" in payload and "answers" not in payload:
            payload = payload["result"]
            if not isinstance(payload, Mapping):
                raise ValueError("Cloudflare decision response result is invalid")
        answers = decode_answer_map(payload.get("answers"), questions)
        return dotdict(
            {
                "answers": answers,
                "model": payload.get("model") or owner.model_id,
                "usage": payload.get("usage"),
            }
        )


class _BaseCloudflare(ProviderEnvBase):
    """Configurations for Cloudflare Workers AI models."""

    provider: str = "cloudflare"
    display_name: str = "Cloudflare Workers AI"
    api_key_env: str = "CLOUDFLARE_API_TOKEN"
    base_url_env: str = "CLOUDFLARE_BASE_URL"
    base_url: str = "https://api.cloudflare.com/client/v4"

    def _get_api_key(self):
        token = getenv(self.api_key_env) or getenv("CLOUDFLARE_API_KEY")
        if not token:
            raise ValueError(
                "The Cloudflare API token is not available. "
                "Please set `CLOUDFLARE_API_TOKEN` (or `CLOUDFLARE_API_KEY`)."
            )
        return token


@register_model
class CloudflareDecision(_BaseCloudflare, DecisionHTTPModel):
    """Cloudflare Workers AI decision models (Clef family).

    ``POST /accounts/{account_id}/ai/run/{model}``. Serves
    ``@cf/cloudflare/clef-2``, ``@cf/cloudflare/clef``,
    ``@cf/cloudflare/clef-flash``, and ``@cf/cloudflare/clef-omni`` (also
    text, images, audio, and video media arrays). The account ID is read from
    the ``account_id`` argument or ``CLOUDFLARE_ACCOUNT_ID``. The Bearer token
    comes from ``CLOUDFLARE_API_TOKEN`` or ``CLOUDFLARE_API_KEY``.
    """

    api_adapter = CloudflareDecisionAPI()

    def __init__(
        self,
        model_id: str,
        *,
        account_id: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs: Any,
    ):
        self.account_id = account_id or getenv("CLOUDFLARE_ACCOUNT_ID")
        if not self.account_id:
            raise ValueError(
                "The Cloudflare account ID is not available. Pass `account_id` "
                "or set `CLOUDFLARE_ACCOUNT_ID`"
            )
        super().__init__(model_id, base_url=base_url, **kwargs)


__all__ = ["CloudflareDecision"]
