"""Protocol boundary for extraction-model wire APIs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import msgspec

from msgflux.core.dotdict import dotdict
from msgflux.models.extraction.primitives import (
    ExtractionAnswer,
    answer_from_payload,
    normalize_fields,
)


class PreparedExtractionRequest(msgspec.Struct, frozen=True):
    """An extraction request ready to send over HTTP."""

    api: str
    endpoint: str
    params: dict[str, Any]
    method: str = "POST"

    @property
    def json(self) -> dict[str, Any]:
        body = dict(self.params)
        extra_body = body.pop("extra_body", None)
        body.pop("extra_headers", None)
        if extra_body:
            body.update(extra_body)
        return body

    @property
    def headers(self) -> dict[str, str]:
        extra_headers = self.params.get("extra_headers")
        return dict(extra_headers) if extra_headers is not None else {}

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(api={self.api!r}, "
            f"endpoint={self.endpoint!r}, method={self.method!r})"
        )


def decode_answer_map(
    raw_answers: Mapping[str, Any],
    fields: Mapping[str, Mapping[str, Any]],
) -> dotdict:
    """Decode extraction answers, validating field keys."""
    if not isinstance(raw_answers, Mapping):
        raise ValueError("Extraction response `answers` must be an object")
    missing = set(fields) - set(raw_answers)
    if missing:
        raise ValueError(
            "Extraction response is missing answers for fields: "
            f"{', '.join(sorted(missing))}"
        )
    decoded: dict[str, ExtractionAnswer] = {}
    for name in fields:
        answer = raw_answers[name]
        if not isinstance(answer, Mapping):
            raise ValueError(f"Extraction answer for {name!r} must be an object")
        decoded[name] = answer_from_payload(answer)
    return dotdict(decoded)


class ExtractionAPIAdapter:
    """Translate the shared extraction runtime to one provider wire API."""

    name: str = ""
    endpoint: str = ""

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
        raise NotImplementedError

    def decode_response(
        self,
        owner: Any,
        payload: Any,
        *,
        fields: Mapping[str, Mapping[str, Any]],
    ) -> dotdict:
        """Return canonical ``dotdict(answers=..., model=..., usage=..., ...)``."""
        raise NotImplementedError


__all__ = [
    "ExtractionAPIAdapter",
    "PreparedExtractionRequest",
    "decode_answer_map",
    "normalize_fields",
]
