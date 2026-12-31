"""Protocol boundary for Decision model wire APIs."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import msgspec

from msgflux.core.dotdict import dotdict
from msgflux.models.decision.primitives import (
    DecisionQuestion,
    answer_from_payload,
)

_QUESTION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class PreparedDecisionRequest(msgspec.Struct, frozen=True):
    """A Decision protocol request ready to send over HTTP."""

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


def validate_question_name(name: Any) -> str:
    if not isinstance(name, str) or not _QUESTION_NAME_RE.match(name):
        raise ValueError(
            "Decision question names must be 1 to 64 characters of letters, "
            f"digits, `_`, or `-`, given {name!r}"
        )
    return name


def normalize_questions(
    questions: Mapping[str, DecisionQuestion],
) -> dict[str, DecisionQuestion]:
    if not isinstance(questions, Mapping) or not questions:
        raise ValueError("Decision requires a non-empty `questions` mapping")
    normalized: dict[str, DecisionQuestion] = {}
    for name, question in questions.items():
        validate_question_name(name)
        if not isinstance(question, DecisionQuestion):
            raise TypeError(
                f"Question {name!r} must be a decision primitive "
                f"(Noul, Choice, Score, Box, Locate), given {type(question).__name__}"
            )
        normalized[name] = question
    return normalized


def canonical_questions(
    questions: Mapping[str, DecisionQuestion],
) -> dict[str, dict[str, Any]]:
    return {
        name: question.to_dict()
        for name, question in normalize_questions(questions).items()
    }


def decode_answer_map(
    raw_answers: Mapping[str, Any],
    questions: Mapping[str, DecisionQuestion],
) -> dotdict:
    """Decode canonical TypeSafe-style answers, validating question keys."""
    if not isinstance(raw_answers, Mapping):
        raise ValueError("Decision response `answers` must be an object")
    missing = set(questions) - set(raw_answers)
    if missing:
        raise ValueError(
            "Decision response is missing answers for questions: "
            f"{', '.join(sorted(missing))}"
        )
    return dotdict({name: answer_from_payload(raw_answers[name]) for name in questions})


class DecisionAPIAdapter:
    """Translate the shared Decision runtime to one provider wire API."""

    name: str = ""
    endpoint: str = ""

    def prepare_request(
        self,
        owner: Any,
        *,
        state: Any,
        questions: Mapping[str, DecisionQuestion],
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> PreparedDecisionRequest:
        raise NotImplementedError

    def decode_response(
        self,
        owner: Any,
        payload: Any,
        *,
        questions: Mapping[str, DecisionQuestion],
    ) -> dotdict:
        """Return canonical ``dotdict(answers=..., model=..., usage=..., ...)``."""
        raise NotImplementedError


__all__ = [
    "PreparedDecisionRequest",
    "DecisionAPIAdapter",
    "canonical_questions",
    "decode_answer_map",
    "normalize_questions",
    "validate_question_name",
]
