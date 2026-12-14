"""Canonical Decision primitives, answers, and annotation helpers.

Decision models (TypeSafe Jev, Cloudflare Clef, OpenAI Decisions, Gemini
Decision, Perplexity Decisions, and others exposed through OpenRouter/OpenCode)
evaluate a shared ``state`` against named, typed ``questions`` and return one
typed answer per question.

The primitives in this module are deliberately usable in two places:

1. **Envelope layer**: construct question objects directly, e.g.
   ``Noul("Is this about billing?")`` or
   ``Choice("Which team?", criteria={"billing": None, "technical": None})``.
2. **Signature layer**: use the classes as output field annotations. Bare
   ``Noul``, ``Box``, and ``Locate`` work directly. Options and rubrics are
   declared through subscription::

       Choice[("billing", "Payment issue"), ("technical", "Product bug")]
       Score["Calm", "Annoyed", "Angry"]
       Noul[(True, "blocked"), (False, "usable")]

The question instructions always come from the ``OutputField(desc=...)``
description; the declared options become the question ``criteria``.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Annotated, Any, ClassVar, Mapping, Sequence, get_args, get_origin

import msgspec

MIN_CHOICE_OPTIONS = 2
MAX_CHOICE_OPTIONS = 255
MIN_SCORE_LEVELS = 2
MAX_SCORE_LEVELS = 10


def _validate_json_value(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite JSON number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise TypeError(
        f"{path} must be JSON-serializable (string, number, boolean, null, "
        f"array, or object), given {type(value).__name__}"
    )


def _validate_description(value: Any, path: str) -> None:
    if value is None:
        return
    _validate_json_value(value, path)


def _validate_instructions(instructions: Any) -> str:
    if isinstance(instructions, (dict, list)):
        _validate_json_value(instructions, "instructions")
        normalized = json.dumps(instructions, ensure_ascii=False)
        if not normalized.strip() or normalized in ("[]", "{}"):
            raise ValueError("Decision question `instructions` must not be empty")
        return instructions  # type: ignore[return-value]
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError(
            "Decision question `instructions` must be a non-empty string, "
            "JSON object, or JSON array"
        )
    return instructions


class DecisionQuestion:
    """Base class for canonical Decision questions."""

    question_type: ClassVar[str] = ""
    _decision_criteria: ClassVar[Any] = None

    def __init__(self, instructions: Any, criteria: Any = None):
        self.instructions = _validate_instructions(instructions)
        if criteria is None:
            criteria = type(self)._decision_criteria
        self.criteria = self._normalize_criteria(criteria)
        self._validate_criteria()

    def __class_getitem__(cls, options: Any):
        raise TypeError(f"{cls.__name__} does not accept subscription parameters")

    def _normalize_criteria(self, criteria: Any) -> Any:
        return criteria

    def _validate_criteria(self) -> None:
        if self.criteria is not None:
            _validate_json_value(self.criteria, "criteria")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.question_type,
            "instructions": self.instructions,
        }
        if self.criteria is not None:
            payload["criteria"] = self.criteria
        return payload

    def __repr__(self) -> str:
        criteria = f", criteria={self.criteria!r}" if self.criteria is not None else ""
        return f"{type(self).__name__}(instructions={self.instructions!r}{criteria})"

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is type(self)
            and other.instructions == self.instructions
            and other.criteria == self.criteria
        )

    def __hash__(self) -> int:
        return hash(
            (
                type(self),
                json.dumps(self.instructions, sort_keys=True, default=str),
                json.dumps(self.criteria, sort_keys=True, default=str),
            )
        )


@lru_cache(maxsize=128)
def _configured_type(base: type, criteria_json: str):
    criteria = json.loads(criteria_json)
    if issubclass(base, Choice):
        name = f"Choice[{', '.join(repr(label) for label in criteria)}]"
    elif issubclass(base, Score):
        name = f"Score[{', '.join(repr(level) for level in criteria)}]"
    else:
        name = base.__name__
    return type(
        name,
        (base,),
        {
            "_decision_criteria": criteria,
            "__module__": __name__,
            "__qualname__": name,
        },
    )


def _criteria_cache_key(criteria: Any) -> str:
    _validate_json_value(criteria, "criteria")
    return json.dumps(criteria, ensure_ascii=False, sort_keys=True, allow_nan=False)


class Noul(DecisionQuestion):
    """A yes/no question returning the probability that the answer is yes."""

    question_type = "noul"

    def __init__(
        self,
        instructions: Any,
        criteria: Mapping[str, Any] | None = None,
    ):
        super().__init__(instructions, criteria)

    def _normalize_criteria(self, criteria: Any) -> Any:
        if criteria is None:
            return None
        if isinstance(criteria, Mapping):
            normalized = dict(criteria)
            keys = set(normalized)
            if not keys or not keys <= {"true", "false"}:
                raise ValueError(
                    "Noul `criteria` must map `true` and/or `false` to criteria "
                    "descriptions"
                )
            return normalized
        raise TypeError(
            "Noul `criteria` must be a mapping with `true` and/or `false` keys, "
            f"given {type(criteria).__name__}"
        )

    @classmethod
    def __class_getitem__(cls, options: Any):
        if isinstance(options, Mapping):
            criteria = dict(options)
        else:
            if (
                isinstance(options, tuple)
                and len(options) == 2
                and not isinstance(options[0], tuple)
            ):
                options = (options,)
            if not isinstance(options, tuple) or not options:
                raise ValueError(
                    "Declare Noul criteria as (True, description) / "
                    "(False, description) pairs"
                )
            criteria = {}
            for pair in options:
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ValueError(
                        "Declare Noul criteria as (True, description) / "
                        "(False, description) pairs"
                    )
                value, description = pair
                if type(value) is not bool:
                    raise ValueError("Noul criteria keys must be True or False")
                key = "true" if value else "false"
                if key in criteria:
                    raise ValueError(f"Duplicate Noul criteria for {key!r}")
                criteria[key] = description
        Noul._validate_criteria_mapping(criteria)
        return _configured_type(Noul, _criteria_cache_key(criteria))

    @staticmethod
    def _validate_criteria_mapping(criteria: Mapping[str, Any]) -> None:
        if not isinstance(criteria, Mapping) or not criteria:
            raise ValueError(
                "Noul `criteria` must map `true` and/or `false` to criteria "
                "descriptions"
            )
        if not set(criteria) <= {"true", "false"}:
            raise ValueError(
                "Noul `criteria` must map `true` and/or `false` to criteria "
                "descriptions"
            )
        for key, value in criteria.items():
            _validate_description(value, f"criteria.{key}")

    def _validate_criteria(self) -> None:
        if self.criteria is not None:
            self._validate_criteria_mapping(self.criteria)


def _normalize_choice_options(options: Any) -> dict[str, Any]:  # noqa: C901
    if isinstance(options, Mapping):
        criteria = dict(options)
    else:
        if (
            isinstance(options, tuple)
            and len(options) == 2
            and not isinstance(options[0], (tuple, list))
        ):
            options = (options,)
        if not isinstance(options, (tuple, list)) or not options:
            raise ValueError(
                "Declare Choice options as (value, description) pairs or a "
                "{value: description} mapping"
            )
        criteria = {}
        for option in options:
            if not isinstance(option, (tuple, list)) or len(option) != 2:
                raise ValueError(
                    "Declare Choice options as (value, description) pairs, e.g. "
                    "Choice[('billing', 'Payment issue'), ('technical', 'Bug')]"
                )
            value, description = option
            if not isinstance(value, str) or not value:
                raise ValueError("Choice option values must be non-empty strings")
            if value in criteria:
                raise ValueError(f"Duplicate Choice option {value!r}")
            criteria[value] = description
    if len(criteria) < MIN_CHOICE_OPTIONS:
        raise ValueError(
            f"Choice requires at least {MIN_CHOICE_OPTIONS} options, "
            f"given {len(criteria)}"
        )
    if len(criteria) > MAX_CHOICE_OPTIONS:
        raise ValueError(
            f"Choice accepts at most {MAX_CHOICE_OPTIONS} options, "
            f"given {len(criteria)}"
        )
    normalized = {}
    for label, description in criteria.items():
        if not isinstance(label, str) or not label:
            raise ValueError("Choice option values must be non-empty strings")
        _validate_description(description, f"criteria.{label}")
        normalized[label] = description
    return normalized


class Choice(DecisionQuestion):
    """Pick exactly one option from a fixed set, with probabilities."""

    question_type = "choice"

    def __init__(self, instructions: Any, criteria: Mapping[str, Any] | None = None):
        super().__init__(instructions, criteria)

    def _normalize_criteria(self, criteria: Any) -> Any:
        if criteria is None:
            raise ValueError(
                "Choice criteria is required: pass criteria={label: description} "
                "or declare options in a signature with "
                'Choice[("label", "description"), ...]'
            )
        return _normalize_choice_options(criteria)

    @classmethod
    def __class_getitem__(cls, options: Any):
        criteria = _normalize_choice_options(options)
        return _configured_type(Choice, _criteria_cache_key(criteria))


def _normalize_score_levels(options: Any) -> list[Any]:
    if isinstance(options, (str, bytes)) or not isinstance(options, (tuple, list)):
        raise ValueError(
            "Declare Score levels as Score['low', 'medium', 'high'] "
            "(ordered from lowest to highest)"
        )
    levels = list(options)
    if len(levels) < MIN_SCORE_LEVELS:
        raise ValueError(
            f"Score requires at least {MIN_SCORE_LEVELS} ordered levels, "
            f"given {len(levels)}"
        )
    if len(levels) > MAX_SCORE_LEVELS:
        raise ValueError(
            f"Score accepts at most {MAX_SCORE_LEVELS} ordered levels, "
            f"given {len(levels)}"
        )
    for index, level in enumerate(levels):
        if level is None:
            raise ValueError("Score level descriptions cannot be null")
        _validate_description(level, f"criteria[{index}]")
    return levels


class Score(DecisionQuestion):
    """Rate the state on an ordered rubric, with probabilities and confidence."""

    question_type = "score"

    def __init__(self, instructions: Any, criteria: Sequence[Any] | None = None):
        super().__init__(instructions, criteria)

    def _normalize_criteria(self, criteria: Any) -> Any:
        if criteria is None:
            raise ValueError(
                "Score criteria is required: pass an ordered criteria=[...] rubric "
                "or declare it in a signature with "
                'Score["low", "medium", "high"]'
            )
        return _normalize_score_levels(criteria)

    @classmethod
    def __class_getitem__(cls, options: Any):
        criteria = _normalize_score_levels(options)
        return _configured_type(Score, _criteria_cache_key(criteria))


class Box(DecisionQuestion):
    """Locate an object in an image, returning normalized bounding-box edges."""

    question_type = "box"

    def __init__(self, instructions: Any):
        super().__init__(instructions, None)

    def _validate_criteria(self) -> None:
        if self.criteria is not None:
            raise ValueError("Box questions do not accept criteria")


class Locate(DecisionQuestion):
    """Find matching text spans in the state (Perplexity Decisions)."""

    question_type = "locate"

    def __init__(self, instructions: Any):
        super().__init__(instructions, None)

    def _validate_criteria(self) -> None:
        if self.criteria is not None:
            raise ValueError("Locate questions do not accept criteria")


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


class NoulAnswer(msgspec.Struct, frozen=True):
    """Probability that a Noul statement is true, from 0 to 1."""

    noul: float
    confidence: float | None = None

    @property
    def type(self) -> str:
        return "noul"

    @property
    def probability(self) -> float:
        return self.noul

    @property
    def value(self) -> bool:
        """Default thresholded answer (``p >= 0.5``)."""
        return self.noul >= 0.5

    def at(self, threshold: float = 0.5) -> bool:
        """Threshold the probability with a custom cutoff."""
        if not 0 <= threshold <= 1:
            raise ValueError("`threshold` must be between 0 and 1")
        return self.noul >= threshold


class ChoiceAnswer(msgspec.Struct, frozen=True):
    """Selected option with per-option probabilities and confidence."""

    choice: Any
    probabilities: dict[str, float] | None = None
    confidence: float | None = None

    @property
    def type(self) -> str:
        return "choice"

    @property
    def value(self) -> Any:
        return self.choice


class ScoreAnswer(msgspec.Struct, frozen=True):
    """Probability-weighted score on an ordered rubric."""

    score: float
    probabilities: dict[int, float] | None = None
    legend: dict[int, Any] | None = None
    confidence: float | None = None

    @property
    def type(self) -> str:
        return "score"

    @property
    def value(self) -> float:
        return self.score

    @property
    def level(self) -> int:
        """Discrete level index from the continuous score (round half up)."""
        level = int(self.score + 0.5)
        if self.probabilities:
            level = min(level, max(self.probabilities))
        return max(level, 0)


class BoxAnswer(msgspec.Struct, frozen=True):
    """Bounding-box edges as fractions of the image dimensions."""

    box: dict[str, float]
    confidence: float | None = None

    @property
    def type(self) -> str:
        return "box"

    @property
    def value(self) -> dict[str, float]:
        return self.box


class LocateAnswer(msgspec.Struct, frozen=True):
    """Matching text spans with character offsets and scores."""

    spans: list[dict[str, Any]]
    confidence: float | None = None

    @property
    def type(self) -> str:
        return "locate"

    @property
    def value(self) -> list[dict[str, Any]]:
        return self.spans


class RefusalAnswer(msgspec.Struct, frozen=True):
    """The provider declined to answer this question."""

    @property
    def type(self) -> str:
        return "refusal"

    @property
    def value(self) -> None:
        return None


class RawAnswer(msgspec.Struct, frozen=True):
    """Provider answer that is not part of the canonical primitive set."""

    type: str
    payload: dict[str, Any]

    @property
    def value(self) -> dict[str, Any]:
        return self.payload


DecisionAnswer = (
    NoulAnswer
    | ChoiceAnswer
    | ScoreAnswer
    | BoxAnswer
    | LocateAnswer
    | RefusalAnswer
    | RawAnswer
)

_PRIMITIVE_NAMES = {
    "Noul": Noul,
    "Choice": Choice,
    "Score": Score,
    "Box": Box,
    "Locate": Locate,
}
_PRIMITIVE_CLASSES = tuple(_PRIMITIVE_NAMES.values())
_PRIMITIVE_QUESTION_TYPES = {
    "noul": Noul,
    "choice": Choice,
    "score": Score,
    "box": Box,
    "locate": Locate,
}


def is_decision_annotation(annotation: Any) -> bool:
    """Return whether an annotation (possibly ``Annotated``) is a primitive."""
    base, _ = unwrap_annotation(annotation)
    return (
        isinstance(base, type)
        and issubclass(base, DecisionQuestion)
        and base is not DecisionQuestion
    )


def unwrap_annotation(annotation: Any) -> tuple[Any, str | None]:
    """Strip ``Annotated`` wrappers and return ``(type, description)``."""
    description = None
    while get_origin(annotation) is Annotated:
        args = get_args(annotation)
        annotation = args[0]
        for meta in args[1:]:
            value = getattr(meta, "description", None)
            if isinstance(value, str) and value.strip():
                description = value
    return annotation, description


def question_from_annotation(
    annotation: Any,
    *,
    instructions: Any = None,
    field_name: str | None = None,
) -> DecisionQuestion | None:
    """Build a Decision question from a signature output annotation."""
    base, description = unwrap_annotation(annotation)
    if not (
        isinstance(base, type)
        and issubclass(base, DecisionQuestion)
        and base is not DecisionQuestion
    ):
        return None
    question_instructions = instructions if instructions is not None else description
    if not question_instructions:
        raise ValueError(
            f"Decision output field {field_name!r} requires a description "
            "(`OutputField(desc=...)`) to use as the question instructions"
        )
    try:
        return base(question_instructions)
    except (TypeError, ValueError) as error:
        if field_name and "criteria" in str(error):
            raise ValueError(
                f"Decision output field {field_name!r} ({base.__name__}): {error}"
            ) from error
        raise


def question_from_payload(payload: Mapping[str, Any]) -> DecisionQuestion:
    """Rebuild a canonical question object from a canonical payload."""
    question_type = payload.get("type")
    question_cls = _PRIMITIVE_QUESTION_TYPES.get(question_type)
    if question_cls is None:
        raise ValueError(f"Unknown Decision question type: {question_type!r}")
    instructions = payload.get("instructions")
    if question_cls in (Box, Locate):
        return question_cls(instructions)
    return question_cls(instructions, criteria=payload.get("criteria"))


def answer_from_payload(payload: Mapping[str, Any]) -> DecisionAnswer:
    """Decode a canonical TypeSafe-style answer payload."""
    answer_type = payload.get("type")
    if answer_type == "noul":
        return NoulAnswer(
            noul=float(payload["noul"]),
            confidence=payload.get("confidence"),
        )
    if answer_type == "choice":
        return ChoiceAnswer(
            choice=payload.get("choice"),
            probabilities=payload.get("probabilities"),
            confidence=payload.get("confidence"),
        )
    if answer_type == "score":
        probabilities = payload.get("probabilities")
        legend = payload.get("legend")
        return ScoreAnswer(
            score=float(payload["score"]),
            probabilities=(
                {
                    int(key): float(value)
                    for key, value in sorted(
                        probabilities.items(), key=lambda item: int(item[0])
                    )
                }
                if isinstance(probabilities, Mapping)
                else None
            ),
            legend=(
                {
                    int(key): value
                    for key, value in sorted(
                        legend.items(), key=lambda item: int(item[0])
                    )
                }
                if isinstance(legend, Mapping)
                else None
            ),
            confidence=payload.get("confidence"),
        )
    if answer_type == "box":
        return BoxAnswer(
            box=dict(payload["box"]),
            confidence=payload.get("confidence"),
        )
    if answer_type == "locate":
        return LocateAnswer(
            spans=list(payload.get("spans") or []),
            confidence=payload.get("confidence"),
        )
    if answer_type == "refusal":
        return RefusalAnswer()
    if isinstance(answer_type, str):
        return RawAnswer(type=answer_type, payload=dict(payload))
    raise ValueError("Decision answer payload is missing a string `type`")


__all__ = [
    "Box",
    "BoxAnswer",
    "Choice",
    "ChoiceAnswer",
    "Locate",
    "LocateAnswer",
    "Noul",
    "NoulAnswer",
    "RawAnswer",
    "RefusalAnswer",
    "Score",
    "ScoreAnswer",
    "DecisionAnswer",
    "DecisionQuestion",
    "answer_from_payload",
    "is_decision_annotation",
    "question_from_annotation",
    "question_from_payload",
    "unwrap_annotation",
]
