# ruff: noqa: A002
"""Canonical extraction field specs, answers, and annotation helpers.

Extraction models are the extraction branch of the System One class. They map
named, typed ``fields`` to typed answers extracted from a shared ``state``
(text, images, or PDFs): spans, numbers, dates, lists, distributions
(``estimate``), and forecasts.

Field specs can be expressed with ordinary Python types (``str``, ``int``,
``float``, ``bool``, ``date``, ``time``, ``datetime``, ``timedelta``,
``list[str]``, ``Literal[...]``) or with the spec classes in this module for
constraints and distribution fields.
"""

from __future__ import annotations

import copy
import json
import math
import re
import types
from collections.abc import Sequence as ABCSequence
from datetime import date, datetime, time, timedelta
from typing import (
    Annotated,
    Any,
    ClassVar,
    Literal,
    Mapping,
    Sequence,
    Union,
    get_args,
    get_origin,
)

import msgspec

FIELD_TYPES = {
    "text",
    "number",
    "compute",
    "date",
    "time",
    "datetime",
    "duration",
    "boolean",
    "enum",
    "object",
    "list",
    "estimate",
    "forecast",
}

SCALAR_LIST_ITEMS = {"text", "number", "date"}
DURATION_UNITS = {
    "seconds",
    "minutes",
    "hours",
    "days",
    "weeks",
    "months",
    "years",
}
FORECAST_INTERVALS = {
    "step",
    "minute",
    "hour",
    "day",
    "week",
    "month",
    "quarter",
    "year",
}
_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]{0,63}$")

_JSON_TYPES = (str, int, float, bool, type(None), list, dict)


def _validate_instructions(instructions: Any) -> str | None:
    if instructions is None:
        return None
    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("Extraction field `instructions` must be a non-empty string")
    return instructions


def _normalize_value(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite number")
        return value
    if isinstance(value, (list, tuple)):
        return [_normalize_value(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_value(item, f"{path}.{key}")
            for key, item in value.items()
        }
    raise TypeError(f"{path} must be JSON-serializable, given {type(value).__name__}")


class ExtractionField:
    """Base class for extraction field specifications."""

    field_type: ClassVar[str] = ""

    def __init__(self, instructions: str | None = None, **options: Any):
        self.instructions = _validate_instructions(instructions)
        self.options = {
            key: _normalize_value(value, key)
            for key, value in options.items()
            if value is not None
        }
        self._validate()

    def _validate(self) -> None:
        pass

    def _copy_with_instructions(self, instructions: str | None) -> ExtractionField:
        clone = copy.copy(self)
        clone.instructions = instructions
        clone.options = dict(self.options)
        return clone

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"type": self.field_type}
        if self.instructions is not None:
            payload["instructions"] = self.instructions
        payload.update(self.options)
        return payload

    def __repr__(self) -> str:
        parts = []
        if self.instructions is not None:
            parts.append(repr(self.instructions))
        parts.extend(f"{key}={value!r}" for key, value in self.options.items())
        return f"{type(self).__name__}({', '.join(parts)})"

    def __eq__(self, other: object) -> bool:
        return (
            type(other) is type(self)
            and other.instructions == self.instructions
            and other.options == self.options
        )

    def __hash__(self) -> int:
        return hash(
            (
                type(self),
                self.instructions,
                json.dumps(self.options, sort_keys=True, default=str),
            )
        )


class Text(ExtractionField):
    """A text span read from the state."""

    field_type = "text"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        min_length: int | None = None,
        max_length: int | None = None,
        pattern: str | None = None,
        enum: Sequence[Any] | None = None,
        nullable: bool | None = None,
        unit: str | None = None,
        knowledge: bool | None = None,
        null_threshold: float | None = None,
    ):
        super().__init__(
            instructions,
            minLength=min_length,
            maxLength=max_length,
            pattern=pattern,
            enum=list(enum) if enum is not None else None,
            nullable=nullable,
            unit=unit,
            knowledge=knowledge,
            null_threshold=null_threshold,
        )


class Number(ExtractionField):
    """A number read or computed from the state."""

    field_type = "number"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        integer: bool | None = None,
        decimals: int | None = None,
        unit: str | None = None,
        minimum: float | None = None,
        maximum: float | None = None,
        exclusive_minimum: float | None = None,
        exclusive_maximum: float | None = None,
        enum: Sequence[Any] | None = None,
        nullable: bool | None = None,
        source_only: bool | None = None,
        knowledge: bool | None = None,
        null_threshold: float | None = None,
    ):
        if decimals is not None and not 0 <= decimals <= 6:
            raise ValueError("`decimals` must be between 0 and 6")
        super().__init__(
            instructions,
            integer=integer,
            decimals=decimals,
            unit=unit,
            minimum=minimum,
            maximum=maximum,
            exclusiveMinimum=exclusive_minimum,
            exclusiveMaximum=exclusive_maximum,
            enum=list(enum) if enum is not None else None,
            nullable=nullable,
            source_only=source_only,
            knowledge=knowledge,
            null_threshold=null_threshold,
        )


class Compute(Number):
    """A number derived from facts in the state."""

    field_type = "compute"


class Date(ExtractionField):
    """An ISO date read or computed from the state."""

    field_type = "date"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        unit: str | None = None,
        nullable: bool | None = None,
        source_only: bool | None = None,
        null_threshold: float | None = None,
    ):
        super().__init__(
            instructions,
            unit=unit,
            nullable=nullable,
            source_only=source_only,
            null_threshold=null_threshold,
        )


class Time(ExtractionField):
    """An ISO time of day."""

    field_type = "time"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        unit: str | None = None,
        nullable: bool | None = None,
        source_only: bool | None = None,
        null_threshold: float | None = None,
    ):
        super().__init__(
            instructions,
            unit=unit,
            nullable=nullable,
            source_only=source_only,
            null_threshold=null_threshold,
        )


class DateTime(ExtractionField):
    """An ISO date and time."""

    field_type = "datetime"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        unit: str | None = None,
        nullable: bool | None = None,
        source_only: bool | None = None,
        null_threshold: float | None = None,
    ):
        super().__init__(
            instructions,
            unit=unit,
            nullable=nullable,
            source_only=source_only,
            null_threshold=null_threshold,
        )


class Duration(ExtractionField):
    """A length of time in a chosen unit."""

    field_type = "duration"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        unit: str | None = None,
        integer: bool | None = None,
        decimals: int | None = None,
        nullable: bool | None = None,
        null_threshold: float | None = None,
    ):
        if unit is not None and unit not in DURATION_UNITS:
            raise ValueError(f"Duration `unit` must be one of {sorted(DURATION_UNITS)}")
        if decimals is not None and not 0 <= decimals <= 6:
            raise ValueError("`decimals` must be between 0 and 6")
        super().__init__(
            instructions,
            unit=unit,
            integer=integer,
            decimals=decimals,
            nullable=nullable,
            null_threshold=null_threshold,
        )


class Boolean(ExtractionField):
    """A boolean value constrained to true or false."""

    field_type = "boolean"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        nullable: bool | None = None,
        null_threshold: float | None = None,
    ):
        super().__init__(
            instructions,
            nullable=nullable,
            null_threshold=null_threshold,
        )


class Enum(ExtractionField):
    """One value from a fixed set."""

    field_type = "enum"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        values: Sequence[Any] | None = None,
        nullable: bool | None = None,
        null_threshold: float | None = None,
    ):
        if not values:
            raise ValueError("Enum fields require a non-empty `values` sequence")
        super().__init__(
            instructions,
            enum=list(values),
            nullable=nullable,
            null_threshold=null_threshold,
        )


def _property_specs(properties: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(properties, Mapping) or not properties:
        raise ValueError("Object fields require a non-empty `properties` mapping")
    normalized: dict[str, Any] = {}
    for name, spec in properties.items():
        if not isinstance(name, str) or not _FIELD_NAME_RE.match(name):
            raise ValueError(f"Invalid object property name: {name!r}")
        payload = normalize_field_payload(spec, name=name)
        if payload["type"] not in {"text", "number", "boolean", "enum"}:
            raise ValueError(
                "Object properties may only be `text`, `number`, `boolean`, or "
                f"`enum`; property {name!r} uses {payload['type']!r}"
            )
        normalized[name] = payload
    return normalized


class Object(ExtractionField):
    """A structured object with typed properties."""

    field_type = "object"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        properties: Mapping[str, Any] | None = None,
        nullable: bool | None = None,
        null_threshold: float | None = None,
    ):
        if properties is None:
            raise ValueError("Object fields require `properties`")
        super().__init__(
            instructions,
            properties=_property_specs(properties),
            nullable=nullable,
            null_threshold=null_threshold,
        )


def _normalize_list_items(items: Any) -> Any:
    if isinstance(items, str):
        if items not in SCALAR_LIST_ITEMS:
            raise ValueError(
                f"List `items` must be one of {sorted(SCALAR_LIST_ITEMS)} or "
                "an Object spec"
            )
        return items
    if isinstance(items, type):
        if items is str:
            return "text"
        if items in (int, float):
            return "number"
        if items is date:
            return "date"
    if isinstance(items, Object):
        return {"type": "object", "properties": items.options["properties"]}
    if isinstance(items, Mapping) and items.get("type") == "object":
        return {
            "type": "object",
            "properties": _property_specs(items.get("properties", {})),
        }
    raise ValueError(
        "List `items` must be 'text', 'number', 'date', str, int, float, "
        "date, or an Object spec"
    )


class List(ExtractionField):
    """A list of text, number, or date items."""

    field_type = "list"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        items: Any = None,
        unit: str | None = None,
        integer: bool | None = None,
        decimals: int | None = None,
        max_items: int | None = None,
        enum: Sequence[Any] | None = None,
        nullable: bool | None = None,
        null_threshold: float | None = None,
    ):
        if items is None:
            raise ValueError("List fields require `items`")
        if decimals is not None and not 0 <= decimals <= 6:
            raise ValueError("`decimals` must be between 0 and 6")
        super().__init__(
            instructions,
            items=_normalize_list_items(items),
            unit=unit,
            integer=integer,
            decimals=decimals,
            max_items=max_items,
            enum=list(enum) if enum is not None else None,
            nullable=nullable,
            null_threshold=null_threshold,
        )


class Estimate(ExtractionField):
    """A distribution over a bounded quantity."""

    field_type = "estimate"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        min: float | str | None = None,
        max: float | str | None = None,
        step: float | str | None = None,
        scale: str | None = None,
        unit: str | None = None,
        null_threshold: float | None = None,
    ):
        if min is None or max is None:
            raise ValueError("Estimate fields require `min` and `max`")
        if scale is not None and scale not in {"linear", "log"}:
            raise ValueError("`scale` must be `linear` or `log`")
        super().__init__(
            instructions,
            min=min,
            max=max,
            step=step,
            scale=scale,
            unit=unit,
            null_threshold=null_threshold,
        )


class Forecast(ExtractionField):
    """Per-step forecasts over a bounded quantity."""

    field_type = "forecast"

    def __init__(
        self,
        instructions: str | None = None,
        *,
        min: float | str | None = None,
        max: float | str | None = None,
        horizon: int | None = None,
        interval: str | None = None,
        step: float | str | None = None,
        scale: str | None = None,
        unit: str | None = None,
        null_threshold: float | None = None,
    ):
        if min is None or max is None:
            raise ValueError("Forecast fields require `min` and `max`")
        if horizon is None or not 1 <= horizon <= 64:
            raise ValueError("Forecast `horizon` must be between 1 and 64")
        if interval not in FORECAST_INTERVALS:
            raise ValueError(
                f"Forecast `interval` must be one of {sorted(FORECAST_INTERVALS)}"
            )
        if scale is not None and scale not in {"linear", "log"}:
            raise ValueError("`scale` must be `linear` or `log`")
        super().__init__(
            instructions,
            min=min,
            max=max,
            horizon=horizon,
            interval=interval,
            step=step,
            scale=scale,
            unit=unit,
            null_threshold=null_threshold,
        )


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------


class ExtractionAnswer(msgspec.Struct, frozen=True):
    """One typed extraction answer with confidence, span, and distribution data."""

    type: str
    value: Any = None
    guess: Any = None
    confidence: float | None = None
    p_null: float | None = None
    span: list[int] | None = None
    spans: list[list[int] | None] | None = None
    confidences: list[float | None] | None = None
    source: str | None = None
    spell_confidence: float | None = None
    unit: str | None = None
    mean: Any = None
    median: Any = None
    p10: Any = None
    p90: Any = None
    p_below: float | None = None
    p_above: float | None = None
    quantiles: list[Any] | None = None
    steps: list[Any] | None = None
    valid: bool | None = None
    complete: bool | None = None
    printed_value: str | None = None
    failure_reason: str | None = None
    tokens: int | None = None
    raw: dict[str, Any] | None = None

    @property
    def is_null(self) -> bool:
        return self.value is None


_ANSWER_TYPE_MAP = {
    "extract_text": "text",
    "extract_number": "number",
    "extract_date": "date",
    "extract_time": "time",
    "extract_datetime": "datetime",
    "extract_duration": "duration",
    "extract_estimate": "estimate",
    "extract_forecast": "forecast",
    "multi_extract_text": "list",
    "multi_extract_number": "list",
    "multi_extract_date": "list",
}

_ANSWER_KNOWN_FIELDS = {
    "type",
    "value",
    "guess",
    "confidence",
    "p_null",
    "span",
    "spans",
    "confidences",
    "source",
    "spell_confidence",
    "unit",
    "mean",
    "median",
    "p10",
    "p90",
    "p_below",
    "p_above",
    "quantiles",
    "steps",
    "valid",
    "complete",
    "printed_value",
    "failure_reason",
    "tokens",
}


def answer_from_payload(payload: Mapping[str, Any]) -> ExtractionAnswer:
    """Decode a Clairic/OpenRouter extraction answer into a canonical answer."""
    if not isinstance(payload, Mapping):
        raise ValueError("Extraction answer must be a mapping")
    raw = dict(payload)
    raw_type = raw.get("type")
    if not isinstance(raw_type, str):
        raise ValueError("Extraction answer is missing a string `type`")
    normalized_type = _ANSWER_TYPE_MAP.get(raw_type, raw_type)
    kwargs = {
        key: raw[key] for key in _ANSWER_KNOWN_FIELDS if key in raw and key != "type"
    }
    return ExtractionAnswer(
        type=normalized_type,
        raw=raw,
        **kwargs,
    )


def normalize_field_payload(  # noqa: C901
    spec: Any,
    *,
    instructions: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Normalize one field spec (type, Annotated, spec object, or raw dict)."""
    description = instructions
    if get_origin(spec) is Annotated:
        args = get_args(spec)
        spec = args[0]
        for meta in args[1:]:
            if isinstance(meta, ExtractionField):
                spec = meta
            else:
                text = getattr(meta, "description", None)
                if isinstance(text, str) and text.strip() and description is None:
                    description = text
        return normalize_field_payload(spec, instructions=description, name=name)

    if isinstance(spec, ExtractionField):
        if description is not None:
            spec = spec._copy_with_instructions(description)
        payload = spec.to_dict()
        return payload

    if isinstance(spec, Mapping):
        if "type" not in spec:
            raise ValueError("Extraction field mapping requires a `type` key")
        payload = {
            str(key): _normalize_value(value, str(key)) for key, value in spec.items()
        }
        if payload["type"] not in FIELD_TYPES:
            raise ValueError(f"Unknown extraction field type: {payload['type']!r}")
        if description is not None and "instructions" not in payload:
            payload["instructions"] = description
        if payload["type"] == "object" and "properties" in payload:
            payload["properties"] = _property_specs(payload["properties"])
        if payload["type"] == "list" and "items" in payload:
            payload["items"] = _normalize_list_items(payload["items"])
        return payload

    base = spec
    origin = get_origin(base)
    args = get_args(base)
    if origin in (Union, types.UnionType):
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) == 1:
            return normalize_field_payload(
                non_none[0], instructions=description, name=name
            )
    if origin is Literal:
        payload = {"type": "enum", "enum": list(args)}
        if description is not None:
            payload["instructions"] = description
        return payload
    if origin in (list, ABCSequence, Sequence):
        element = args[0] if args else str
        items = _normalize_list_items(element)
        payload = {"type": "list", "items": items}
        if description is not None:
            payload["instructions"] = description
        return payload
    if base is str:
        payload = {"type": "text"}
    elif base is bool:
        payload = {"type": "boolean"}
    elif base is int:
        payload = {"type": "number", "integer": True}
    elif base is float:
        payload = {"type": "number"}
    elif base is datetime:
        payload = {"type": "datetime"}
    elif base is date:
        payload = {"type": "date"}
    elif base is time:
        payload = {"type": "time"}
    elif base is timedelta:
        payload = {"type": "duration"}
    else:
        raise TypeError(
            "Unsupported extraction field type "
            f"{getattr(base, '__name__', base)!r}"
            + (f" for field {name!r}" if name else "")
            + ". Use str, int, float, bool, date, time, datetime, timedelta, "
            "list[T], Literal[...], or an extraction field spec."
        )
    if description is not None:
        payload["instructions"] = description
    return payload


def normalize_fields(fields: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize and validate a mapping of field name to field spec."""
    if not isinstance(fields, Mapping) or not fields:
        raise ValueError("Extraction requires a non-empty `fields` mapping")
    normalized: dict[str, dict[str, Any]] = {}
    for name, spec in fields.items():
        if not isinstance(name, str) or not _FIELD_NAME_RE.match(name):
            raise ValueError(
                "Extraction field names must match "
                f"{_FIELD_NAME_RE.pattern!r}, given {name!r}"
            )
        normalized[name] = normalize_field_payload(spec, name=name)
    return normalized


def field_from_annotation(
    annotation: Any,
    *,
    instructions: str | None = None,
    name: str | None = None,
) -> dict[str, Any]:
    """Build a field payload from a signature output annotation."""
    return normalize_field_payload(annotation, instructions=instructions, name=name)


__all__ = [
    "Boolean",
    "Compute",
    "Date",
    "DateTime",
    "Duration",
    "Enum",
    "Estimate",
    "ExtractionAnswer",
    "ExtractionField",
    "Forecast",
    "List",
    "Number",
    "Object",
    "Text",
    "Time",
    "answer_from_payload",
    "field_from_annotation",
    "normalize_field_payload",
    "normalize_fields",
]
