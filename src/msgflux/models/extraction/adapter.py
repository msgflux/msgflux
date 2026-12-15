"""Decision-style adapter from compiled Agent inputs to extraction requests."""

from __future__ import annotations

from typing import Any

import msgspec

from msgflux.models.decision.adapter import (
    build_output_from_answers,
    build_state_from_agent_inputs,
)
from msgflux.models.extraction.primitives import field_from_annotation


def fields_from_generation_schema(
    generation_schema: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[str, ...]]]:
    """Extract typed extraction fields and output paths from an output struct.

    Python annotations map to field types (``str`` -> text, ``int``/``float``
    -> number, ``date``/``time``/``datetime``/``timedelta``, ``bool``,
    ``list[T]``, ``Literal[...]``, and ``Annotated[T, spec]``). Each field
    description becomes the field's ``instructions``.
    """
    if not (
        isinstance(generation_schema, type)
        and issubclass(generation_schema, msgspec.Struct)
    ):
        raise TypeError(
            "Extraction models require a `generation_schema` msgspec.Struct "
            "derived from a signature with extraction output fields"
        )
    fields: dict[str, dict[str, Any]] = {}
    paths: dict[str, tuple[str, ...]] = {}

    def visit(struct_type: type, prefix: tuple[str, ...]) -> None:
        for field in msgspec.structs.fields(struct_type):
            try:
                payload = field_from_annotation(field.type, name=field.name)
            except (TypeError, ValueError) as error:
                raise type(error)(
                    f"Extraction output field {field.name!r}: {error}"
                ) from error
            if field.name in fields:
                raise ValueError(
                    f"Duplicate extraction field name {field.name!r} across "
                    "nested output structs"
                )
            fields[field.name] = payload
            paths[field.name] = (*prefix, field.name)

    visit(generation_schema, ())
    if not fields:
        raise ValueError(
            "Extraction output schema does not declare any extraction field"
        )
    return fields, paths


def build_extraction_request(
    *,
    messages: Any,
    system_prompt: str | None,
    generation_schema: Any,
    provider: str | None = None,
) -> tuple[Any, dict[str, dict[str, Any]], dict[str, tuple[str, ...]]]:
    fields, paths = fields_from_generation_schema(generation_schema)
    state = build_state_from_agent_inputs(
        messages=messages,
        system_prompt=system_prompt,
        provider=provider,
    )
    return state, fields, paths


__all__ = [
    "build_extraction_request",
    "build_output_from_answers",
    "fields_from_generation_schema",
]
