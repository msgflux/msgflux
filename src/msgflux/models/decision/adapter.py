"""Decision adapter from compiled Agent inputs to decision requests.

This is the msgflux counterpart of DSPy's DecisionAdapter: it translates the
artifacts an Agent already compiles (system prompt, chat messages, and output
``generation_schema``) into a shared ``state`` plus independent typed
``questions``. Each output field description becomes one question's
instructions; the field annotation declares the primitive and its criteria.
"""

from __future__ import annotations

import types
from collections.abc import Mapping
from typing import Any, Union, get_args, get_origin

import msgspec

from msgflux.core.dotdict import dotdict
from msgflux.models.decision.primitives import (
    DecisionQuestion,
    question_from_annotation,
    unwrap_annotation,
)


def _unwrap_optional(annotation: Any) -> Any:
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _resolve_annotation(annotation: Any) -> tuple[Any, str | None]:
    base, description = unwrap_annotation(annotation)
    while True:
        base = _unwrap_optional(base)
        inner_base, inner_description = unwrap_annotation(base)
        if inner_base is base or inner_description is not None:
            return inner_base, description or inner_description
        base = inner_base


def questions_from_generation_schema(
    generation_schema: Any,
) -> tuple[dict[str, DecisionQuestion], dict[str, tuple[str, ...]]]:
    """Extract questions and their output paths from an output struct.

    Each field's description is the question ``instructions``. The annotation
    must be one of the decision primitives (``Noul``, ``Choice[...]``,
    ``Score[...]``, ``Box``, ``Locate``). Nested msgspec structs are traversed
    and reconstructed in the response under the matching field path.
    """
    if not (
        isinstance(generation_schema, type)
        and issubclass(generation_schema, msgspec.Struct)
    ):
        raise TypeError(
            "Decision models require a `generation_schema` msgspec.Struct "
            "derived from a signature with Decision output fields"
        )

    questions: dict[str, DecisionQuestion] = {}
    paths: dict[str, tuple[str, ...]] = {}

    def visit(struct_type: type, prefix: tuple[str, ...]) -> None:
        for field in msgspec.structs.fields(struct_type):
            base, description = _resolve_annotation(field.type)
            if isinstance(base, type) and issubclass(base, msgspec.Struct):
                visit(base, (*prefix, field.name))
                continue
            if not (isinstance(base, type) and issubclass(base, DecisionQuestion)):
                raise TypeError(
                    "Decision models cannot generate free-form output; "
                    f"output field {field.name!r} has type "
                    f"{getattr(base, '__name__', base)!r}. Use Noul, "
                    "Choice[(value, description), ...], Score[...], Box, or Locate."
                )
            question = question_from_annotation(
                field.type,
                instructions=description,
                field_name=field.name,
            )
            if question is None:
                raise TypeError(
                    f"Unsupported Decision output annotation for {field.name!r}"
                )
            if field.name in questions:
                raise ValueError(
                    f"Duplicate Decision question name {field.name!r} across "
                    "nested output structs"
                )
            questions[field.name] = question
            paths[field.name] = (*prefix, field.name)

    visit(generation_schema, ())
    if not questions:
        raise ValueError(
            "Decision output schema does not declare any Decision question"
        )
    return questions, paths


_MEDIA_PART_TYPES = {
    "image_url",
    "input_image",
    "image",
    "input_audio",
    "audio",
    "video_url",
    "video",
    "file",
    "document",
}
_TEXT_PART_TYPES = {"text", "input_text", "output_text", "refusal"}


def materialize_messages(  # noqa: C901
    messages: Any,
    *,
    provider: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Flatten chat messages into plain role/text messages plus media parts."""
    from msgflux.chat_messages import ChatMessages  # noqa: PLC0415

    if isinstance(messages, str):
        raw_messages: list[Any] = [{"role": "user", "content": messages}]
    elif isinstance(messages, ChatMessages):
        raw_messages = messages.to_chatml(
            provider=provider,
            api_mode="chat_completions",
        )
    elif isinstance(messages, Mapping):
        raw_messages = [dict(messages)]
    elif isinstance(messages, (list, tuple)):
        raw_messages = []
        for item in messages:
            if isinstance(item, Mapping):
                raw_messages.append(dict(item))
            elif isinstance(item, str):
                raw_messages.append({"role": "user", "content": item})
            else:
                raise TypeError(
                    "Decision messages must be mappings or strings, given "
                    f"{type(item).__name__}"
                )
    elif messages is None:
        raw_messages = []
    else:
        raise TypeError(
            "`messages` must be a string, mapping, list, or ChatMessages, given "
            f"{type(messages).__name__}"
        )

    media_parts: list[dict[str, Any]] = []
    normalized: list[dict[str, Any]] = []
    for raw in raw_messages:
        role = raw.get("role") or "user"
        content = raw.get("content")
        if isinstance(content, str) or content is None:
            normalized.append({"role": role, "content": content or ""})
            continue
        if not isinstance(content, (list, tuple)):
            normalized.append({"role": role, "content": content})
            continue
        texts: list[str] = []
        for part in content:
            if isinstance(part, str):
                texts.append(part)
                continue
            if not isinstance(part, Mapping):
                raise TypeError(
                    "Unsupported Decision message content part: "
                    f"{type(part).__name__}"
                )
            part_type = part.get("type")
            if part_type in _TEXT_PART_TYPES:
                text = part.get("text")
                if text is None:
                    text = part.get("refusal")
                if text:
                    texts.append(str(text))
                continue
            if part_type in _MEDIA_PART_TYPES:
                media_parts.append(dict(part))
                continue
            raise TypeError(
                f"Unsupported Decision message content part type {part_type!r}"
            )
        normalized.append({"role": role, "content": "\n".join(texts)})
    return normalized, media_parts


def build_state_from_agent_inputs(
    *,
    messages: Any,
    system_prompt: str | None,
    provider: str | None = None,
) -> Any:
    plain_messages, media_parts = materialize_messages(
        messages,
        provider=provider,
    )
    state: dict[str, Any] = {"messages": plain_messages}
    if isinstance(system_prompt, str) and system_prompt.strip():
        state["instructions"] = system_prompt
    if media_parts:
        return [state, *media_parts]
    return state


def build_decision_request(
    *,
    messages: Any,
    system_prompt: str | None,
    generation_schema: Any,
    provider: str | None = None,
) -> tuple[Any, dict[str, DecisionQuestion], dict[str, tuple[str, ...]]]:
    questions, paths = questions_from_generation_schema(generation_schema)
    state = build_state_from_agent_inputs(
        messages=messages,
        system_prompt=system_prompt,
        provider=provider,
    )
    return state, questions, paths


def build_output_from_answers(
    answers: Mapping[str, Any],
    paths: Mapping[str, tuple[str, ...]],
) -> dotdict:
    root: dict[str, Any] = {}
    for name, path in paths.items():
        target = root
        for key in path[:-1]:
            nested = target.get(key)
            if not isinstance(nested, dict):
                nested = {}
                target[key] = nested
            target = nested
        target[path[-1]] = answers[name]
    return dotdict(root)


__all__ = [
    "build_output_from_answers",
    "build_state_from_agent_inputs",
    "build_decision_request",
    "materialize_messages",
    "questions_from_generation_schema",
]
