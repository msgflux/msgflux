"""Bounded tool previews and model-usage summaries for the transcript."""

from dataclasses import dataclass
from itertools import islice
from json import loads
from reprlib import Repr

from msgflux.runtime.tool_results import get_tool_result_reference

_MAX_TEXT = 2000
_PREVIEW = Repr()
_PREVIEW.maxstring = 400
_PREVIEW.maxdict = 12
_PREVIEW.maxlist = 8


def _preview(value):
    text = value if isinstance(value, str) else _PREVIEW.repr(value)
    if len(text) > _MAX_TEXT:
        return text[:_MAX_TEXT] + "\n…"
    return text


def result_preview(value):
    try:
        reference = get_tool_result_reference(value)
    except ValueError:
        reference = None
    if reference is None:
        return _preview(value)
    preview = value.get("preview")
    if preview is None:
        preview = value.get("results")
    if preview is None:
        return f"Stored result: {reference.result_id}"
    return f"{_preview(preview)}\nStored result: {reference.result_id}"


def format_arguments(arguments):
    if isinstance(arguments, str) and len(arguments) <= _MAX_TEXT:
        try:
            arguments = loads(arguments)
        except (ValueError, RecursionError):
            pass
    if isinstance(arguments, dict):
        parts = [
            f"{key}={_PREVIEW.repr(value)}"
            for key, value in islice(arguments.items(), _PREVIEW.maxdict)
        ]
        if len(arguments) > _PREVIEW.maxdict:
            parts.append("…")
        arguments = ", ".join(parts)
    return _preview(arguments) if arguments else ""


@dataclass(eq=False)
class ToolCard:
    name: str
    arguments: str
    status: str = "Running"
    result: str = ""
    turn: int | None = None
    role = "tool"

    @property
    def title(self):
        return f"{self.name}({self.arguments})"

    @property
    def text(self):
        return self.result

    @classmethod
    def from_call(cls, name, arguments):
        return cls(name, format_arguments(arguments))

    def finish(self, data):
        if data.get("error") is not None:
            self.status = "Failed"
            self.result = f"Error: {_preview(data['error'])}"
        else:
            self.status = "Done"
            if "result" in data:
                self.result = f"Result: {result_preview(data['result'])}"


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None
    output_tokens: int | None
    cached_tokens: int | None

    @classmethod
    def from_data(cls, data):
        if not isinstance(data, dict):
            return None
        counts = tuple(
            value if type(value) is int and value >= 0 else None
            for key in ("input_tokens", "output_tokens", "cached_input_tokens")
            for value in (data.get(key),)
        )
        return cls(*counts) if any(value is not None for value in counts) else None

    @property
    def cache_hit(self):
        if self.input_tokens and self.cached_tokens is not None:
            if self.cached_tokens <= self.input_tokens:
                return self.cached_tokens / self.input_tokens

    def add(self, other):
        def add_known(left, right):
            return right if left is None else left + (right or 0)

        return Usage(
            add_known(self.input_tokens, other.input_tokens),
            add_known(self.output_tokens, other.output_tokens),
            None,
        )

    def summary(self):
        return " · ".join(
            f"{name} {value}"
            for name, value in (
                (
                    "In",
                    f"{self.input_tokens:,}" if self.input_tokens is not None else "",
                ),
                (
                    "Out",
                    f"{self.output_tokens:,}" if self.output_tokens is not None else "",
                ),
                (
                    "Cache",
                    f"{self.cache_hit:.0%}" if self.cache_hit is not None else "",
                ),
            )
            if value
        )
