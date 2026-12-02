"""Bounded tool previews and model-usage summaries for the transcript."""

from dataclasses import dataclass
from itertools import islice
from json import loads
from reprlib import Repr

import msgspec

from msgflux.runtime.tool_results import get_tool_result_reference
from msgflux.tools.shell import ShellResult

_MAX_TEXT = 2000
_MAX_SHELL_JSON = 6_100_000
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


def _shell_result(value):
    if isinstance(value, ShellResult):
        return value
    if isinstance(value, str):
        # Older thread snapshots store the structured shell result as text.
        # Allow room for JSON escapes in a 1 MB Bash output and its envelope.
        if len(value) > _MAX_SHELL_JSON or '"results"' not in value[:128]:
            return None
        if not value.lstrip().startswith("{"):
            return None
        try:
            value = loads(value)
        except (ValueError, RecursionError):
            return None
    if isinstance(value, dict) and "results" in value:
        try:
            return msgspec.convert(value, type=ShellResult, strict=True)
        except (ValueError, TypeError):
            return None
    return None


def _shell_status(command):
    if command.status == "exited":
        return f"Exit {command.returncode}" if command.returncode else ""
    return {"timed_out": "Timed out", "not_executed": "Not executed"}[command.status]


def _shell_stream(text, lines):
    if not text:
        return ""
    head = text[:_MAX_TEXT].split("\n", lines)
    preview = "\n".join(head[:lines]).rstrip()
    if (len(head) > lines and head[-1]) or len(text) > _MAX_TEXT:
        return f"{preview}\n…"
    return preview


def _shell_preview(shell):
    multiple = len(shell.results) > 1
    sections = []
    for index, command in enumerate(shell.results[:3], 1):
        status = _shell_status(command)
        label = f"Command {index}" if multiple else ""
        heading = " · ".join(filter(None, (label, status)))
        stdout = _shell_stream(command.stdout, 2 if multiple else 5)
        stderr = _shell_stream(command.stderr, 1 if multiple else 3)
        if stderr and stdout:
            stderr = f"stderr: {stderr}"
        output = "\n".join(filter(None, (stdout, stderr)))
        sections.append("\n".join(filter(None, (heading, output or "No output"))))
    omitted = shell.results[3:]
    if omitted:
        failures = sum(bool(_shell_status(command)) for command in omitted)
        detail = f" ({failures} failed)" if failures else ""
        label = "command" if len(omitted) == 1 else "commands"
        sections.append(f"… {len(omitted)} more {label}{detail}")
    preview = _preview("\n".join(sections))
    if shell.output_reference is not None:
        preview += f"\nStored result: {shell.output_reference.result_id}"
    return preview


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
                if shell := _shell_result(data["result"]):
                    if any(_shell_status(command) for command in shell.results):
                        self.status = "Failed"
                    self.result = _shell_preview(shell)
                else:
                    self.result = result_preview(data["result"])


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
        hit = self.cache_hit
        cache = ""
        if hit is not None:
            percent = f"{hit * 100:.2f}"
            if hit > 0 and percent == "0.00":
                cache = "<0,01%"
            else:
                cache = percent.removesuffix("0").replace(".", ",") + "%"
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
                ("Cache", cache),
            )
            if value
        )
