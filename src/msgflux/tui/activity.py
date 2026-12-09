"""Transcript tool cards and model-usage summaries."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from msgflux.tui.builtin.tool_formatters import (
    ShellCommand,
    decode_arguments,
    format_result,
    limit_preview,
    tool_argument_parts,
)


@dataclass(frozen=True)
class ToolOutcome:
    """Tool arguments and completion data supplied to a transcript presenter."""

    arguments: object
    result: object
    error: object = None


@dataclass(frozen=True)
class ToolMessage:
    """Replace the tool card with a progress message, or hide it with None."""

    text: str | None


@dataclass(frozen=True)
class ToolFailure:
    """Mark a result as failed when its tool protocol encodes errors in-band."""

    error: str


@dataclass(frozen=True)
class ToolPresenter:
    present: Callable[[ToolOutcome], ToolMessage | ToolFailure | None]
    show_pending: bool


@dataclass(frozen=True)
class ToolFormatter:
    arguments: Callable[[Any], str | None] | None = None
    result: Callable[[Any], str | None] | None = None


@dataclass(frozen=True)
class WorkspaceChange:
    path: str
    operation: str
    diff: str
    added: int
    removed: int

    @classmethod
    def from_data(cls, data):
        if not isinstance(data, dict):
            return None
        path, operation, diff = (data.get(key) for key in ("path", "operation", "diff"))
        if (
            not isinstance(path, str)
            or not path
            or operation not in ("create", "update", "delete")
            or not isinstance(diff, str)
        ):
            return None
        added = removed = 0
        in_hunk = False
        for line in diff.splitlines():
            if line.startswith("@@ "):
                in_hunk = True
            elif in_hunk:
                added += line.startswith("+")
                removed += line.startswith("-")
        return cls(path.lstrip("/") or path, operation, diff, added, removed)

    @property
    def summary(self):
        return " · ".join(
            f"{verb} {count} {'line' if count == 1 else 'lines'}"
            for verb, count in (("Added", self.added), ("Removed", self.removed))
            if count
        )


def _custom_preview(formatter, value):
    if formatter is not None:
        try:
            preview = formatter(value)
        except Exception:
            return None
        if isinstance(preview, str):
            return limit_preview(preview)
    return None


@dataclass(eq=False)
class ToolCard:
    name: str
    arguments: str
    status: str = "Running"
    result: str = ""
    turn: int | None = None
    formatter: ToolFormatter = ToolFormatter()
    presenter: ToolPresenter | None = None
    raw_arguments: object = None
    tool_name: str | None = None
    argument_parts: tuple[str | ShellCommand, ...] = ()
    output: Any = None
    output_error: Any = None
    has_output: bool = False
    change: WorkspaceChange | None = None
    inspection_arguments: object = None
    role = "tool"

    @property
    def show_pending(self):
        return self.presenter is None or self.presenter.show_pending

    @property
    def title(self):
        return f"{self.name} {self.arguments}" if self.arguments else self.name

    @property
    def text(self):
        return self.result

    @classmethod
    def from_call(
        cls, name, arguments, *, formatter=None, presenter=None, tool_name=None
    ):
        card = cls(
            name,
            "",
            formatter=formatter or ToolFormatter(),
            presenter=presenter,
            tool_name=tool_name,
        )
        card.set_arguments(arguments)
        return card

    def set_arguments(self, arguments):
        self.inspection_arguments = arguments
        if self.presenter is not None:
            self.raw_arguments = arguments
        arguments = decode_arguments(arguments)
        custom = _custom_preview(self.formatter.arguments, arguments)
        self.argument_parts = (
            tool_argument_parts(self.tool_name, arguments)
            if custom is None
            else (custom,)
        )
        self.arguments = "".join(
            part.text if isinstance(part, ShellCommand) else part
            for part in self.argument_parts
        )

    def presentation(self, data):
        if self.presenter is None:
            return None
        arguments = self.raw_arguments
        self.raw_arguments = None
        try:
            return self.presenter.present(
                ToolOutcome(
                    decode_arguments(arguments, max_length=None),
                    data.get("result"),
                    data.get("error"),
                )
            )
        except Exception:
            return None

    def finish(self, data):
        self.output = data.get("result")
        self.output_error = data.get("error")
        self.has_output = self.output is not None or self.output_error is not None
        if data.get("error") is not None:
            self.status = "Failed"
            self.result = f"Error: {limit_preview(data['error'])}"
        else:
            self.status = "Done"
            if "result" in data:
                value = data["result"]
                custom = _custom_preview(self.formatter.result, value)
                self.result, failed = format_result(value, preview=custom)
                if failed:
                    self.status = "Failed"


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
                cache = "<0.01%"
            else:
                cache = percent.removesuffix("0") + "%"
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
