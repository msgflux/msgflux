"""Default previews for tool arguments and results in mfx."""

from dataclasses import dataclass
from itertools import islice
from json import dumps, loads
from reprlib import Repr
from signal import Signals

import msgspec

from msgflux.runtime.tool_results import get_tool_result_reference
from msgflux.tools.shell import ShellResult, decode_shell_command

_MAX_TEXT = 2000
_MAX_SHELL_JSON = 6_100_000
_PREVIEW = Repr()
_PREVIEW.maxstring = 400
_PREVIEW.maxdict = 12
_PREVIEW.maxlist = 8


@dataclass(frozen=True)
class ShellCommand:
    """A Bash command in an argument preview, without terminal styling."""

    text: str


def limit_preview(value):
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
        return limit_preview(value)
    preview = value.get("preview")
    if preview is None:
        preview = value.get("results")
    if preview is None:
        return f"Stored result: {reference.result_id}"
    return f"{limit_preview(preview)}\nStored result: {reference.result_id}"


def parse_shell_result(value):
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
    if command.status == "signaled":
        number = -command.returncode
        try:
            signal_name = Signals(number).name
        except ValueError:
            return f"Terminated by signal {number}"
        return f"Terminated by {signal_name}"
    return {"timed_out": "Timed out", "not_executed": "Not executed"}[command.status]


def _shell_stream(text, lines):
    if not text:
        return ""
    head = text[:_MAX_TEXT].split("\n", lines)
    preview = "\n".join(head[:lines]).rstrip()
    if (len(head) > lines and head[-1]) or len(text) > _MAX_TEXT:
        return f"{preview}\n…"
    return preview


def format_shell_result(shell: ShellResult) -> str:
    """Build a bounded transcript preview for a structured shell result."""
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
    preview = limit_preview("\n".join(sections))
    if shell.output_reference is not None:
        preview += f"\nStored result: {shell.output_reference.result_id}"
    return preview


def full_result_text(tool_name, value):
    if tool_name in {"bash", "bash_tool"} and (shell := parse_shell_result(value)):
        return _full_shell_result(shell)
    if isinstance(value, str):
        if not value.lstrip().startswith(("{", "[")):
            return value
        try:
            value = loads(value)
        except (ValueError, RecursionError):
            return value
    try:
        return dumps(msgspec.to_builtins(value), ensure_ascii=False, indent=2)
    except (ValueError, TypeError, RecursionError):
        return str(value)


def _full_shell_result(shell):
    sections = []
    for index, command in enumerate(shell.results, 1):
        status = _shell_status(command)
        heading = f"Command {index}" + (f" · {status}" if status else "")
        lines = [heading]
        if command.stdout:
            lines.extend(("stdout", command.stdout))
        if command.stderr:
            lines.extend(("stderr", command.stderr))
        sections.append("\n".join(lines))
    if shell.output_reference is not None:
        sections.append(f"Stored result: {shell.output_reference.result_id}")
    return "\n\n".join(sections)


def decode_arguments(arguments, *, max_length=_MAX_TEXT):
    if isinstance(arguments, str) and (
        max_length is None or len(arguments) <= max_length
    ):
        try:
            return loads(arguments)
        except (ValueError, RecursionError):
            pass
    return arguments


def format_arguments(arguments):
    if isinstance(arguments, dict):
        parts = [
            f"{key}={_PREVIEW.repr(value)}"
            for key, value in islice(arguments.items(), _PREVIEW.maxdict)
        ]
        if len(arguments) > _PREVIEW.maxdict:
            parts.append("…")
        arguments = ", ".join(parts)
    return limit_preview(arguments) if arguments else ""


def tool_argument_parts(name, arguments):
    if name in {"bash", "bash_tool"} and isinstance(arguments, dict):
        command = arguments.get("command")
        try:
            command = decode_shell_command(command)
        except ValueError:
            return (format_arguments(arguments),)
        if isinstance(command, str):
            return _shell_arguments(arguments, [command], batch=False)
        if (
            isinstance(command, list)
            and command
            and all(isinstance(line, str) for line in command[: _PREVIEW.maxlist])
        ):
            return _shell_arguments(arguments, command, batch=True)
    return (format_arguments(arguments),)


def _shell_arguments(arguments, commands, *, batch):
    parts = ["command=[" if batch else "command="]
    visible = commands[: _PREVIEW.maxlist]
    limit = min(_PREVIEW.maxstring, _MAX_TEXT // len(visible))
    for index, command in enumerate(visible):
        if index:
            parts.append(", ")
        text = command if len(command) <= limit else command[:limit] + "…"
        parts.append(ShellCommand(text))
    if len(visible) < len(commands):
        parts.append(", …")
    if batch:
        parts.append("]")
    if other := format_arguments(
        {key: value for key, value in arguments.items() if key != "command"}
    ):
        parts.append(f", {other}")
    return tuple(parts)


def format_result(value, *, preview=None):
    """Return the result preview and whether a shell command failed."""
    if shell := parse_shell_result(value):
        failed = any(_shell_status(command) for command in shell.results)
        return (format_shell_result(shell) if preview is None else preview), failed
    return (result_preview(value) if preview is None else preview), False
