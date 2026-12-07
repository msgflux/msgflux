"""Provider-independent shell tool results shared with transport adapters."""

from typing import Literal

import msgspec

from msgflux._private.tool_result_reference import ToolResultRef


def decode_shell_command(command: str | list[str]) -> str | list[str]:
    """Unwrap a JSON-encoded command array at the Bash tool boundary."""
    if not isinstance(command, str):
        return command
    stripped = command.lstrip()
    if not stripped.startswith("["):
        return command
    try:
        decoded = msgspec.json.decode(stripped)
    except msgspec.DecodeError as error:
        # Preserve literal shell tests such as `[ -f README.md ]` and `[[ ... ]]`.
        first = stripped[1:2]
        looks_like_batch = first in {'"', "'"} or (
            first
            and not first.isspace()
            and first != "["
            and stripped.rstrip().endswith("]")
            and ", " in stripped
        )
        if looks_like_batch:
            raise ValueError("command batch must be a JSON array of strings") from error
        return command
    if not isinstance(decoded, list) or any(
        not isinstance(item, str) for item in decoded
    ):
        raise ValueError("command batch must be a JSON array of strings")
    return decoded


class ShellCommandResult(msgspec.Struct, frozen=True, kw_only=True):
    status: Literal["exited", "timed_out", "not_executed"]
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None

    def __post_init__(self):
        if self.status not in {"exited", "timed_out", "not_executed"}:
            raise ValueError("Invalid shell command status")
        if not isinstance(self.stdout, str) or not isinstance(self.stderr, str):
            raise ValueError("Shell stdout/stderr must be strings")
        if self.status == "exited":
            if type(self.returncode) is not int:
                raise ValueError("Exited command requires an integer returncode")
        elif self.returncode is not None:
            raise ValueError("Unfinished command cannot have a returncode")


class ShellResult(msgspec.Struct, frozen=True, kw_only=True, omit_defaults=True):
    results: tuple[ShellCommandResult, ...]
    output_reference: ToolResultRef | None = None

    def __post_init__(self):
        if self.output_reference is not None and not isinstance(
            self.output_reference, ToolResultRef
        ):
            raise TypeError("output_reference must be ToolResultRef or None")
        if (
            not isinstance(self.results, tuple)
            or not self.results
            or any(
                not isinstance(result, ShellCommandResult) for result in self.results
            )
        ):
            raise ValueError("Shell result requires command results")
