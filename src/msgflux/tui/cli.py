"""Entry point shared by mfx and msgflux tui."""

import argparse
import asyncio
import sys
from pathlib import Path
from shlex import join

from msgflux._private.cli_output import escape_human_text
from msgflux.utils.errors import exception_message


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="mfx", description="Interact with a msgFlux Agent Service thread."
    )
    parser.add_argument(
        "--resume", "--thread", dest="thread", help="reattach to an existing thread"
    )
    parser.add_argument("--agent", help="configured agent ID")
    parser.add_argument("--account-name", help="credential bundle")
    parser.add_argument(
        "--model", metavar="PROVIDER/MODEL", help="model for a new thread"
    )
    parser.add_argument("--config", type=Path, help="Agent Service configuration")
    parser.add_argument("--mfx-config", type=Path, help="mfx configuration file")
    parser.add_argument(
        "--runtime-dir", type=Path, help="local service runtime directory"
    )
    parser.add_argument("--cwd", type=Path, help="project directory")
    options = parser.parse_args(argv)

    try:
        from msgflux.tui.app import run  # noqa: PLC0415
    except ModuleNotFoundError as error:
        if error.name not in {"prompt_toolkit", "termflow"}:
            raise
        parser.exit(1, 'mfx requires the TUI extra. Install "msgflux[mfx]".\n')

    if not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("mfx requires an interactive terminal")

    try:
        thread_id, update_requested, account = asyncio.run(run(options))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except Exception as error:
        parser.exit(1, f"mfx: {escape_human_text(exception_message(error))}\n")
    try:
        if update_requested:
            from msgflux._private.updates import main as update_main  # noqa: PLC0415

            arguments = []
            if options.runtime_dir is not None:
                arguments.extend(("--runtime-dir", str(options.runtime_dir)))
            update_main(arguments, command="update")
    finally:
        if thread_id:
            _write_resume_command(thread_id, options, account)


def _write_resume_command(thread_id, options, account):
    command = ["mfx", "--resume", thread_id]
    for flag, path in (
        ("--config", options.config),
        ("--runtime-dir", options.runtime_dir),
        ("--mfx-config", options.mfx_config),
    ):
        if path is not None:
            command.extend((flag, str(path.expanduser().resolve())))
    if account:
        command.extend(("--account-name", account))
    sys.stderr.write(f"Resume this session with:\n{escape_human_text(join(command))}\n")
