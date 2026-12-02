"""Write text to the desktop clipboard when a local clipboard tool is available."""

import asyncio
import os
import sys
from contextlib import suppress
from shutil import which


def _commands():
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return
    if sys.platform == "darwin":
        yield ("pbcopy",), "utf-8"
    elif sys.platform == "win32":
        yield ("clip.exe",), "utf-16"
    else:
        if os.environ.get("WAYLAND_DISPLAY"):
            yield ("wl-copy", "--type", "text/plain;charset=utf-8"), "utf-8"
        if os.environ.get("DISPLAY"):
            yield ("xclip", "-selection", "clipboard"), "utf-8"
            yield ("xsel", "--clipboard", "--input"), "utf-8"
        if os.environ.get("WSL_DISTRO_NAME"):
            yield ("clip.exe",), "utf-16"


async def _write(command, text, encoding):
    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    except OSError:
        return False
    try:
        async with asyncio.timeout(2):
            await process.communicate(text.encode(encoding))
    except (TimeoutError, asyncio.CancelledError) as error:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        if isinstance(error, asyncio.CancelledError):
            raise
        return False
    return process.returncode == 0


async def copy_to_system(text):
    for command, encoding in _commands():
        if executable := which(command[0]):
            if await _write((executable, *command[1:]), text, encoding):
                return True
    return False
