"""Loop selection for loops owned by msgFlux."""

import asyncio
import sys
from importlib import import_module

from msgflux.envs import envs


def new_event_loop() -> asyncio.AbstractEventLoop:
    """Leave the embedding application's loop and global policy untouched."""
    name = envs.event_loop
    if name == "asyncio":
        if sys.platform == "win32":
            return asyncio.ProactorEventLoop()
        return asyncio.SelectorEventLoop()
    if name == "auto":
        if sys.platform == "win32" or sys.implementation.name != "cpython":
            return asyncio.new_event_loop()
        name = "uvloop"
    elif name not in ("uvloop", "zuvloop"):
        raise ValueError("MSGFLUX_EVENT_LOOP must be auto, asyncio, uvloop or zuvloop")

    try:
        backend = import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        if envs.event_loop == "auto":
            return asyncio.new_event_loop()
        dependency = "msgflux[zuvloop]" if name == "zuvloop" else "uvloop"
        raise ImportError(
            f"MSGFLUX_EVENT_LOOP={name} requires {dependency} on a supported "
            "platform. Use MSGFLUX_EVENT_LOOP=asyncio for the standard library."
        ) from exc
    return backend.new_event_loop()
