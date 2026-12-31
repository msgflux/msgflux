"""Join a synchronous worker call even when the awaiting task is cancelled."""

from __future__ import annotations

import asyncio
import contextvars
from functools import partial


async def run_joined(func, *args, **kwargs):
    """Run ``func`` in the default executor and wait for its outcome.

    Cancellation propagates only after the worker finishes. A worker exception
    raised during cancellation is consumed so asyncio does not report an
    unretrieved future exception, while cancellation itself remains the result.
    """
    loop = asyncio.get_running_loop()
    work = loop.run_in_executor(
        None,
        contextvars.copy_context().run,
        partial(func, *args, **kwargs),
    )
    cancelled = None
    while not work.done():
        try:
            await asyncio.wait((work,))
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        if not work.cancelled():
            work.exception()
        raise cancelled
    return work.result()
