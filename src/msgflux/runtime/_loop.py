"""Bridge service-owned async resources to worker loops."""

import asyncio
from typing import Any, Callable


async def _await_on_loop(loop: asyncio.AbstractEventLoop, factory: Callable[[], Any]):
    """Run an async callable on ``loop`` without blocking either caller loop."""
    try:
        current = asyncio.get_running_loop()
    except RuntimeError:
        current = None
    if current is loop:
        return await factory()
    if loop.is_closed() or not loop.is_running():
        raise RuntimeError("The owning event loop is closed or not running")
    coroutine = factory()
    try:
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
    except BaseException:
        coroutine.close()
        raise
    return await asyncio.wrap_future(future)
