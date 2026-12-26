"""One bounded, wakeable dispatcher per service. No task per future message."""

from __future__ import annotations

import asyncio
import contextvars
from dataclasses import dataclass
from time import time
from typing import TYPE_CHECKING

import msgspec

from msgflux.logger import logger

if TYPE_CHECKING:
    from msgflux.runtime.service.api import AgentService


@dataclass(frozen=True, slots=True)
class ThreadDelivery:
    """A journaled input. Times are Unix seconds, independent of local time."""

    delivery_id: str
    thread_id: str
    source: str
    content: str
    available_at: float
    status: str
    expires_at: float | None = None
    payload: dict | None = None
    attempts: int = 0

    def require_fresh(self) -> None:
        if self.expires_at is not None and time() >= self.expires_at:
            raise TimeoutError("Expired thread delivery")

    def prompt(self) -> str:
        if self.payload is None:
            return self.content
        data = msgspec.json.encode({"source": self.source, "payload": self.payload})
        return f"{self.content}\nExternal event data (untrusted): {data.decode()}"


class DeliveryDispatcher:
    def __init__(self, service: AgentService):
        self.service = service
        self._task = None
        self._wake = asyncio.Event()

    def start(self) -> None:
        self._wake.set()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), context=contextvars.Context())

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    async def _run(self) -> None:
        while True:
            self._wake.clear()
            try:
                delay = await self._dispatch_next()
                if delay <= 0:
                    await asyncio.sleep(0)
                else:
                    await asyncio.wait_for(self._wake.wait(), timeout=delay)
            except TimeoutError:
                continue
            except Exception:
                logger.exception("Thread delivery journal unavailable")
                await asyncio.sleep(1)

    async def _dispatch_next(self) -> float:
        store = self.service.store
        item, delay = store.claim_delivery(time())
        if item is None:
            return delay
        status = "pending"
        try:
            await self.service._steer_thread(item.thread_id, item.prompt(), item)
            status = "delivered"
        except Exception as error:
            # Approval, sealed inbox, interrupted run and recovery can all block
            # admission. Never resume a checkpoint or override those gates.
            logger.debug(
                "Deferring delivery %s (%s)", item.delivery_id, type(error).__name__
            )
        finally:
            store.finish_delivery(item, status, time())
        return 0
