"""Service operations used by the terminal frontend."""

import asyncio

import httpx2

from msgflux.runtime.service.http import (
    AgentServiceHTTPError,
    AgentServiceProtocolError,
)

_TRANSPORT_ERRORS = (httpx2.TransportError, OSError)
_RECENT_TURNS = 12
_HISTORY_PAGE_TURNS = 24


class AdmissionUnconfirmedError(RuntimeError):
    """A lost admission response could not be recovered by request ID."""


class SteerUnconfirmedError(RuntimeError):
    """A lost steering response leaves inbox admission uncertain."""


class TerminalSession:
    """Observe one service thread and submit prompts independently of rendering."""

    def __init__(self, client, thread, *, account_name=None, local=False):
        self.client = client
        self.thread = thread
        self.account_name = account_name or thread.account_name
        self.local = local

    async def observe(self, snapshot, event, disconnected, *, history=None):
        delay = 0.25
        while True:
            try:
                options = {"limit": _RECENT_TURNS} if history is not None else {}
                async with self.client.watch(
                    self.thread.thread_id, **options
                ) as watcher:
                    initial = watcher.snapshot
                    snapshot(initial)
                    delay = 0.25
                    backfill = (
                        asyncio.create_task(self._backfill_history(initial, history))
                        if history is not None and isinstance(initial.at_item_id, str)
                        else None
                    )
                    try:
                        async for record in watcher:
                            event(record)
                    finally:
                        if backfill is not None:
                            backfill.cancel()
                            await asyncio.gather(backfill, return_exceptions=True)
            except _TRANSPORT_ERRORS:
                pass
            except AgentServiceHTTPError as error:
                if error.code != "observer_overflow":
                    raise
            disconnected()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 5)

    async def _backfill_history(self, initial, receive):
        cursor = initial.at_item_id
        try:
            while isinstance(cursor, str):
                page = await self.client.snapshot(
                    self.thread.thread_id, limit=_HISTORY_PAGE_TURNS, at_item_id=cursor
                )
                if page.at_item_id == cursor:
                    raise AgentServiceProtocolError("History cursor did not advance")
                receive(initial, page)
                cursor = page.at_item_id
        except (
            *_TRANSPORT_ERRORS,
            AgentServiceHTTPError,
            AgentServiceProtocolError,
        ) as error:
            receive(initial, error)

    async def submit(self, text, request_id):
        thread_id = self.thread.thread_id
        try:
            return await self.client.prompt(
                thread_id, text, request_id=request_id, account_name=self.account_name
            )
        except _TRANSPORT_ERRORS:
            # Admission may have committed before the connection broke.
            # Read that receipt and let the caller retain the ID if still uncertain.
            try:
                return await self.client.receipt(thread_id, request_id)
            except Exception as error:
                raise AdmissionUnconfirmedError(request_id) from error

    async def interrupt(self, run_id):
        return await self.client.interrupt(self.thread.thread_id, run_id)

    async def steer(self, run_id, text):
        try:
            notice = await self.client.steer(self.thread.thread_id, run_id, text)
            notification_id = notice.get("notification_id")
            if isinstance(notification_id, str) and notification_id:
                return notification_id
        except (*_TRANSPORT_ERRORS, AgentServiceProtocolError) as error:
            raise SteerUnconfirmedError from error
        raise SteerUnconfirmedError
