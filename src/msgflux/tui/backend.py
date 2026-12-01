"""Service operations used by the terminal frontend."""

import asyncio

import httpx2

from msgflux.runtime.service.http import AgentServiceHTTPError

_TRANSPORT_ERRORS = (httpx2.TransportError, OSError)


class AdmissionUnconfirmedError(RuntimeError):
    """A lost admission response could not be recovered by request ID."""


class TerminalSession:
    """Observe one service thread and submit prompts independently of rendering."""

    def __init__(self, client, thread, *, account_name=None):
        self.client = client
        self.thread = thread
        self.account_name = account_name

    async def observe(self, snapshot, event, disconnected):
        delay = 0.25
        while True:
            try:
                async with self.client.watch(self.thread.thread_id) as watcher:
                    snapshot(watcher.snapshot)
                    delay = 0.25
                    async for record in watcher:
                        event(record)
            except _TRANSPORT_ERRORS:
                pass
            except AgentServiceHTTPError as error:
                if error.code != "observer_overflow":
                    raise
            disconnected()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 5)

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
