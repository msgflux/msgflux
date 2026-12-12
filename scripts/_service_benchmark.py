"""Shared loopback transport for offline service benchmarks."""

import asyncio
from contextlib import asynccontextmanager

import uvicorn

from msgflux.runtime.service.local.runner import _service_socket, _wait_until_started

HOST = "127.0.0.1"
TOKEN = "offline-benchmark"  # noqa: S105 - synthetic loopback fixture


@asynccontextmanager
async def serve(app):
    config = uvicorn.Config(
        app, http="h11", ws="none", access_log=False, log_level="error"
    )
    server = uvicorn.Server(config)
    with _service_socket() as listener:
        listener.bind((HOST, 0))
        listener.listen()
        listener.setblocking(False)
        task = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            await _wait_until_started(server, task)
            yield listener.getsockname()[1]
        finally:
            server.should_exit = True
            await task
