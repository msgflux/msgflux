"""Exercise the service through its ASGI boundary without a network listener."""

import asyncio
from contextlib import asynccontextmanager

import httpx2


def asgi_client(app):
    return httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app), base_url="http://testserver"
    )


def scope_for(path, method="GET", headers=()):
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "query_string": b"",
        "root_path": "",
        "server": ("service", 80),
        "client": ("test", 1234),
        "headers": list(headers),
    }


@asynccontextmanager
async def watch_chunks(app, thread_id):
    """Keep send suspended until the test reads the next SSE write."""
    scope = scope_for(
        f"/v1/threads/{thread_id}/watch", headers=[(b"authorization", b"Bearer secret")]
    )
    disconnect = asyncio.Event()
    resume = asyncio.Event()
    chunks = asyncio.Queue()

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            assert message["status"] == 200
        else:
            resume.clear()
            chunks.put_nowait(message["body"])
            await resume.wait()

    async def read():
        resume.set()
        return await asyncio.wait_for(chunks.get(), 3)

    task = asyncio.create_task(app(scope, receive, send))
    try:
        yield read
    finally:
        disconnect.set()
        await asyncio.wait_for(task, 3)
