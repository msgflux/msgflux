"""Public SSE event-source contract against a real loopback server."""

import asyncio
from contextlib import aclosing
from time import time

import pytest

from msgflux.runtime.service import ThreadSubscription
from msgflux.runtime.service.event_sources import EventSourceError
from msgflux.runtime.service.sse import SSEEventSource


def _subscription():
    return ThreadSubscription(
        source="alerts",
        server="alerts",
        event="notice",
        thread_id="t",
        subscription_id="x",
    )


class _SSEServer:
    """Loopback HTTP/1.1 server for scripted SSE responses."""

    def __init__(self, handler):
        self._handler = handler
        self._server = None
        self._tasks = set()
        self._writers = set()
        self.requests = []

    @property
    def url(self):
        assert self._server is not None
        port = self._server.sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}/events"

    async def _handle(self, reader, writer):
        task = asyncio.current_task()
        self._tasks.add(task)
        self._writers.add(writer)
        try:
            line = await asyncio.wait_for(reader.readline(), 5)
            request_line = line.decode("latin-1").rstrip("\r\n")
            headers = {}
            while True:
                line = await asyncio.wait_for(reader.readline(), 5)
                if line in (b"\r\n", b"\n", b""):
                    break
                name, _, value = line.decode("latin-1").partition(":")
                headers[name.strip().lower()] = value.strip()
            self.requests.append({"request_line": request_line, **headers})
            await self._handler(reader, writer, headers)
        except (ConnectionError, TimeoutError, asyncio.CancelledError):
            pass
        finally:
            self._tasks.discard(task)
            self._writers.discard(writer)
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), 2)
            except (ConnectionError, TimeoutError):
                pass

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        return self

    async def __aexit__(self, *exc_info):
        assert self._server is not None
        self._server.close()
        for writer in list(self._writers):
            writer.close()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self._server.wait_closed()


async def _send_sse_head(writer):
    writer.write(
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Cache-Control: no-cache\r\n"
        b"Connection: close\r\n\r\n"
    )
    await writer.drain()


def _source(url, monkeypatch=None, **overrides):
    headers_env = {}
    if monkeypatch is not None:
        monkeypatch.setenv("EXAMPLE_KEY", "Bearer local-secret")
        headers_env = {"Authorization": "EXAMPLE_KEY"}
    return SSEEventSource(
        url=url,
        headers_env=headers_env,
        read_timeout=overrides.pop("read_timeout", 60),
        max_event_size=overrides.pop("max_event_size", 1048576),
        **overrides,
    )


@pytest.mark.asyncio
async def test_initial_page_event_mapping_headers_and_closure(monkeypatch):
    release = asyncio.Event()
    closed = asyncio.Event()

    async def handler(reader, writer, _headers):
        await _send_sse_head(writer)
        await release.wait()
        writer.write(
            b'id: evt-1\nevent: notice\ndata: {"kind":"notice","n":2}\n\n'
            b"id: evt-2\nevent: notice\ndata: first line\ndata: second line\n\n"
            b"id: evt-3\nevent: notice\ndata: plain text\n\n"
        )
        await writer.drain()
        try:
            await reader.read(1)
        finally:
            closed.set()

    async with _SSEServer(handler) as server:
        source = _source(server.url, monkeypatch)
        async with aclosing(source(_subscription(), "cursor-before")) as pages:
            first = await asyncio.wait_for(anext(pages), 2)
            assert first.events == ()
            assert first.cursor == "cursor-before"
            request = server.requests[0]
            assert request["authorization"] == "Bearer local-secret"
            assert request["last-event-id"] == "cursor-before"

            release.set()
            before = time()
            events = []
            last_page = first
            async with asyncio.timeout(2):
                while len(events) < 3:
                    last_page = await anext(pages)
                    events.extend(last_page.events)
            received_at = time()

            assert last_page.cursor == "evt-3"
            assert [event.event_id for event in events] == [
                "evt-1",
                "evt-2",
                "evt-3",
            ]
            assert events[0].data == {"kind": "notice", "n": 2}
            assert events[1].data == "first line\nsecond line"
            assert events[2].data == "plain text"
            for event in events:
                assert before - 1 <= event.timestamp <= received_at + 1
        await asyncio.wait_for(closed.wait(), 2)


@pytest.mark.parametrize(
    ("status", "extra_headers", "retryable", "retry_after"),
    [
        (429, "Retry-After: 7\r\n", True, 7),
        (401, "", False, None),
    ],
)
@pytest.mark.asyncio
async def test_http_errors_classify_retry(
    status, extra_headers, retryable, retry_after
):
    async def handler(reader, writer, _headers):
        response = (
            f"HTTP/1.1 {status} Error\r\n"
            f"{extra_headers}"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n"
        )
        writer.write(response.encode())
        await writer.drain()

    async with _SSEServer(handler) as server:
        source = _source(server.url, read_timeout=2)
        with pytest.raises(EventSourceError) as excinfo:
            pages = source(_subscription(), None)
            try:
                await asyncio.wait_for(anext(pages), 2)
            finally:
                await pages.aclose()
        assert excinfo.value.retryable is retryable
        assert excinfo.value.retry_after == retry_after


@pytest.mark.asyncio
async def test_read_timeout_raises_event_source_error():
    async def handler(reader, writer, _headers):
        await _send_sse_head(writer)
        await reader.read(1)

    async with _SSEServer(handler) as server:
        source = _source(server.url, read_timeout=0.1)
        async with aclosing(source(_subscription(), None)) as pages:
            first = await asyncio.wait_for(anext(pages), 2)
            assert first.events == ()
            with pytest.raises(EventSourceError):
                await asyncio.wait_for(anext(pages), 2)


@pytest.mark.asyncio
async def test_event_size_limit_raises_event_source_error():
    release = asyncio.Event()

    async def handler(reader, writer, _headers):
        await _send_sse_head(writer)
        await release.wait()
        writer.write(b"id: big\ndata: " + b"x" * 4096 + b"\n\n")
        await writer.drain()
        await reader.read(1)

    async with _SSEServer(handler) as server:
        source = _source(server.url, read_timeout=2, max_event_size=1024)
        async with aclosing(source(_subscription(), None)) as pages:
            first = await asyncio.wait_for(anext(pages), 2)
            assert first.events == ()
            release.set()
            with pytest.raises(EventSourceError):
                await asyncio.wait_for(anext(pages), 2)


@pytest.mark.asyncio
async def test_stream_fanout_and_bounded_slow_reader():
    release = asyncio.Event()

    async def handler(reader, writer, _headers):
        await _send_sse_head(writer)
        await release.wait()
        for i in range(32):
            writer.write(f"id: {i}\ndata: {i}\n\n".encode())
        await writer.drain()
        await reader.read(1)

    async with _SSEServer(handler) as server, asyncio.timeout(3):
        source = SSEEventSource(server.url)
        async with (
            aclosing(source.listen("message")) as fast,
            aclosing(source.listen("notice")) as slow,
        ):
            await asyncio.gather(anext(fast), anext(slow))
            assert len(server.requests) == 1
            release.set()
            for i in range(32):
                page = await anext(fast)
                assert page.events[0].data == i
            for i in range(16):
                page = await anext(slow)
                assert page.cursor == str(i) and not page.events
            with pytest.raises(EventSourceError, match="fell behind"):
                await anext(slow)
        assert not source._streams


@pytest.mark.asyncio
async def test_reconnect_hint_and_idless_messages():
    async def handler(reader, writer, _headers):
        await _send_sse_head(writer)
        writer.write(b": ping\n\nretry: 1250\n\ndata: ok\n\n")
        await writer.drain()

    async with _SSEServer(handler) as server:
        async with aclosing(SSEEventSource(server.url).listen("message")) as pages:
            await anext(pages)
            page = await anext(pages)
            assert page.cursor is None
            assert page.events[0].event_id
            with pytest.raises(EventSourceError) as failure:
                await anext(pages)
            assert failure.value.retry_after == 1.25


@pytest.mark.parametrize(
    "kwargs",
    [
        {"headers_env": {"Host": "HOST"}},
        {"headers_env": {"Authorization": "Bearer secret"}},
        {"read_timeout": 0},
        {"max_event_size": -1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        SSEEventSource("http://127.0.0.1/events", **kwargs)
