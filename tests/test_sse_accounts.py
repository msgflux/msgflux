import asyncio
from contextlib import aclosing

import pytest

from msgflux.accounts import AccountNotFoundError, Accounts
from msgflux.runtime.service import EventSourceError
from msgflux.runtime.service.sse import SSEEventSource
from tests.test_sse_event_source import _send_sse_head, _SSEServer


@pytest.mark.asyncio
async def test_scoped_credential_and_rotation(tmp_path):
    accounts = Accounts(tmp_path)

    async def handler(reader, writer, headers):
        if headers.get("authorization") == "Bearer old":
            accounts.set_event_token(server.url, "new", "ci")
            writer.write(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
            await writer.drain()
            return
        await _send_sse_head(writer)
        await reader.read()

    async with _SSEServer(handler) as server:
        accounts.set_event_token(server.url, "old", "ci")
        with pytest.raises(AccountNotFoundError):
            accounts.event_token(server.url + "/other", "ci")
        with pytest.raises(AccountNotFoundError):
            accounts.event_token(server.url, "other")
        source = SSEEventSource(server.url, auth="ci", accounts=accounts)
        async with aclosing(source.listen("message")) as pages:
            await asyncio.wait_for(anext(pages), 3)
        assert [r["authorization"] for r in server.requests] == [
            "Bearer old",
            "Bearer new",
        ]
        accounts.remove_event_token(server.url, "ci")
        async with aclosing(source.listen("message")) as pages:
            with pytest.raises(EventSourceError) as exc:
                await asyncio.wait_for(anext(pages), 3)
        assert not exc.value.retryable
        assert len(server.requests) == 2


def test_account_auth_requires_one_secure_destination():
    with pytest.raises(ValueError, match="HTTPS"):
        SSEEventSource("http://example.org/events", auth="ci")
    with pytest.raises(ValueError, match="Authorization"):
        SSEEventSource(
            "https://example.org", auth="ci", headers_env={"authorization": "A"}
        )
