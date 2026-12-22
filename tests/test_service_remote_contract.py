"""Transport-neutral contracts shared by remote AgentService clients."""

from unittest.mock import AsyncMock, Mock

import pytest

from msgflux.runtime.service.contracts import PromptRequest
from msgflux.runtime.service.http import (
    AgentServiceClient,
    AgentServiceHTTPError,
    AgentServiceProtocolError,
)
from msgflux.runtime.service.remote import (
    AgentServiceRemoteClient,
    AgentServiceRemoteError,
)
from msgflux.runtime.service.records import ServiceThread
from msgflux.runtime.service.session import AgentSessionClient


def test_http_client_and_errors_share_transport_contract():
    client = AgentServiceClient("http://127.0.0.1:1", token="secret")
    assert isinstance(client, AgentServiceRemoteClient)
    assert issubclass(AgentServiceHTTPError, AgentServiceRemoteError)
    assert issubclass(AgentServiceProtocolError, AgentServiceRemoteError)
    protocol = AgentServiceProtocolError("invalid")
    assert protocol.code == "protocol_error"


def test_prompt_contract_is_transport_neutral():
    request = PromptRequest(
        prompt="hello", request_id="request-1", run_id="caller-run-1"
    )
    assert request.run_id == "caller-run-1"
    assert request.account_name is None


@pytest.mark.asyncio
async def test_session_facade_accepts_a_non_http_remote_client():
    client = Mock(spec=AgentServiceRemoteClient)
    client.prompt = AsyncMock(return_value="receipt")
    client.watch = Mock(return_value="watcher")
    session = AgentSessionClient(client, ServiceThread("thread", "main"))

    assert await session.prompt("hello", request_id="request-1") == "receipt"
    client.prompt.assert_awaited_once_with(
        "thread", "hello", request_id="request-1", account_name=None
    )
    client.prompt.reset_mock()
    assert (
        await session.prompt("hello", request_id="request-1", run_id="caller-run-1")
        == "receipt"
    )
    client.prompt.assert_awaited_once_with(
        "thread",
        "hello",
        request_id="request-1",
        run_id="caller-run-1",
        account_name=None,
    )
    assert session.watch() == "watcher"
    client.watch.assert_called_once_with("thread")


def test_session_facade_rejects_non_clients():
    with pytest.raises(TypeError, match="AgentServiceClient"):
        AgentSessionClient("http://service", ServiceThread("thread", "main"))
