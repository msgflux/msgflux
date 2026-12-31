"""Exercise MsgFlux token rotation against a real protected FastMCP endpoint."""

import httpx2
import pytest

from msgflux.protocols.mcp import MCPClient, OAuth2Auth


@pytest.mark.asyncio
async def test_refresh_rotates_live_mcp_credentials(oauth_server):
    url = f"{oauth_server}/mcp"
    async with httpx2.AsyncClient(trust_env=False) as http:
        assert (await http.post(url)).status_code == 401
        grants = []

        async def refresh(token):
            grants.append(token)
            response = await http.post(
                f"{oauth_server}/token",
                data={"grant_type": "refresh_token", "refresh_token": token},
            )
            response.raise_for_status()
            return response.json()

        auth = OAuth2Auth(
            access_token="expired",
            refresh_token="refresh-0",
            expires_in=0,
            refresh_callback=refresh,
        )
        async with MCPClient.from_http(url, auth=auth, max_retries=1) as client:
            assert [tool.name for tool in await client.list_tools()] == ["echo"]
            for message in ("first", "second"):
                if message == "second":
                    auth.set_expiration(0)
                result = await client.call_tool("echo", {"message": message})
                assert not result.isError
                assert result.content[0].text == message
        assert grants == ["refresh-0", "refresh-1"]
        stale = await http.post(url, headers={"Authorization": "Bearer access-1"})
        assert stale.status_code == 401
