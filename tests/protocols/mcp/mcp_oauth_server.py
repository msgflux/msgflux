# /// script
# requires-python = ">=3.11"
# dependencies = ["fastmcp>=4.0.10,<5"]
# ///
"""Loopback-only FastMCP fixture with a rotating test refresh grant."""

import os
from urllib.parse import parse_qs

import uvicorn
from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

server = FastMCP("oauth-test")


@server.tool()
def echo(message: str) -> str:
    return message


class ProtectedApp:
    generation = 0

    def __init__(self):
        self.app = server.http_app()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope, receive)
        if request.url.path == "/token" and request.method == "POST":
            data = parse_qs((await request.body()).decode())
            if data == {
                "grant_type": ["refresh_token"],
                "refresh_token": [f"refresh-{self.generation}"],
            }:
                self.generation += 1
                response = JSONResponse(
                    {
                        "access_token": f"access-{self.generation}",
                        "refresh_token": f"refresh-{self.generation}",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    }
                )
            else:
                response = JSONResponse({"error": "invalid_grant"}, status_code=400)
        elif (
            self.generation
            and request.headers.get("authorization")
            == f"Bearer access-{self.generation}"
        ):
            return await self.app(scope, receive, send)
        else:
            response = JSONResponse(
                {}, status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
        await response(scope, receive, send)


if __name__ == "__main__":
    uvicorn.run(
        ProtectedApp(),
        host="127.0.0.1",
        port=int(os.environ["MSGFLUX_TEST_MCP_HTTP_PORT"]),
    )
