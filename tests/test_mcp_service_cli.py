"""MCP service HTTP contract, admin gating, client and CLI behavior."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx2
import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from msgflux.cli import main as cli_main
from msgflux.runtime.service.http.app import create_service_app
from msgflux.runtime.service.http.client import (
    AgentServiceClient,
    AgentServiceHTTPError,
)
from msgflux.runtime.service.local import mcp_cli
from msgflux.runtime.service.local.manifest import load_service_manifest
from tests.service_asgi import asgi_client

_AUTH = {"Authorization": "Bearer secret"}


class _Tool:
    name = "add"
    description = "Add two numbers"

    def __init__(self):
        self.__dict__["inputSchema"] = {"type": "object"}


class _Binding:
    def __init__(self, closed):
        self.client = object()
        self.tools = (_Tool(),)
        self.closed = closed

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        self.closed.append(True)


class _Registry:
    def __init__(self):
        self.calls = []
        self.lease_closed = []

    def list(self):
        return [
            {
                "name": "demo",
                "scope": "service",
                "startup": "lazy",
                "transport": "stdio",
                "status": "disconnected",
                "tool_count": 1,
                "command": "should-not-leak",
                "headers": {"Authorization": "should-not-leak"},
            }
        ]

    async def add(self, config):
        self.calls.append(("add", config))

    async def remove(self, name):
        self.calls.append(("remove", name))

    async def connect(self, name):
        self.calls.append(("connect", name))

    async def disconnect(self, name):
        self.calls.append(("disconnect", name))

    def lease(self, name, workspace_id=None, thread_id=None):
        self.calls.append(("lease", name, workspace_id, thread_id))
        return _Binding(self.lease_closed)

    async def aclose(self):
        self.calls.append(("aclose",))

    async def start(self):
        self.calls.append(("start",))


def _app(registry=None, *, admin=False):
    service = SimpleNamespace(
        mcp_registry=registry if registry is not None else _Registry()
    )
    return create_service_app(service, token="secret", mcp_admin=admin)


@pytest.mark.asyncio
async def test_admin_routes_require_explicit_enable_and_bearer_auth():
    registry = _Registry()
    app = _app(registry, admin=False)
    async with asgi_client(app) as client:
        for method, path, body in (
            (
                "POST",
                "/v1/mcp/servers",
                {"name": "x", "transport": "stdio", "command": "x"},
            ),
            ("DELETE", "/v1/mcp/servers/demo", None),
        ):
            unauthenticated = await client.request(method, path, json=body)
            assert unauthenticated.status_code == 401
            disabled = await client.request(method, path, json=body, headers=_AUTH)
            assert disabled.status_code == 403
            assert disabled.json()["code"] == "forbidden"
    assert registry.calls == []


@pytest.mark.asyncio
async def test_admin_routes_add_validate_and_remove_when_enabled():
    registry = _Registry()
    app = _app(registry, admin=True)
    async with asgi_client(app) as client:
        added = await client.post(
            "/v1/mcp/servers",
            headers=_AUTH,
            json={
                "name": "local",
                "transport": "stdio",
                "command": "uv",
                "args": ["run", "server.py"],
                "scope": "workspace",
                "startup": "eager",
            },
        )
        assert added.status_code == 204
        assert registry.calls[-1] == (
            "add",
            {
                "name": "local",
                "transport": "stdio",
                "command": "uv",
                "args": ["run", "server.py"],
                "scope": "workspace",
                "startup": "eager",
            },
        )
        http_added = await client.post(
            "/v1/mcp/servers",
            headers=_AUTH,
            json={
                "name": "remote",
                "transport": "http",
                "base_url": "https://example.test/mcp",
                "startup": "disabled",
            },
        )
        assert http_added.status_code == 204
        assert registry.calls[-1][1]["base_url"] == "https://example.test/mcp"
        for invalid in (
            {"name": "x", "transport": "stdio"},
            {"name": "x", "transport": "stdio", "command": "x", "base_url": "http://x"},
            {"name": "x", "transport": "http", "base_url": "http://x", "command": "x"},
            {"name": " ", "transport": "stdio", "command": "x"},
            {"name": "x", "transport": "stdio", "command": "x", "unknown": True},
            {"name": "x", "transport": "stdio", "command": "x", "scope": "bad"},
        ):
            response = await client.post("/v1/mcp/servers", headers=_AUTH, json=invalid)
            assert response.status_code == 422
        removed = await client.delete("/v1/mcp/servers/demo", headers=_AUTH)
        assert removed.status_code == 204
    assert registry.calls[-1] == ("remove", "demo")


@pytest.mark.asyncio
async def test_read_and_lifecycle_routes_sanitize_and_release_lease():
    registry = _Registry()
    app = _app(registry)
    async with asgi_client(app) as client:
        listed = await client.get("/v1/mcp/servers", headers=_AUTH)
        assert listed.status_code == 200
        assert listed.json() == {
            "servers": [
                {
                    "name": "demo",
                    "scope": "service",
                    "startup": "lazy",
                    "transport": "stdio",
                    "status": "disconnected",
                    "tool_count": 1,
                }
            ]
        }
        assert "should-not-leak" not in listed.text
        status = await client.get("/v1/mcp/servers/demo", headers=_AUTH)
        assert status.status_code == 200
        assert status.json()["name"] == "demo"
        missing = await client.get("/v1/mcp/servers/unknown", headers=_AUTH)
        assert missing.status_code == 404
        tools = await client.get(
            "/v1/mcp/servers/demo/tools?workspace_id=w1&thread_id=t1",
            headers=_AUTH,
        )
        assert tools.status_code == 200
        assert tools.json() == {
            "server": "demo",
            "tools": [
                {
                    "name": "add",
                    "description": "Add two numbers",
                    "inputSchema": {"type": "object"},
                }
            ],
        }
        assert registry.lease_closed == [True]
        assert ("lease", "demo", "w1", "t1") in registry.calls
        for action in ("connect", "disconnect"):
            response = await client.post(
                f"/v1/mcp/servers/demo/{action}", headers=_AUTH
            )
            assert response.status_code == 204
        denied = await client.get("/v1/mcp/servers")
        assert denied.status_code == 401
    assert ("connect", "demo") in registry.calls
    assert ("disconnect", "demo") in registry.calls


@pytest.mark.asyncio
async def test_missing_registry_is_reported_without_importing_mcp_client():
    app = create_service_app(SimpleNamespace(mcp_registry=None), token="secret")
    async with asgi_client(app) as client:
        response = await client.get("/v1/mcp/servers", headers=_AUTH)
    assert response.status_code == 503
    assert response.json()["code"] == "mcp_unavailable"


@pytest.mark.asyncio
async def test_client_methods_use_service_routes_and_return_public_shapes():
    registry = _Registry()
    app = _app(registry, admin=True)
    http = httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://service"
    )
    client = AgentServiceClient("http://service", token="secret", client=http)
    try:
        servers = await client.list_mcp_servers()
        assert servers == [
            {
                "name": "demo",
                "scope": "service",
                "startup": "lazy",
                "transport": "stdio",
                "status": "disconnected",
                "tool_count": 1,
            }
        ]
        assert (await client.mcp_server("demo"))["name"] == "demo"
        assert (await client.mcp_server_tools("demo"))[0]["name"] == "add"
        await client.add_mcp_server(
            {"name": "new", "transport": "stdio", "command": "echo"}
        )
        await client.connect_mcp_server("demo")
        await client.disconnect_mcp_server("demo")
        await client.remove_mcp_server("demo")
    finally:
        await client.aclose()
        await http.aclose()
    assert [call[0] for call in registry.calls] == [
        "lease",
        "add",
        "connect",
        "disconnect",
        "remove",
    ]


class _FakeClient:
    def __init__(self, *, fail=None):
        self.fail = fail
        self.calls = []

    async def mcp_servers(self):
        if self.fail:
            raise self.fail
        return [
            {
                "name": "demo",
                "scope": "service",
                "startup": "lazy",
                "transport": "stdio",
                "status": "connected",
                "tool_count": 1,
            }
        ]

    async def mcp_server(self, name):
        return (await self.mcp_servers())[0]

    async def mcp_server_tools(self, name, *, workspace_id=None, thread_id=None):
        self.calls.append(("tools", name, workspace_id, thread_id))
        return [{"name": "add", "description": "Add"}]

    async def add_mcp_server(self, config):
        self.calls.append(("add", config))

    async def remove_mcp_server(self, name):
        self.calls.append(("remove", name))

    async def connect_mcp_server(self, name):
        self.calls.append(("connect", name))

    async def disconnect_mcp_server(self, name):
        self.calls.append(("disconnect", name))


def _patch_client(monkeypatch, fake):
    @asynccontextmanager
    async def service_client(_runtime_dir):
        yield fake

    monkeypatch.setattr(mcp_cli, "_service_client", service_client)


def test_cli_add_validation_and_mutation_output(monkeypatch, capsys):
    fake = _FakeClient()
    _patch_client(monkeypatch, fake)
    cli_main(
        [
            "mcp",
            "add",
            "demo",
            "--transport",
            "stdio",
            "--command",
            "uv",
            "--arg",
            "run",
            "--arg",
            "server.py",
            "--json",
        ]
    )
    assert json.loads(capsys.readouterr().out) == {
        "name": "demo",
        "status": "added",
    }
    cli_main(["mcp", "connect", "demo"])
    assert "Connected MCP server 'demo'." in capsys.readouterr().out
    cli_main(["mcp", "disconnect", "demo"])
    assert "Disconnected MCP server 'demo'." in capsys.readouterr().out
    cli_main(["mcp", "remove", "demo"])
    assert "Removed MCP server 'demo'." in capsys.readouterr().out
    assert fake.calls == [
        (
            "add",
            {
                "name": "demo",
                "transport": "stdio",
                "scope": "service",
                "startup": "lazy",
                "command": "uv",
                "args": ["run", "server.py"],
            },
        ),
        ("connect", "demo"),
        ("disconnect", "demo"),
        ("remove", "demo"),
    ]
    for arguments in (
        ["add", "x", "--transport", "stdio"],
        ["add", "x", "--transport", "http", "--command", "x"],
        [
            "add",
            "x",
            "--transport",
            "stdio",
            "--command",
            "x",
            "--base-url",
            "http://x",
        ],
        [
            "add",
            "x",
            "--transport",
            "stdio",
            "--command",
            "x",
            "--arg",
            "a",
            "--args",
            "b",
        ],
    ):
        with pytest.raises(SystemExit) as caught:
            mcp_cli.main(arguments)
        assert caught.value.code == 2


def test_cli_list_status_and_tools_output(monkeypatch, capsys):
    fake = _FakeClient()
    _patch_client(monkeypatch, fake)
    cli_main(["mcp", "list", "--json"])
    assert json.loads(capsys.readouterr().out) == {
        "servers": [
            {
                "name": "demo",
                "scope": "service",
                "startup": "lazy",
                "transport": "stdio",
                "status": "connected",
                "tool_count": 1,
            }
        ]
    }
    cli_main(["mcp", "list"])
    output = capsys.readouterr().out
    assert "NAME\tSCOPE\tSTARTUP\tTRANSPORT\tSTATUS\tTOOLS" in output
    assert "demo\tservice\tlazy\tstdio\tconnected\t1" in output
    cli_main(["mcp", "status", "demo"])
    assert "name: demo" in capsys.readouterr().out
    cli_main(
        [
            "mcp",
            "tools",
            "demo",
            "--workspace-id",
            "w",
            "--thread-id",
            "t",
            "--json",
        ]
    )
    assert json.loads(capsys.readouterr().out) == {
        "server": "demo",
        "tools": [{"name": "add", "description": "Add"}],
    }
    assert fake.calls[-1] == ("tools", "demo", "w", "t")


def test_cli_reports_service_errors_with_json_or_stderr(monkeypatch, capsys):
    fake = _FakeClient(fail=AgentServiceHTTPError("MCP disabled", status_code=403))
    _patch_client(monkeypatch, fake)
    with pytest.raises(SystemExit) as caught:
        cli_main(["mcp", "list", "--json"])
    assert caught.value.code == 1
    assert json.loads(capsys.readouterr().out) == {"error": "MCP disabled"}
    with pytest.raises(SystemExit) as caught:
        cli_main(["mcp", "list"])
    assert caught.value.code == 1
    assert "Error: MCP disabled" in capsys.readouterr().err


def test_manifest_explicit_mcp_admin_opt_in(tmp_path):
    config = tmp_path / "config.toml"
    config.write_text(
        "[defaults]\nagent='worker'\n"
        "[agents.worker]\nfactory='tests.test_local_service_runner:local_factory'\n"
    )
    assert load_service_manifest(config).mcp_admin is False
    config.write_text(config.read_text() + "[mcp]\nadmin = true\n")
    assert load_service_manifest(config).mcp_admin is True
    config.write_text(
        config.read_text().replace("admin = true", "admin = true\nother = 1")
    )
    with pytest.raises(ValueError):
        load_service_manifest(config)


class _SchemaRegistry(_Registry):
    def list(self):
        return [
            {
                **super().list()[0],
                "schema_cache": True,
                "schema_ttl": 120.5,
                "idle_timeout": 15,
                "command": "should-not-leak",
            }
        ]


@pytest.mark.asyncio
async def test_schema_cache_status_fields_are_sanitized_and_defaults_omitted():
    registry = _SchemaRegistry()
    app = _app(registry, admin=True)
    async with asgi_client(app) as client:
        status = await client.get("/v1/mcp/servers/demo", headers=_AUTH)
        assert status.status_code == 200
        assert status.json()["schema_cache"] is True
        assert status.json()["schema_ttl"] == 120.5
        assert status.json()["idle_timeout"] == 15
        assert "should-not-leak" not in status.text
        listed = await client.get("/v1/mcp/servers", headers=_AUTH)
        assert listed.json()["servers"][0]["schema_cache"] is True
        assert listed.json()["servers"][0]["schema_ttl"] == 120.5


@pytest.mark.asyncio
async def test_schema_cache_add_options_and_ttl_validation():
    registry = _Registry()
    app = _app(registry, admin=True)
    async with asgi_client(app) as client:
        added = await client.post(
            "/v1/mcp/servers",
            headers=_AUTH,
            json={
                "name": "cached",
                "transport": "stdio",
                "command": "x",
                "schema_cache": True,
                "schema_ttl": 30.5,
                "idle_timeout": 120,
            },
        )
        assert added.status_code == 204
        assert registry.calls[-1] == (
            "add",
            {
                "name": "cached",
                "transport": "stdio",
                "command": "x",
                "scope": "service",
                "startup": "lazy",
                "schema_cache": True,
                "schema_ttl": 30.5,
                "idle_timeout": 120,
            },
        )
        for ttl in (0, -1, "bad"):
            response = await client.post(
                "/v1/mcp/servers",
                headers=_AUTH,
                json={
                    "name": "bad",
                    "transport": "stdio",
                    "command": "x",
                    "schema_ttl": ttl,
                },
            )
            assert response.status_code == 422
    assert len(registry.calls) == 1


def test_cli_schema_cache_options_and_status_output(monkeypatch, capsys):
    class _StatusFakeClient(_FakeClient):
        async def mcp_server(self, name):
            return {
                **(await self.mcp_servers())[0],
                "schema_cache": True,
                "schema_ttl": 45.0,
            }

    fake = _StatusFakeClient()
    _patch_client(monkeypatch, fake)
    cli_main(
        [
            "mcp",
            "add",
            "demo",
            "--command",
            "x",
            "--schema-cache",
            "--schema-ttl",
            "45",
            "--idle-timeout",
            "5",
            "--json",
        ]
    )
    assert json.loads(capsys.readouterr().out) == {
        "name": "demo",
        "status": "added",
    }
    assert fake.calls[-1] == (
        "add",
        {
            "name": "demo",
            "transport": "stdio",
            "scope": "service",
            "startup": "lazy",
            "command": "x",
            "schema_cache": True,
            "schema_ttl": 45.0,
            "idle_timeout": 5,
        },
    )
    cli_main(["mcp", "status", "demo"])
    output = capsys.readouterr().out
    assert "schema_cache: True" in output
    assert "schema_ttl: 45.0" in output
    cli_main(["mcp", "status", "demo", "--json"])
    status = json.loads(capsys.readouterr().out)
    assert status["schema_cache"] is True
    assert status["schema_ttl"] == 45.0
    for ttl in ("0", "-1", "nan", "inf", "nope"):
        with pytest.raises(SystemExit) as caught:
            mcp_cli.main(["add", "demo", "--command", "x", "--schema-ttl", ttl])
        assert caught.value.code == 2
