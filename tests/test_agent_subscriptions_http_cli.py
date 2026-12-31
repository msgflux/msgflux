"""Focused HTTP and CLI contracts for agent subscriptions."""

import json

import httpx2
import msgspec
import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from msgflux.runtime.service.http import (
    AgentServiceClient,
    AgentServiceHTTPError,
    create_service_app,
)
from msgflux.runtime.service.local import cli
from msgflux.runtime.service import AgentService, SQLiteServiceStore


@pytest.mark.asyncio
async def test_cli_http_agent_subscription_roundtrip(capsys):
    service = AgentService(store=SQLiteServiceStore())
    service.register("reviewer", lambda thread: None)
    app = create_service_app(service, token="secret")
    transport = httpx2.ASGITransport(app=app)
    try:
        async with httpx2.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            client = AgentServiceClient("http://test", token="secret", client=http)

            async def invoke(*argv):
                args = _parse_agents([*argv, "--json"])
                await cli._agents_operation(client, args)
                return json.loads(capsys.readouterr().out)

            created = await invoke(
                "subscribe",
                "reviewer",
                "--server",
                "board",
                "--event",
                "messages",
                "--arguments",
                '{"agent":"reviewer"}',
                "--routing",
                "conversation",
                "--conversation-key",
                "data.id",
            )
            assert created["routing"] == "conversation"
            assert created["arguments"] == {"agent": "reviewer"}
            listed = await invoke("subscriptions", "reviewer")
            sid = created["subscription_id"]
            assert listed["subscriptions"][0]["subscription_id"] == sid
            assert listed["subscriptions"][0]["conversation_key"] == "data.id"
            with pytest.raises(AgentServiceHTTPError):
                await client.unsubscribe_agent("other", sid)
            removed = await invoke("unsubscribe", "reviewer", "--subscription-id", sid)
            assert removed["status"] == "unsubscribed"
            assert not await client.list_agent_subscriptions("reviewer")
            with pytest.raises(AgentServiceHTTPError):
                await client.subscribe_agent(
                    "reviewer", server="board", event="messages", conversation_key="bad"
                )
    finally:
        await service.aclose()
        service.store.close()


def _parse_agents(argv):
    args = cli._parser("agents").parse_args(argv)
    cli._validate_options(args)
    return args


def test_cli_parses_agent_subscription_options():
    args = _parse_agents(
        [
            "subscribe",
            "reviewer",
            "--server",
            "board",
            "--event",
            "messages",
            "--source",
            "mcp",
            "--arguments",
            '{"channel": "reviews"}',
            "--filters",
            '{"type": "comment"}',
            "--once",
            "--expires-at",
            "1234.5",
            "--event-ttl",
            "60",
            "--min-interval",
            "2.5",
            "--routing",
            "conversation",
            "--conversation-key",
            "data.thread",
            "--json",
        ]
    )
    assert args.resource == "agents" and args.action == "subscribe"
    assert args.agent_id == "reviewer"
    assert args.server == "board" and args.event == "messages"
    assert args.arguments == {"channel": "reviews"}
    assert args.filters == {"type": "comment"}
    assert args.once is True
    assert args.expires_at == 1234.5
    assert args.event_ttl == 60.0
    assert args.min_interval == 2.5
    assert args.routing == "conversation"
    assert args.conversation_key == "data.thread"
    assert args.json is True


@pytest.mark.parametrize(
    "argv, message",
    [
        (["subscribe", "reviewer"], "agents subscribe requires a non-empty --server"),
        (
            ["subscribe", "reviewer", "--server", "board"],
            "agents subscribe requires a non-empty --event",
        ),
        (
            [
                "subscribe",
                "reviewer",
                "--server",
                "board",
                "--event",
                "messages",
                "--conversation-key",
                " ",
            ],
            "--conversation-key must be a non-empty string",
        ),
        (
            ["subscriptions", "reviewer", "--server", "board"],
            "--server is only accepted with agents subscribe",
        ),
        (
            [
                "subscribe",
                "reviewer",
                "--server",
                "board",
                "--event",
                "messages",
                "--conversation-key",
                "data.thread",
                "--once",
            ],
            None,
        ),
        (
            ["unsubscribe", "reviewer"],
            "agents unsubscribe requires a non-empty --subscription-id",
        ),
        (
            ["subscriptions", "reviewer", "--subscription-id", "sub-1"],
            "--subscription-id is only accepted with agents unsubscribe",
        ),
        (
            [
                "subscribe",
                "reviewer",
                "--server",
                "board",
                "--event",
                "messages",
                "--routing",
                "conversation",
            ],
            None,
        ),
        (["subscribe"], "agents subscribe requires exactly one AGENT_ID"),
    ],
)
def test_cli_rejects_invalid_agent_subscription_options(argv, message):
    if message is None:
        args = _parse_agents(argv)
        assert args.action == "subscribe"
        return
    with pytest.raises(SystemExit, match=message):
        _parse_agents(argv)


@pytest.mark.parametrize(
    "argv, action",
    [
        (
            ["subscribe", "reviewer", "--server", "s", "--event", "e"],
            "subscribe",
        ),
        (["subscriptions", "reviewer"], "subscriptions"),
        (
            ["unsubscribe", "reviewer", "--subscription-id", "sub-1"],
            "unsubscribe",
        ),
    ],
)
def test_cli_main_routes_agent_subscription_actions(monkeypatch, argv, action):
    captured = []

    async def fake_run_operation(args):
        captured.append((args.resource, args.action, args.agent_id))

    monkeypatch.setattr(cli, "_run_operation", fake_run_operation)
    cli._main(argv, resource="agents")
    assert captured == [("agents", action, "reviewer")]
