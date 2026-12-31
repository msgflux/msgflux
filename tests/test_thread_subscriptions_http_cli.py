"""Focused HTTP and CLI contracts for thread subscriptions."""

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
from msgflux.runtime.service.subscriptions import ThreadSubscription


def _subscription(thread_id="thread-1", subscription_id="sub-1", **overrides):
    values = {
        "thread_id": thread_id,
        "subscription_id": subscription_id,
        "server": "github",
        "event": "issue",
        "source": "mcp",
        "arguments": None,
        "filters": None,
        "once": False,
        "expires_at": None,
        "event_ttl": None,
        "min_interval": 0.0,
    }
    values.update(overrides)
    return ThreadSubscription(**values)


class _SubscriptionService:
    def __init__(self):
        self.subscribe_calls = []
        self.list_calls = []
        self.unsubscribe_calls = []
        self.subscriptions = {}

    async def subscribe_thread(self, thread_id, **kwargs):
        self.subscribe_calls.append((thread_id, kwargs))
        record = ThreadSubscription(
            thread_id=thread_id,
            subscription_id=f"sub-{len(self.subscribe_calls)}",
            **kwargs,
        )
        self.subscriptions.setdefault(thread_id, []).append(record)
        return record

    async def list_thread_subscriptions(self, thread_id):
        self.list_calls.append(thread_id)
        return tuple(self.subscriptions.get(thread_id, ()))

    async def unsubscribe_thread(self, thread_id, subscription_id):
        self.unsubscribe_calls.append((thread_id, subscription_id))
        current = self.subscriptions.get(thread_id, [])
        for index, record in enumerate(current):
            if record.subscription_id == subscription_id:
                del current[index]
                return
        raise KeyError(subscription_id)


class _FailingSubscriptionService:
    async def subscribe_thread(self, thread_id, **kwargs):
        raise ValueError("invalid subscription filters")

    async def list_thread_subscriptions(self, thread_id):
        raise KeyError(thread_id)

    async def unsubscribe_thread(self, thread_id, subscription_id):
        raise KeyError(subscription_id)


@pytest.mark.asyncio
async def test_http_subscription_routes_and_client_roundtrip():
    service = _SubscriptionService()
    app = create_service_app(service, token="secret")
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
        client = AgentServiceClient("http://test", token="secret", client=http)

        created = await client.subscribe_thread(
            "thread-1",
            server="github",
            event="issue",
            source="mcp-registry",
            arguments={"repo": "msgflux/msgflux"},
            filters={"labels": ["bug"], "states": ["open"]},
            once=True,
            expires_at=1234.5,
            event_ttl=60.0,
            min_interval=2.5,
        )
        assert created.thread_id == "thread-1"
        assert created.subscription_id == "sub-1"
        assert created.server == "github" and created.event == "issue"
        assert created.status == "active"
        assert created.arguments == {"repo": "msgflux/msgflux"}
        assert created.filters == {"labels": ["bug"], "states": ["open"]}
        assert created.once is True and created.expires_at == 1234.5
        assert created.event_ttl == 60.0 and created.min_interval == 2.5
        assert service.subscribe_calls == [
            (
                "thread-1",
                {
                    "server": "github",
                    "event": "issue",
                    "source": "mcp-registry",
                    "arguments": {"repo": "msgflux/msgflux"},
                    "filters": {"labels": ["bug"], "states": ["open"]},
                    "once": True,
                    "expires_at": 1234.5,
                    "event_ttl": 60.0,
                    "min_interval": 2.5,
                    "coalesce": None,
                },
            )
        ]

        defaults = await client.subscribe_thread(
            "thread-1", server="github", event="comment"
        )
        assert defaults.source == "mcp" and defaults.min_interval == 0.0
        assert service.subscribe_calls[-1][1] == {
            "server": "github",
            "event": "comment",
            "source": "mcp",
            "arguments": None,
            "filters": None,
            "once": False,
            "expires_at": None,
            "event_ttl": None,
            "min_interval": 0.0,
            "coalesce": None,
        }

        listed = await client.list_thread_subscriptions("thread-1")
        assert listed == (created, defaults)
        response = await http.get(
            "/v1/threads/thread-1/subscriptions",
            headers={"Authorization": "Bearer secret"},
        )
        assert response.status_code == 200
        assert response.json() == {
            "subscriptions": [
                msgspec.to_builtins(created),
                msgspec.to_builtins(defaults),
            ]
        }

        await client.unsubscribe_thread("thread-1", created.subscription_id)
        assert service.unsubscribe_calls == [("thread-1", "sub-1")]
        assert await client.list_thread_subscriptions("thread-1") == (defaults,)


@pytest.mark.asyncio
async def test_http_subscription_routes_strict_validation_and_error_mapping():
    service = _SubscriptionService()
    app = create_service_app(service, token="secret")
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
        unauthorized = await http.post(
            "/v1/threads/thread-1/subscriptions",
            json={"server": "github", "event": "issue"},
        )
        assert unauthorized.status_code == 401
        assert service.subscribe_calls == []

        headers = {"Authorization": "Bearer secret"}
        for body in (
            {"server": "github", "event": "issue", "unknown": True},
            {"server": "github"},
            {"server": "github", "event": "issue", "once": "yes"},
            {"server": "github", "event": "issue", "arguments": []},
        ):
            response = await http.post(
                "/v1/threads/thread-1/subscriptions", headers=headers, json=body
            )
            assert response.status_code == 422
            assert response.json()["code"] == "invalid_request"
        assert service.subscribe_calls == []

    failing = _FailingSubscriptionService()
    failing_app = create_service_app(failing, token="secret")
    transport = httpx2.ASGITransport(app=failing_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
        client = AgentServiceClient("http://test", token="secret", client=http)
        with pytest.raises(AgentServiceHTTPError) as subscribe_error:
            await client.subscribe_thread("thread-1", server="github", event="issue")
        assert subscribe_error.value.status_code == 422
        assert subscribe_error.value.code == "invalid_request"
        with pytest.raises(AgentServiceHTTPError) as list_error:
            await client.list_thread_subscriptions("thread-1")
        assert list_error.value.status_code == 404
        assert list_error.value.code == "not_found"
        with pytest.raises(AgentServiceHTTPError) as delete_error:
            await client.unsubscribe_thread("thread-1", "missing")
        assert delete_error.value.status_code == 404
        assert delete_error.value.code == "not_found"


def _parse_threads(argv):
    args = cli._parser("threads").parse_args(argv)
    cli._validate_options(args)
    return args


def test_cli_parses_subscribe_options():
    args = _parse_threads(
        [
            "subscribe",
            "thread-1",
            "--server",
            "github",
            "--event",
            "issue",
            "--source",
            "mcp",
            "--arguments",
            '{"repo": "msgflux/msgflux"}',
            "--filters",
            '{"labels": ["bug"]}',
            "--once",
            "--expires-at",
            "1234.5",
            "--event-ttl",
            "60",
            "--min-interval",
            "2.5",
            "--json",
        ]
    )
    assert args.resource == "threads" and args.action == "subscribe"
    assert args.thread_id == "thread-1"
    assert args.server == "github" and args.event == "issue"
    assert args.source == "mcp"
    assert args.arguments == {"repo": "msgflux/msgflux"}
    assert args.filters == {"labels": ["bug"]}
    assert args.once is True
    assert args.expires_at == 1234.5
    assert args.event_ttl == 60.0
    assert args.min_interval == 2.5
    assert args.json is True


class _FakeCliClient:
    def __init__(self, records=()):
        self.records = list(records)
        self.subscribe_calls = []
        self.list_calls = []
        self.unsubscribe_calls = []

    async def subscribe_thread(self, thread_id, **kwargs):
        self.subscribe_calls.append((thread_id, kwargs))
        return _subscription(thread_id, **kwargs)

    async def list_thread_subscriptions(self, thread_id):
        self.list_calls.append(thread_id)
        return tuple(self.records)

    async def unsubscribe_thread(self, thread_id, subscription_id):
        self.unsubscribe_calls.append((thread_id, subscription_id))


@pytest.mark.asyncio
async def test_cli_thread_subscription_commands(capsys):
    record = _subscription()
    client = _FakeCliClient([record])

    args = _parse_threads(
        ["subscribe", "thread-1", "--server", "github", "--event", "issue"]
    )
    await cli._thread_operation(client, args)
    assert client.subscribe_calls == [
        (
            "thread-1",
            {
                "server": "github",
                "event": "issue",
                "source": "mcp",
                "arguments": None,
                "filters": None,
                "once": False,
                "expires_at": None,
                "event_ttl": None,
                "min_interval": 0.0,
            },
        )
    ]
    output = capsys.readouterr().out
    assert "Subscribed thread thread-1" in output and "sub-1" in output

    args = _parse_threads(
        ["subscribe", "thread-1", "--server", "github", "--event", "issue", "--json"]
    )
    await cli._thread_operation(client, args)
    assert json.loads(capsys.readouterr().out)["subscription_id"] == "sub-1"

    args = _parse_threads(["subscriptions", "thread-1", "--json"])
    await cli._thread_operation(client, args)
    assert json.loads(capsys.readouterr().out) == {
        "subscriptions": [msgspec.to_builtins(record)]
    }
    assert client.list_calls == ["thread-1"]

    args = _parse_threads(["subscriptions", "thread-1"])
    await cli._thread_operation(client, args)
    output = capsys.readouterr().out
    assert "sub-1" in output and "github" in output and "issue" in output

    empty_client = _FakeCliClient()
    args = _parse_threads(["subscriptions", "thread-1"])
    await cli._thread_operation(empty_client, args)
    assert capsys.readouterr().out == "No thread subscriptions.\n"

    args = _parse_threads(
        ["unsubscribe", "thread-1", "--subscription-id", "sub-1", "--json"]
    )
    await cli._thread_operation(client, args)
    assert json.loads(capsys.readouterr().out) == {
        "thread_id": "thread-1",
        "subscription_id": "sub-1",
        "status": "unsubscribed",
    }
    assert client.unsubscribe_calls == [("thread-1", "sub-1")]

    args = _parse_threads(["unsubscribe", "thread-1", "--subscription-id", "sub-1"])
    await cli._thread_operation(client, args)
    assert capsys.readouterr().out == (
        "Unsubscribed thread thread-1 from subscription sub-1.\n"
    )


@pytest.mark.parametrize(
    "argv, message",
    [
        (["subscribe", "thread-1"], "requires a non-empty --server"),
        (["subscribe", "thread-1", "--server", "s"], "requires a non-empty --event"),
        (
            ["subscribe", "thread-1", "--server", " ", "--event", "e"],
            "requires a non-empty --server",
        ),
        (
            [
                "subscribe",
                "thread-1",
                "--server",
                "s",
                "--event",
                "e",
                "--arguments",
                "{",
            ],
            "--arguments must be valid JSON",
        ),
        (
            [
                "subscribe",
                "thread-1",
                "--server",
                "s",
                "--event",
                "e",
                "--filters",
                "[]",
            ],
            "--filters must be a JSON object",
        ),
        (
            [
                "subscribe",
                "thread-1",
                "--server",
                "s",
                "--event",
                "e",
                "--expires-at",
                "nan",
            ],
            "--expires-at must be a finite number",
        ),
        (
            [
                "subscribe",
                "thread-1",
                "--server",
                "s",
                "--event",
                "e",
                "--event-ttl",
                "0",
            ],
            "--event-ttl must be positive",
        ),
        (
            [
                "subscribe",
                "thread-1",
                "--server",
                "s",
                "--event",
                "e",
                "--min-interval",
                "-1",
            ],
            "--min-interval must be non-negative",
        ),
        (
            [
                "subscribe",
                "thread-1",
                "--server",
                "s",
                "--event",
                "e",
                "--subscription-id",
                "s",
            ],
            "--subscription-id is only accepted with threads unsubscribe",
        ),
        (
            ["subscriptions", "thread-1", "--server", "s"],
            "--server is only accepted with threads subscribe",
        ),
        (
            ["unsubscribe", "thread-1"],
            "requires a non-empty --subscription-id",
        ),
        (
            ["unsubscribe", "thread-1", "--subscription-id", " "],
            "requires a non-empty --subscription-id",
        ),
        (
            ["unsubscribe", "thread-1", "--subscription-id", "s", "--once"],
            "--once is only accepted with threads subscribe",
        ),
        (["subscribe"], "requires exactly one THREAD_ID"),
    ],
)
def test_cli_rejects_invalid_subscription_options(argv, message):
    with pytest.raises(SystemExit, match=message):
        _parse_threads(argv)


@pytest.mark.parametrize(
    "argv, action",
    [
        (["subscribe", "thread-1", "--server", "s", "--event", "e"], "subscribe"),
        (["subscriptions", "thread-1"], "subscriptions"),
        (["unsubscribe", "thread-1", "--subscription-id", "sub-1"], "unsubscribe"),
    ],
)
def test_cli_main_routes_subscription_actions(monkeypatch, argv, action):
    captured = []

    async def fake_run_operation(args):
        captured.append((args.resource, args.action, args.thread_id))

    monkeypatch.setattr(cli, "_run_operation", fake_run_operation)
    cli._main(argv, resource="threads")
    assert captured == [("threads", action, "thread-1")]


def test_coalesce_cli_json():
    args = _parse_threads(
        [
            "subscribe",
            "thread-1",
            "--server",
            "ci",
            "--event",
            "result",
            "--coalesce",
            '{"window":"15s","strategy":"merge"}',
        ]
    )
    assert cli._subscription_options(args)["coalesce"] == {
        "window": "15s",
        "strategy": "merge",
    }
