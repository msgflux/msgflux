"""Delivery and agent activity administration CLI contracts."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import msgspec
import pytest

from msgflux import cli as root_cli
from msgflux.runtime.service.local import cli


from msgflux.runtime.service import DeliveryInfo, AgentDeliveryStatus


def _delivery(**overrides):
    values = {
        "delivery_id": "delivery-1",
        "thread_id": "thread-1",
        "agent_id": "reviewer",
        "source": "mcp",
        "status": "dead_letter",
        "attempts": 2,
        "available_at": 100.0,
        "expires_at": None,
        "next_attempt": 200.0,
        "last_error": "boom\\n\\x1b[31m",
        "run_id": None,
        "updated_at": 150.0,
    }
    values.update(overrides)
    return DeliveryInfo(**values)


def _status(**overrides):
    values = {
        "agent_id": "reviewer",
        "active_runs": 1,
        "subscriptions": 2,
        "retrying": 1,
        "pending": 3,
        "dead_letters": 1,
        "last_activity": 123.5,
    }
    values.update(overrides)
    return AgentDeliveryStatus(**values)


def _parse(resource, argv):
    args = cli._parser(resource).parse_args(argv)
    cli._validate_options(args)
    return args


def _agents(argv):
    return _parse("agents", argv)


def _deliveries(argv):
    return _parse("deliveries", argv)


@pytest.mark.parametrize(
    "resource,argv,message",
    [
        ("deliveries", ["inspect"], "exactly one DELIVERY_ID"),
        ("deliveries", ["inspect", "d1", "extra"], "exactly one DELIVERY_ID"),
        ("deliveries", ["retry"], "exactly one DELIVERY_ID"),
        ("deliveries", ["list", "d1"], "does not accept a DELIVERY_ID"),
        ("deliveries", ["list", "--limit", "0"], "between 1 and 200"),
        ("deliveries", ["list", "--limit", "201"], "between 1 and 200"),
        ("deliveries", ["inspect", "d1", "--limit", "5"], "deliveries list"),
        ("deliveries", ["inspect", "d1", "--failed"], "deliveries list"),
        ("agents", ["status", "reviewer"], "does not accept an AGENT_ID"),
        ("agents", ["activity"], "exactly one AGENT_ID"),
        ("agents", ["activity", "reviewer", "--limit", "201"], "between 1 and 200"),
    ],
)
def test_delivery_cli_arguments_are_validated(resource, argv, message):
    with pytest.raises(SystemExit, match=message):
        cli.main(argv, resource=resource)


def test_delivery_cli_parses_commands_and_options():
    args = _deliveries(["list", "--failed", "--limit", "10", "--json"])
    assert args.resource == "deliveries" and args.action == "list"
    assert args.failed is True and args.limit == 10 and args.json is True

    args = _deliveries(["inspect", "d1"])
    assert args.action == "inspect" and args.delivery_id == "d1"

    args = _deliveries(["retry", "d1", "--json"])
    assert args.action == "retry" and args.delivery_id == "d1"
    assert args.json is True

    args = _agents(["status", "--json"])
    assert args.action == "status" and args.agent_id is None

    args = _agents(["activity", "reviewer", "--limit", "3", "--json"])
    assert args.action == "activity" and args.agent_id == "reviewer"
    assert args.limit == 3 and args.json is True


@pytest.mark.asyncio
async def test_deliveries_list_json_and_human_output(capsys):
    record = _delivery()
    client = SimpleNamespace(
        list_deliveries=AsyncMock(return_value=(record,)),
    )
    args = _deliveries(["list", "--failed", "--limit", "7", "--json"])
    await cli._deliveries_operation(client, args)
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"deliveries": [msgspec.to_builtins(record)]}
    client.list_deliveries.assert_awaited_once_with(failed=True, limit=7)

    args = _deliveries(["list"])
    await cli._deliveries_operation(client, args)
    out = capsys.readouterr().out
    assert "DELIVERY_ID" in out and "THREAD_ID" in out
    assert "delivery-1" in out and "dead_letter" in out
    client.list_deliveries.assert_awaited_with(failed=False, limit=50)

    client.list_deliveries.return_value = ()
    await cli._deliveries_operation(client, args)
    assert capsys.readouterr().out == "No deliveries.\n"


@pytest.mark.asyncio
async def test_deliveries_inspect_and_retry_output(capsys):
    record = _delivery(
        last_error="line one\\nline two\\x1b[0m",
    )
    retried = _delivery(status="pending", attempts=3, next_attempt=None)
    client = SimpleNamespace(
        inspect_delivery=AsyncMock(return_value=record),
        retry_delivery=AsyncMock(return_value=retried),
    )
    args = _deliveries(["inspect", "delivery-1", "--json"])
    await cli._deliveries_operation(client, args)
    assert json.loads(capsys.readouterr().out) == msgspec.to_builtins(record)
    client.inspect_delivery.assert_awaited_once_with("delivery-1")

    args = _deliveries(["inspect", "delivery-1"])
    await cli._deliveries_operation(client, args)
    out = capsys.readouterr().out
    assert "Delivery: delivery-1" in out and "Last error: line one" in out
    assert "\\nline two\\x1b[0m" in out
    assert "\x1b" not in out

    args = _deliveries(["retry", "delivery-1", "--json"])
    await cli._deliveries_operation(client, args)
    assert json.loads(capsys.readouterr().out) == msgspec.to_builtins(retried)
    client.retry_delivery.assert_awaited_once_with("delivery-1")

    args = _deliveries(["retry", "delivery-1"])
    await cli._deliveries_operation(client, args)
    out = capsys.readouterr().out
    assert "delivery-1" in out and "status=pending" in out


@pytest.mark.asyncio
async def test_agents_status_and_activity_outputs(capsys):
    status = _status()
    record = _delivery(status="delivered")
    client = SimpleNamespace(
        agents_status=AsyncMock(return_value=(status,)),
        agent_activity=AsyncMock(return_value=(record,)),
    )
    args = _agents(["status", "--json"])
    await cli._agents_operation(client, args)
    assert json.loads(capsys.readouterr().out) == {
        "agents": [msgspec.to_builtins(status)]
    }
    client.agents_status.assert_awaited_once_with()

    args = _agents(["status"])
    await cli._agents_operation(client, args)
    out = capsys.readouterr().out
    assert "AGENT" in out and "DEAD_LETTERS" in out and "reviewer" in out

    args = _agents(["activity", "reviewer", "--limit", "5", "--json"])
    await cli._agents_operation(client, args)
    assert json.loads(capsys.readouterr().out) == {
        "deliveries": [msgspec.to_builtins(record)]
    }
    client.agent_activity.assert_awaited_once_with("reviewer", limit=5)

    args = _agents(["activity", "reviewer"])
    await cli._agents_operation(client, args)
    out = capsys.readouterr().out
    assert "delivery-1" in out and "reviewer" in out
    client.agent_activity.assert_awaited_with("reviewer", limit=50)


def test_top_level_cli_dispatches_deliveries(monkeypatch):
    captured = []

    def fake_main(argv, *, resource="service"):
        captured.append((argv, resource))

    monkeypatch.setattr(
        "msgflux.runtime.service.local.cli.main",
        fake_main,
    )
    assert root_cli._dispatch_administration(["deliveries", "list", "--json"])
    assert captured == [(["list", "--json"], "deliveries")]


@pytest.mark.parametrize(
    "resource,argv",
    [
        ("deliveries", ["list", "--failed"]),
        ("deliveries", ["inspect", "d"]),
        ("deliveries", ["retry", "d"]),
        ("agents", ["status"]),
        ("agents", ["activity", "reviewer"]),
    ],
)
def test_admin_actions_reach_live_service(resource, argv):
    with patch.object(cli, "_run_operation", new=AsyncMock()) as operation:
        assert root_cli._dispatch_administration([resource, *argv, "--json"])
        operation.assert_awaited_once()
        args = operation.await_args.args[0]
        assert args.resource == resource and args.action == argv[0]
