"""Scheduled thread steering over HTTP and the local CLI."""

from dataclasses import dataclass
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from msgflux.runtime.service.delivery import ThreadDelivery
from msgflux.runtime.service.http import AgentServiceClient, create_service_app
from msgflux.runtime.service.local import cli


def _delivery(status="scheduled"):
    return ThreadDelivery(
        delivery_id="delivery-1",
        thread_id="thread-1",
        source="threads.steer",
        content="follow up",
        available_at=123.5,
        status=status,
    )


class _FakeService:
    def __init__(self):
        self.calls = []

    async def schedule_thread(self, thread_id, content, schedule):
        self.calls.append(("schedule", thread_id, content, schedule))
        return _delivery()

    async def list_schedules(self, thread_id):
        self.calls.append(("list", thread_id))
        return (_delivery(),)

    async def cancel_schedule(self, thread_id, delivery_id):
        self.calls.append(("cancel", thread_id, delivery_id))
        return _delivery("cancelled")


@pytest.mark.asyncio
async def test_http_schedule_list_cancel_roundtrip():
    httpx2 = pytest.importorskip("httpx2")
    pytest.importorskip("opentelemetry.instrumentation.asgi")
    service = _FakeService()
    app = create_service_app(service, token="secret")
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://test"
    ) as http:
        client = AgentServiceClient("http://test", token="secret", client=http)
        created = await client.schedule_thread("thread-1", "follow up", "10m")
        assert created == _delivery()
        listed = await client.list_schedules("thread-1")
        assert listed == (_delivery(),)
        cancelled = await client.cancel_schedule("thread-1", "delivery-1")
        assert cancelled.status == "cancelled"
        with pytest.raises(ValueError, match="content"):
            await client.schedule_thread("thread-1", "  ", "10m")
        with pytest.raises(ValueError, match="schedule"):
            await client.schedule_thread("thread-1", "hello", "")
    assert service.calls == [
        ("schedule", "thread-1", "follow up", "10m"),
        ("list", "thread-1"),
        ("cancel", "thread-1", "delivery-1"),
    ]


@pytest.mark.parametrize(
    "args, message",
    [
        (["schedules"], "requires list or cancel"),
        (["schedules", "show", "t"], "requires list or cancel"),
        (["schedules", "list"], "exactly one THREAD_ID"),
        (["schedules", "list", "t", "extra"], "exactly one THREAD_ID"),
        (["schedules", "cancel", "t"], "THREAD_ID and DELIVERY_ID"),
        (["ls", "--schedule", "10m"], "only accepted with threads steer"),
        (
            ["steer", "t", "-m", "hello", "--schedule", " "],
            "non-empty delay or ISO timestamp",
        ),
        (["steer", "t", "r", "-m", "hello"], "exactly one THREAD_ID"),
    ],
)
def test_scheduled_cli_arguments_are_validated(args, message):
    with pytest.raises(SystemExit, match=message):
        cli.main(args, resource="threads")


def test_cli_parses_scheduled_steer_and_nested_schedule_commands():
    with patch.object(cli, "_run_operation", new=AsyncMock()) as run:
        cli.main(
            ["steer", "thread-1", "follow up", "--schedule", "10m", "--json"],
            resource="threads",
        )
        args = run.await_args.args[0]
        assert (args.action, args.message, args.schedule, args.run_id) == (
            "steer",
            "follow up",
            "10m",
            None,
        )

        cli.main(["schedules", "list", "thread-1"], resource="threads")
        args = run.await_args.args[0]
        assert (args.action, args.thread_id, args.run_id) == (
            "schedules-list",
            "thread-1",
            None,
        )

        cli.main(
            ["schedules", "cancel", "thread-1", "delivery-1", "--json"],
            resource="threads",
        )
        args = run.await_args.args[0]
        assert (args.action, args.thread_id, args.run_id, args.json) == (
            "schedules-cancel",
            "thread-1",
            "delivery-1",
            True,
        )
    assert run.await_count == 3


@pytest.mark.asyncio
async def test_cli_schedule_outputs_json_and_routes_through_schedule_method(capsys):
    client = SimpleNamespace(
        schedule_thread=AsyncMock(return_value=_delivery()),
        steer_thread=AsyncMock(),
    )
    args = SimpleNamespace(
        thread_id="thread-1",
        message="follow up",
        schedule="10m",
        json=True,
    )
    await cli._steer_thread(client, args)
    payload = json.loads(capsys.readouterr().out)
    assert payload["delivery_id"] == "delivery-1"
    assert payload["thread_id"] == "thread-1"
    assert payload["content"] == "follow up"
    assert payload["available_at"] == 123.5 and payload["status"] == "scheduled"
    client.schedule_thread.assert_awaited_once_with("thread-1", "follow up", "10m")
    client.steer_thread.assert_not_called()

    args.json = False
    await cli._steer_thread(client, args)
    out = capsys.readouterr().out
    assert "Scheduled delivery delivery-1" in out and "status=scheduled" in out


@pytest.mark.asyncio
async def test_cli_schedule_list_and_cancel_outputs(capsys):
    client = SimpleNamespace(
        list_schedules=AsyncMock(return_value=(_delivery(),)),
        cancel_schedule=AsyncMock(return_value=_delivery("cancelled")),
    )
    args = SimpleNamespace(thread_id="thread-1", json=True)
    await cli._list_schedules(client, args)
    assert json.loads(capsys.readouterr().out)["schedules"][0]["delivery_id"] == (
        "delivery-1"
    )

    args.json = False
    await cli._list_schedules(client, args)
    out = capsys.readouterr().out
    assert "DELIVERY_ID" in out and "delivery-1" in out and "follow up" in out

    client.list_schedules.return_value = ()
    await cli._list_schedules(client, args)
    assert capsys.readouterr().out == "No schedules.\n"

    cancel_args = SimpleNamespace(thread_id="thread-1", run_id="delivery-1", json=True)
    await cli._cancel_schedule(client, cancel_args)
    value = json.loads(capsys.readouterr().out)
    assert value["delivery_id"] == "delivery-1" and value["status"] == "cancelled"
    client.cancel_schedule.assert_awaited_once_with("thread-1", "delivery-1")

    cancel_args.json = False
    await cli._cancel_schedule(client, cancel_args)
    out = capsys.readouterr().out
    assert "Cancelled schedule delivery-1" in out and "status=cancelled" in out
