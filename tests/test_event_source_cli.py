import asyncio
import json

import httpx2
import pytest

from msgflux import cli
from msgflux.runtime.service import EventPage, SQLiteServiceStore, SourceEvent
from msgflux.runtime.service.http import AgentServiceClient, create_service_app
from tests.test_sse_event_source import _send_sse_head, _SSEServer
from tests.test_thread_subscriptions import _service, _wait


def test_edit_inspect_and_redact(tmp_path, capsys):
    path = tmp_path / "config.toml"
    path.write_text('# keep\n[defaults]\nagent="demo"\n[agents.demo]\npreset="bot"\n')

    def run(*args):
        assert cli._dispatch_administration(
            ["events", *args, "--config", str(path), "--json"]
        )
        return json.loads(capsys.readouterr().out)

    assert run(
        "add",
        "orders",
        "--url",
        "https://example.org/secret",
        "--header-env",
        "Authorization=TOKEN",
    )["restart_required"]
    assert path.read_text().startswith("# keep")
    result = run("inspect", "orders")
    assert result == run("list")["sources"][0]
    assert result["headers"] == ["Authorization"]
    assert "secret" not in str(result) and "TOKEN" not in str(result)
    with pytest.raises(SystemExit):
        run("add", "orders", "--url", "https://example.org/other")
    assert "other" not in path.read_text()


@pytest.mark.asyncio
async def test_listen_is_independent_of_service(tmp_path, capsys):
    async def handler(reader, writer, headers):
        await _send_sse_head(writer)
        writer.write(b'id: x\nevent: build\ndata: {"result":42}\n\n')
        await writer.drain()
        await reader.read()

    async with _SSEServer(handler) as server:
        config = tmp_path / "config.toml"
        config.write_text(f'[event_sources.ci]\ntype="sse"\nurl="{server.url}"\n')
        await asyncio.wait_for(
            asyncio.to_thread(
                cli._dispatch_administration,
                [
                    "events",
                    "listen",
                    "ci",
                    "--event",
                    "build",
                    "--limit",
                    "1",
                    "--json",
                    "--config",
                    str(config),
                ],
            ),
            5,
        )
        result = json.loads(capsys.readouterr().out)
        assert result["data"] == {"result": 42}
        assert result["event_id"] == "x"


@pytest.mark.asyncio
async def test_status_is_authenticated_and_does_not_expose_payload():
    async def source(sub, cursor):
        yield EventPage((SourceEvent("id", 1, {"secret": True}),), "private")
        await asyncio.Event().wait()

    store = SQLiteServiceStore()
    service = _service(store)
    service.register_event_source("orders", source)
    try:
        await service.subscribe_thread(
            "t", source="orders", server="host", event="notice"
        )
        await _wait(lambda: service.enqueue_delivery.await_count)
        transport = httpx2.ASGITransport(app=create_service_app(service, token="test"))
        async with httpx2.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            assert (await http.get("/v1/events/status")).status_code == 401
            client = AgentServiceClient("http://test", token="test", client=http)
            result = await client.event_source_status()
            row = next(r for r in result if r.source == "orders")
            assert row.active == row.subscriptions == 1 and row.last_event
            assert "private" not in str(result) and "secret" not in str(result)
    finally:
        await service.aclose()
        store.close()
