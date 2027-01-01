"""Exercise authenticated delivery administration against the real dispatcher."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest

pytest.importorskip("opentelemetry.instrumentation.asgi")

from msgflux.runtime.service import SQLiteServiceStore
from msgflux.runtime.service.http import AgentServiceClient, create_service_app
from tests.test_delivery_policy import _new
from tests.test_thread_delivery import _until


@pytest.mark.asyncio
async def test_deliveries_and_agent_status_over_http():
    service = _new(SQLiteServiceStore(), budget=1)
    await service.open_thread("a", thread_id="t")
    service._steer_thread = AsyncMock(side_effect=ValueError("no credentials"))
    item = await service.enqueue_delivery(
        "t", "secret", source="test", deduplication_key="id"
    )
    await _until(
        lambda: service.store.inspect_delivery(item.delivery_id).status == "dead_letter"
    )
    transport = httpx2.ASGITransport(app=create_service_app(service, token="test"))
    try:
        async with httpx2.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            assert (await http.get("/v1/deliveries")).status_code == 401
            client = AgentServiceClient("http://test", token="test", client=http)
            failed = await client.list_deliveries(failed=True)
            assert len(failed) == 1
            assert failed[0].delivery_id == item.delivery_id
            assert await client.inspect_delivery(item.delivery_id) == failed[0]
            assert (await client.agents_status())[0].dead_letters == 1
            assert await client.agent_activity("a", limit=1) == failed
            assert not await client.agent_activity("b")
            service._steer_thread = AsyncMock(
                return_value=SimpleNamespace(status="started", run_id="run")
            )
            assert (await client.retry_delivery(item.delivery_id)).status == "pending"
            await _until(
                lambda: (
                    service.store.inspect_delivery(item.delivery_id).status
                    == "delivered"
                )
            )
            assert not await client.list_deliveries(failed=True)
            assert (await client.list_deliveries())[0].run_id == "run"
            resp = await http.post(
                f"/v1/deliveries/{item.delivery_id}/retry",
                headers={"Authorization": "Bearer test"},
            )
            assert resp.status_code == 409
    finally:
        await service.aclose()
        service.store.close()
