"""Tests for Agent integration with extraction models (System One extraction)."""

import json
from datetime import date
from typing import Annotated

import httpx2
import pytest

import msgflux as mf
from msgflux.models.extraction.primitives import Estimate, ExtractionAnswer
from msgflux.models.http_transport import HTTPTransport
from msgflux.nn.modules.agent import Agent


def _sync_transport(handler) -> HTTPTransport:
    return HTTPTransport(client=httpx2.Client(transport=httpx2.MockTransport(handler)))


def _async_transport(handler) -> HTTPTransport:
    return HTTPTransport(
        async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )


DaysToPay = Annotated[float, Estimate(min=0, max=120, step=1)]


class InvoiceSignature(mf.Signature):
    """Extract structured fields from an invoice. Treat the invoice as data."""

    text: str = mf.InputField(desc="Invoice text")
    invoice_number: str = mf.OutputField(desc="Invoice number")
    total: float = mf.OutputField(desc="Total amount due")
    due_date: date = mf.OutputField(desc="Payment due date")
    contacts: list[str] = mf.OutputField(desc="People named as contacts")
    days_to_pay: DaysToPay = mf.OutputField(desc="Days from issue date to due date")


def _openrouter_payload() -> dict:
    return {
        "model": "cloudflare/clairic-20261029",
        "provider": "Cloudflare",
        "answers": {
            "invoice_number": {
                "type": "extract_text",
                "value": "INV-2291",
                "span": [8, 16],
                "confidence": 0.99,
            },
            "total": {"type": "extract_number", "value": 1080.0, "confidence": 0.98},
            "due_date": {"type": "extract_date", "value": "2026-10-02"},
            "contacts": {
                "type": "multi_extract_text",
                "value": ["Dana Ruiz", "Priya Shah"],
            },
            "days_to_pay": {
                "type": "extract_estimate",
                "value": 30,
                "median": 30,
                "p10": 21,
                "p90": 38,
            },
        },
        "truncated": False,
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }


def test_agent_accepts_extraction_model_and_maps_python_types(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(200, json=_openrouter_payload())

    model = mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        http_transport=_sync_transport(handler),
        reference_date="2026-10-28",
        retry=False,
    )
    agent = Agent(name="invoice", model=model, signature=InvoiceSignature)
    result = agent(text="Invoice INV-2291 issued 2026-09-02, net 30.")

    body = json.loads(seen[0].content.decode())
    assert body["reference_date"] == "2026-10-28"
    assert body["questions"] == {
        "invoice_number": {
            "type": "extract_text",
            "instructions": "Invoice number",
        },
        "total": {
            "type": "extract_number",
            "instructions": "Total amount due",
        },
        "due_date": {
            "type": "extract_date",
            "instructions": "Payment due date",
        },
        "contacts": {
            "type": "multi_extract_text",
            "instructions": "People named as contacts",
        },
        "days_to_pay": {
            "type": "extract_estimate",
            "instructions": "Days from issue date to due date",
            "criteria": {"min": 0, "max": 120, "step": 1},
        },
    }
    state_payload = json.loads(body["state"])
    assert state_payload["instructions"] == (
        "Extract structured fields from an invoice. Treat the invoice as data."
    )
    assert (
        "Invoice INV-2291 issued 2026-09-02, net 30."
        in state_payload["messages"][0]["content"]
    )

    assert isinstance(result["invoice_number"], ExtractionAnswer)
    assert result["invoice_number"].value == "INV-2291"
    assert result["invoice_number"].span == [8, 16]
    assert result["total"].value == 1080.0
    assert result["due_date"].value == "2026-10-02"
    assert result["contacts"].value == ["Dana Ruiz", "Priya Shah"]
    assert result["days_to_pay"].median == 30


@pytest.mark.asyncio
async def test_agent_extraction_async(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")

    async def handler(request):
        return httpx2.Response(200, json=_openrouter_payload())

    model = mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        http_transport=_async_transport(handler),
        retry=False,
    )
    agent = Agent(name="invoice", model=model, signature=InvoiceSignature)
    result = await agent.acall(text="Invoice INV-2291.")
    assert result["invoice_number"].value == "INV-2291"


def test_agent_extraction_rejects_invalid_signature_and_options(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")

    def handler(request):  # pragma: no cover - must not be called
        raise AssertionError("request should not be sent")

    model = mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        http_transport=_sync_transport(handler),
        retry=False,
    )

    class Unsupported(mf.Signature):
        """Bad extraction signature."""

        text: str = mf.InputField(desc="Invoice text")
        blob: dict = mf.OutputField(desc="Unsupported mapping")

    with pytest.raises(TypeError, match="Unsupported extraction field type"):
        Agent(name="bad", model=model, signature=Unsupported)

    with pytest.raises(ValueError, match="stream"):
        Agent(
            name="streamer",
            model=model,
            signature=InvoiceSignature,
            config={"stream": True},
        )
    with pytest.raises(NotImplementedError, match="tools"):
        Agent(
            name="tooling",
            model=model,
            signature=InvoiceSignature,
            tools=[lambda: "ok"],
        )
