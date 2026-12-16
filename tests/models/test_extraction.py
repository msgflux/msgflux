"""Tests for extraction (System One extraction class) models and providers."""

import json
from datetime import date, datetime, time, timedelta
from typing import Annotated, Literal

import httpx2
import msgspec
import pytest

import msgflux as mf
from msgflux.models.extraction.primitives import (
    Enum,
    Estimate,
    ExtractionAnswer,
    Forecast,
    List,
    Number,
    Object,
    Text,
    answer_from_payload,
    normalize_fields,
)
from msgflux.models.http_transport import HTTPTransport
from msgflux.models.registry import model_registry

TINY_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)
TINY_PDF = "data:application/pdf;base64,JVBERi0xLjQK"


def _sync_transport(handler) -> HTTPTransport:
    return HTTPTransport(client=httpx2.Client(transport=httpx2.MockTransport(handler)))


def _async_transport(handler) -> HTTPTransport:
    return HTTPTransport(
        async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )


def test_python_types_and_specs_normalize_to_field_payloads():
    fields = normalize_fields(
        {
            "invoice_number": str,
            "total": Number(unit="USD", decimals=2),
            "integer_count": int,
            "ratio": float,
            "paid": bool,
            "due_date": date,
            "due_at": datetime,
            "due_time": time,
            "lead_time": timedelta,
            "status": Literal["open", "closed"],
            "contacts": list[str],
            "scores": List(items="number", integer=True),
            "kind": Enum(values=["a", "b"], instructions="Kind"),
            "address": Object(
                properties={"city": Text(), "zip": str},
                instructions="Address",
            ),
            "days_to_pay": Estimate(min=0, max=120, step=1, unit="days"),
            "balance": Forecast(
                min=0,
                max=1000,
                horizon=4,
                interval="month",
            ),
        }
    )
    assert fields["invoice_number"] == {"type": "text"}
    assert fields["total"] == {
        "type": "number",
        "unit": "USD",
        "decimals": 2,
    }
    assert fields["integer_count"] == {"type": "number", "integer": True}
    assert fields["ratio"] == {"type": "number"}
    assert fields["paid"] == {"type": "boolean"}
    assert fields["due_date"] == {"type": "date"}
    assert fields["due_at"] == {"type": "datetime"}
    assert fields["due_time"] == {"type": "time"}
    assert fields["lead_time"] == {"type": "duration"}
    assert fields["status"] == {"type": "enum", "enum": ["open", "closed"]}
    assert fields["contacts"] == {"type": "list", "items": "text"}
    assert fields["scores"] == {
        "type": "list",
        "items": "number",
        "integer": True,
    }
    assert fields["kind"] == {
        "type": "enum",
        "instructions": "Kind",
        "enum": ["a", "b"],
    }
    assert fields["address"] == {
        "type": "object",
        "instructions": "Address",
        "properties": {"city": {"type": "text"}, "zip": {"type": "text"}},
    }
    assert fields["days_to_pay"] == {
        "type": "estimate",
        "min": 0,
        "max": 120,
        "step": 1,
        "unit": "days",
    }
    assert fields["balance"] == {
        "type": "forecast",
        "min": 0,
        "max": 1000,
        "horizon": 4,
        "interval": "month",
    }


def test_annotated_spec_uses_description_and_constraints():
    annotation = Annotated[
        float,
        Number(unit="USD", decimals=2),
        msgspec.Meta(description="Total due"),
    ]
    fields = normalize_fields({"total": annotation})
    assert fields["total"] == {
        "type": "number",
        "instructions": "Total due",
        "unit": "USD",
        "decimals": 2,
    }


@pytest.mark.parametrize(
    "factory, match",
    [
        (lambda: normalize_fields({}), "non-empty"),
        (lambda: normalize_fields({"bad name": str}), "field names"),
        (lambda: normalize_fields({"x": object()}), "Unsupported extraction"),
        (lambda: Estimate(min=0), "require `min` and `max`"),
        (lambda: Estimate(min=0, max=1, scale="sqrt"), "scale"),
        (
            lambda: Forecast(min=0, max=1, horizon=0, interval="day"),
            "horizon",
        ),
        (
            lambda: Forecast(min=0, max=1, horizon=2, interval="fortnight"),
            "interval",
        ),
        (Enum, "values"),
        (Object, "properties"),
        (lambda: List(items="object"), "List `items`"),
        (lambda: Number(decimals=7), "decimals"),
        (lambda: __import__("msgflux").Duration(unit="fortnights"), "unit"),
    ],
)
def test_extraction_spec_validation(factory, match):
    with pytest.raises((TypeError, ValueError), match=match):
        factory()


def test_extraction_answer_payload_normalizes_provider_types():
    answer = answer_from_payload(
        {
            "type": "extract_text",
            "value": "INV-1",
            "span": [0, 5],
            "p_null": 0.001,
            "confidence": 0.99,
            "source": "state",
        }
    )
    assert isinstance(answer, ExtractionAnswer)
    assert answer.type == "text"
    assert answer.value == "INV-1"
    assert answer.span == [0, 5]
    assert answer.p_null == 0.001
    assert answer.raw["type"] == "extract_text"

    list_answer = answer_from_payload(
        {
            "type": "multi_extract_text",
            "value": ["a", "b"],
            "spans": [[0, 1], None],
            "confidences": [0.9, 0.8],
        }
    )
    assert list_answer.type == "list"
    assert list_answer.value == ["a", "b"]
    assert list_answer.spans == [[0, 1], None]

    estimate_answer = answer_from_payload(
        {
            "type": "extract_estimate",
            "value": 30,
            "mean": 29.5,
            "median": 30,
            "p10": 21,
            "p90": 38,
        }
    )
    assert estimate_answer.type == "estimate"
    assert estimate_answer.value == 30
    assert estimate_answer.median == 30
    assert estimate_answer.p90 == 38


def test_extraction_providers_and_factory_are_registered():
    providers = set(model_registry["extraction"])
    assert providers == {"cloudflare", "openrouter"}
    assert "extraction" in mf.Model.model_types()
    model = mf.Model.extraction("openrouter/cloudflare/clairic")
    assert model.model_type == "extraction"
    assert model.provider == "openrouter"
    assert model.model_id == "cloudflare/clairic"


def test_openrouter_extraction_request_and_decode(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "id": "gen-dec-1",
                "model": "cloudflare/clairic-20261029",
                "provider": "Cloudflare",
                "answers": {
                    "invoice_number": {
                        "type": "extract_text",
                        "value": "INV-2291",
                        "span": [8, 16],
                        "confidence": 0.99,
                    },
                    "total": {
                        "type": "extract_number",
                        "value": 1080,
                        "span": [83, 88],
                        "confidence": 0.98,
                    },
                    "contacts": {
                        "type": "multi_extract_text",
                        "value": ["Dana Ruiz", "Priya Shah"],
                        "spans": [[54, 63], [65, 75]],
                        "confidences": [0.9, 0.8],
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
                "usage": {"input_tokens": 1299, "output_tokens": 37},
            },
        )

    model = mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(
        state=(
            "Invoice INV-2291 issued 2026-09-02, net 30. "
            "Contacts: Dana Ruiz, Priya Shah. Total $1080."
        ),
        fields={
            "invoice_number": str,
            "total": Number(decimals=2, unit="USD"),
            "contacts": list[str],
            "days_to_pay": Estimate(min=0, max=120, step=1),
        },
        reference_date="2026-10-28",
    )

    request = seen[0]
    assert request.url == "https://openrouter.ai/api/v1/decisions"
    assert request.headers["authorization"] == "Bearer or-key"
    assert request.headers["x-title"] == "msgflux"
    body = json.loads(request.content.decode())
    assert body["model"] == "cloudflare/clairic"
    assert body["reference_date"] == "2026-10-28"
    assert body["questions"] == {
        "invoice_number": {"type": "extract_text"},
        "total": {
            "type": "extract_number",
            "criteria": {"decimals": 2, "unit": "USD"},
        },
        "contacts": {"type": "multi_extract_text"},
        "days_to_pay": {
            "type": "extract_estimate",
            "criteria": {"min": 0, "max": 120, "step": 1},
        },
    }

    answers = response.consume()
    assert response.response_type == "extraction"
    assert answers["invoice_number"].value == "INV-2291"
    assert answers["invoice_number"].type == "text"
    assert answers["total"].value == 1080
    assert answers["contacts"].value == ["Dana Ruiz", "Priya Shah"]
    assert answers["days_to_pay"].median == 30
    assert response.metadata.usage.input_tokens == 1299
    assert response.metadata.model.resolved_model == "cloudflare/clairic-20261029"
    assert response.metadata.provider == "Cloudflare"
    assert response.metadata.truncated is False


@pytest.mark.asyncio
async def test_openrouter_extraction_async_and_state_serialization(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    seen = []

    async def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "cloudflare/clairic",
                "answers": {"total": {"type": "extract_number", "value": 10}},
                "usage": {"input_tokens": 5, "output_tokens": 0},
            },
        )

    model = mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        http_transport=_async_transport(handler),
        retry=False,
    )
    response = await model.acall(
        state={"invoice": "INV-1", "total": 10},
        fields={"total": float},
    )
    body = json.loads(seen[0].content.decode())
    assert body["state"] == '{"invoice": "INV-1", "total": 10}'
    assert response.consume()["total"].value == 10


def test_openrouter_extraction_media_assets_and_validation(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "cloudflare/clairic",
                "answers": {"total": {"type": "extract_number", "value": 10}},
            },
        )

    model = mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    model(
        state=[{"type": "image_url", "image_url": {"url": TINY_PNG}}],
        fields={"total": float},
    )
    body = json.loads(seen[0].content.decode())
    assert body["assets"] == {
        "asset-1": {
            "type": "image",
            "format": "png",
            "data_base64": TINY_PNG.split(";base64,", 1)[1],
        }
    }
    assert "state" not in body

    model(
        state=[{"type": "file", "file": {"file_data": TINY_PDF}}, "Read the total"],
        fields={"total": float},
    )
    body = json.loads(seen[1].content.decode())
    assert body["assets"]["asset-1"] == {
        "type": "document",
        "format": "pdf",
        "data_base64": "JVBERi0xLjQK",
    }
    assert body["state"] == "Read the total\nAssets: asset-1"

    with pytest.raises(ValueError, match="does not support"):
        model(state="x", fields={"flag": bool})
    with pytest.raises(ValueError, match="does not support"):
        model(
            state="x",
            fields={"rows": List(items=Object(properties={"name": str}))},
        )
    with pytest.raises(ValueError, match=r"remote URLs|data URLs"):
        model(
            state=[{"type": "image_url", "image_url": {"url": "https://x/y.png"}}],
            fields={"total": float},
        )
    with pytest.raises(ValueError, match="audio"):
        model(
            state=[
                {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
            ],
            fields={"total": float},
        )


def test_cloudflare_extraction_request_media_and_result_wrapper(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-key")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-123")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "result": {
                    "model": "clairic-27b",
                    "answers": {
                        "invoice_number": {
                            "type": "text",
                            "value": "INV-1",
                            "span": [0, 5],
                            "p_null": 0.001,
                            "confidence": 0.99,
                        },
                        "paid": {"type": "boolean", "value": True},
                        "days": {
                            "type": "estimate",
                            "value": 30,
                            "median": 30,
                            "p10": 20,
                            "p90": 40,
                        },
                    },
                    "truncated": False,
                    "state_text": "Invoice INV-1, 30 days.",
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 5,
                        "passes": 2,
                    },
                },
                "success": True,
            },
        )

    model = mf.Model.extraction(
        "cloudflare/@cf/cloudflare/clairic",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(
        state=[
            {"type": "image_url", "image_url": {"url": TINY_PNG}},
            {"type": "file", "file": {"file_data": TINY_PDF}},
            "Invoice INV-1, 30 days.",
        ],
        fields={
            "invoice_number": Text(min_length=2, max_length=20),
            "paid": bool,
            "days": Estimate(min=0, max=120, step=1),
        },
        reference_date="2026-10-28",
        extra_body={"options": {"include_quantiles": True}},
    )

    request = seen[0]
    assert (
        request.url
        == "https://api.cloudflare.com/client/v4/accounts/acc-123/ai/run/@cf/cloudflare/clairic"
    )
    assert request.headers["authorization"] == "Bearer cf-key"
    body = json.loads(request.content.decode())
    assert body["model"] == "clairic"
    assert body["fields"] == {
        "invoice_number": {
            "type": "text",
            "minLength": 2,
            "maxLength": 20,
        },
        "paid": {"type": "boolean"},
        "days": {"type": "estimate", "min": 0, "max": 120, "step": 1},
    }
    assert body["images"] == [TINY_PNG]
    assert body["documents"] == [TINY_PDF]
    assert body["state"] == "Invoice INV-1, 30 days."
    assert body["reference_date"] == "2026-10-28"
    assert body["options"] == {"include_quantiles": True}

    answers = response.consume()
    assert response.response_type == "extraction"
    assert answers["invoice_number"].value == "INV-1"
    assert answers["paid"].value is True
    assert answers["days"].median == 30
    assert response.metadata.model.resolved_model == "clairic-27b"
    assert response.metadata.truncated is False
    assert response.metadata.state_text == "Invoice INV-1, 30 days."
    assert response.metadata.usage.input_tokens == 100


def test_extraction_engine_validation_and_serialization(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc")

    def handler(request):  # pragma: no cover - must not be called
        raise AssertionError("request should not be sent")

    model = mf.Model.extraction(
        "openrouter/cloudflare/clairic",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    with pytest.raises(ValueError, match="`fields` mapping"):
        model(state="text")
    with pytest.raises(ValueError, match="non-empty"):
        model(state="text", fields={})

    model = mf.Model.extraction("cloudflare/@cf/cloudflare/clairic")
    serialized = model.serialize()
    assert serialized["model_type"] == "extraction"
    restored = mf.Model.from_serialized("cloudflare", "extraction", serialized["state"])
    assert isinstance(restored, type(model))
