"""Tests for Decision primitives, engine, and provider adapters."""

import json

import httpx2
import msgspec
import pytest

import msgflux as mf
from msgflux.models.http_transport import HTTPTransport
from msgflux.models.registry import model_registry
from msgflux.models.decision.primitives import (
    Box,
    BoxAnswer,
    Choice,
    ChoiceAnswer,
    Locate,
    LocateAnswer,
    Noul,
    NoulAnswer,
    RefusalAnswer,
    Score,
    ScoreAnswer,
    answer_from_payload,
    question_from_annotation,
)

TINY_PNG = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)


def _sync_transport(handler) -> HTTPTransport:
    return HTTPTransport(client=httpx2.Client(transport=httpx2.MockTransport(handler)))


def _async_transport(handler) -> HTTPTransport:
    return HTTPTransport(
        async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler))
    )


def _request_json(request) -> dict:
    return json.loads(request.content.decode())


# ---------------------------------------------------------------------------
# Primitives and answers
# ---------------------------------------------------------------------------


def test_primitives_build_canonical_payloads():
    assert Noul("Is billing?").to_dict() == {
        "type": "noul",
        "instructions": "Is billing?",
    }
    assert Noul(
        "Is billing?", criteria={"true": "Billing issue", "false": "Other"}
    ).to_dict() == {
        "type": "noul",
        "instructions": "Is billing?",
        "criteria": {"true": "Billing issue", "false": "Other"},
    }
    assert Choice(
        "Which team?", criteria={"billing": None, "technical": "Bug"}
    ).to_dict() == {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": None, "technical": "Bug"},
    }
    assert Score("How urgent?", criteria=["low", "high"]).to_dict() == {
        "type": "score",
        "instructions": "How urgent?",
        "criteria": ["low", "high"],
    }
    assert Box("Locate the cat").to_dict() == {
        "type": "box",
        "instructions": "Locate the cat",
    }
    assert Locate("email address").to_dict() == {
        "type": "locate",
        "instructions": "email address",
    }


def test_primitive_subscription_creates_cached_annotations():
    team_a = Choice[("billing", "Payment issue"), ("technical", "Product bug")]
    team_b = Choice[("billing", "Payment issue"), ("technical", "Product bug")]
    assert team_a is team_b
    assert team_a._decision_criteria == {
        "billing": "Payment issue",
        "technical": "Product bug",
    }
    assert Choice[("a", None), ("b", "Two")]._decision_criteria == {
        "a": None,
        "b": "Two",
    }
    assert Choice[{"a": None, "b": "Two"}]._decision_criteria == {
        "a": None,
        "b": "Two",
    }
    assert Choice[("a", "One"), ("b", "Two")]._decision_criteria == {
        "a": "One",
        "b": "Two",
    }
    assert Score["low", "high"]._decision_criteria == ["low", "high"]
    assert Noul[(True, "blocked"), (False, "usable")]._decision_criteria == {
        "true": "blocked",
        "false": "usable",
    }


@pytest.mark.parametrize(
    "factory, match",
    [
        (lambda: Noul(""), "instructions"),
        (lambda: Noul("Q", criteria={"yes": "x"}), "true"),
        (lambda: Choice("Q", criteria={"only": None}), "at least 2"),
        (lambda: Choice("Q"), "criteria is required"),
        (lambda: Score("Q", criteria=["only"]), "at least 2"),
        (lambda: Score("Q"), "criteria is required"),
        (lambda: Score("Q", criteria=["a", None]), "null"),
    ],
)
def test_primitive_validation_errors(factory, match):
    with pytest.raises(ValueError, match=match):
        factory()


def test_question_from_annotation_uses_description_and_criteria():
    from typing import Annotated

    choice_type = Choice[("a", "Option A"), ("b", "Option B")]
    annotation = Annotated[choice_type, msgspec.Meta(description="Pick one")]
    question = question_from_annotation(annotation, field_name="choice")
    assert question.instructions == "Pick one"
    assert question.criteria == {"a": "Option A", "b": "Option B"}

    with pytest.raises(ValueError, match="description"):
        question_from_annotation(
            Choice[("a", None), ("b", None)],
            field_name="x",
        )


def test_answer_from_payload_and_score_levels():
    assert answer_from_payload({"type": "noul", "noul": 0.8}) == NoulAnswer(0.8)
    choice = answer_from_payload(
        {
            "type": "choice",
            "choice": "b",
            "probabilities": {"a": 0.2, "b": 0.8},
            "confidence": 0.9,
        }
    )
    assert isinstance(choice, ChoiceAnswer)
    assert choice.value == "b"
    score = answer_from_payload(
        {
            "type": "score",
            "score": 0.7,
            "probabilities": {"2": 0.1, "0": 0.2, "1": 0.7},
            "legend": {"0": "low", "1": "mid", "2": "high"},
            "confidence": 0.5,
        }
    )
    assert isinstance(score, ScoreAnswer)
    assert list(score.probabilities) == [0, 1, 2]
    assert list(score.legend) == [0, 1, 2]
    assert score.level == 1
    assert answer_from_payload({"type": "refusal"}) == RefusalAnswer()
    assert answer_from_payload(
        {"type": "box", "box": {"top": 0.1, "bottom": 0.2, "left": 0.3, "right": 0.4}}
    ) == BoxAnswer({"top": 0.1, "bottom": 0.2, "left": 0.3, "right": 0.4})
    assert answer_from_payload(
        {"type": "locate", "spans": [{"start": 0, "end": 3, "text": "abc"}]}
    ) == LocateAnswer([{"start": 0, "end": 3, "text": "abc"}])


def test_noul_answer_thresholds():
    answer = NoulAnswer(0.7)
    assert answer.probability == 0.7
    assert answer.value is True
    assert answer.at(0.8) is False
    assert answer.at(0.7) is True


# ---------------------------------------------------------------------------
# Registry and factory
# ---------------------------------------------------------------------------


def test_decision_providers_are_registered_and_resolved():
    providers = set(model_registry["decision"])
    assert providers == {
        "cloudflare",
        "gemini",
        "openai",
        "opencode-go",
        "opencode-zen",
        "openrouter",
        "perplexity",
        "typesafe",
    }
    assert "decision" in mf.Model.model_types()
    model = mf.Model.decision("typesafe/jev-latest")
    assert model.model_type == "decision"
    assert model.provider == "typesafe"
    assert model.model_id == "jev-latest"


# ---------------------------------------------------------------------------
# TypeSafe
# ---------------------------------------------------------------------------


def test_typesafe_request_headers_assets_and_decode(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "jev-1.14.0",
                "answers": {
                    "is_billing": {"type": "noul", "noul": 0.97},
                    "team": {
                        "type": "choice",
                        "choice": "billing",
                        "probabilities": {"billing": 0.96, "technical": 0.04},
                        "confidence": 0.92,
                    },
                    "cat": {
                        "type": "box",
                        "box": {
                            "top": 0.1,
                            "bottom": 0.9,
                            "left": 0.2,
                            "right": 0.8,
                        },
                        "confidence": 0.8,
                    },
                },
                "usage": {"input_tokens": 12, "output_tokens": 3},
            },
        )

    model = mf.Model.decision(
        "typesafe/jev-latest",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(
        state=[{"type": "image_url", "image_url": {"url": TINY_PNG}}, "Ticket"],
        questions={
            "is_billing": Noul("Is billing?"),
            "team": Choice("Team?", criteria={"billing": None, "technical": None}),
            "cat": Box("Locate the cat"),
        },
    )

    request = seen[0]
    assert request.url == "https://api.typesafe.ai/v1/systemone"
    assert request.headers["authorization"] == "Bearer ts-key"
    assert request.headers["typesafe-danger-zone-images"] == "true"
    body = _request_json(request)
    assert body["model"] == "jev-latest"
    assert body["state"] == ["<image-1>", "Ticket"]
    assert body["assets"]["<image-1>"] == {
        "type": "image",
        "format": "png",
        "data_base64": TINY_PNG.split(";base64,", 1)[1],
    }
    assert body["questions"]["is_billing"] == {
        "type": "noul",
        "instructions": "Is billing?",
    }

    answers = response.consume()
    assert response.response_type == "decision"
    assert isinstance(answers["is_billing"], NoulAnswer)
    assert answers["is_billing"].noul == 0.97
    assert answers["team"].choice == "billing"
    assert answers["cat"].box["top"] == 0.1
    assert response.metadata.usage.input_tokens == 12
    assert response.metadata.model.resolved_model == "jev-1.14.0"


@pytest.mark.asyncio
async def test_typesafe_async_call(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")

    async def handler(request):
        return httpx2.Response(
            200,
            json={
                "model": "jev-latest",
                "answers": {"urgent": {"type": "noul", "noul": 0.9}},
            },
        )

    model = mf.Model.decision(
        "typesafe/jev-latest",
        http_transport=_async_transport(handler),
        retry=False,
    )
    response = await model.acall(
        state="Outage",
        questions={"urgent": Noul("Is it urgent?")},
    )
    assert response.consume()["urgent"].noul == 0.9


def test_typesafe_rejects_unsupported_media_and_remote_images(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")

    def handler(request):  # pragma: no cover - must not be called
        raise AssertionError("request should not be sent")

    model = mf.Model.decision(
        "typesafe/jev-latest",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    with pytest.raises(ValueError, match="inline base64"):
        model(
            state=[{"type": "image_url", "image_url": {"url": "https://x/y.png"}}],
            questions={"a": Noul("Q")},
        )
    with pytest.raises(ValueError, match="input_audio"):
        model(
            state=[
                {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
            ],
            questions={"a": Noul("Q")},
        )


# ---------------------------------------------------------------------------
# OpenRouter and OpenCode
# ---------------------------------------------------------------------------


def test_openrouter_decision_round_trip(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "typesafe/jev-1.14",
                "provider": "TypeSafe",
                "answers": {"urgent": {"type": "noul", "noul": 0.8}},
                "usage": {"input_tokens": 10, "output_tokens": 2},
            },
        )

    model = mf.Model.decision(
        "openrouter/typesafe/jev-1.14",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(state="Outage", questions={"urgent": Noul("Urgent?")})
    assert response.consume()["urgent"].noul == 0.8
    assert seen[0].url == "https://openrouter.ai/api/v1/systemone"
    assert seen[0].headers["authorization"] == "Bearer or-key"
    assert seen[0].headers["x-title"] == "msgflux"
    assert _request_json(seen[0])["questions"]["urgent"]["type"] == "noul"

    with pytest.raises(ValueError, match="locate"):
        model(state="text", questions={"email": Locate("email")})


def test_opencode_go_and_zen_endpoints_and_headers(monkeypatch):
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "go-key")
    monkeypatch.setenv("OPENCODE_ZEN_API_KEY", "zen-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "jev-1.14",
                "answers": {"urgent": {"type": "noul", "noul": 0.5}},
            },
        )

    transport = _sync_transport(handler)
    go = mf.Model.decision(
        "opencode-go/jev-1.14", http_transport=transport, retry=False
    )
    zen = mf.Model.decision(
        "opencode-zen/jev-1.14", http_transport=transport, retry=False
    )
    go(state="x", questions={"urgent": Noul("Urgent?")})
    zen(state="x", questions={"urgent": Noul("Urgent?")})
    assert seen[0].url == "https://opencode.ai/inference/go/systemone/v1/systemone"
    assert seen[0].headers["authorization"] == "Bearer go-key"
    assert seen[0].headers["user-agent"] == "msgflux"
    assert seen[1].url == "https://opencode.ai/inference/systemone/v1/systemone"
    assert seen[1].headers["authorization"] == "Bearer zen-key"


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


def test_openai_decisions_request_and_decode_with_refusal(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "gpt-6-luna",
                "answers": [
                    {
                        "type": "predicate",
                        "name": "damaged",
                        "probability": 0.9,
                    },
                    {
                        "type": "choice",
                        "name": "team",
                        "choice": "billing",
                        "confidence": 0.8,
                        "probabilities": [
                            {"value": "billing", "probability": 0.9},
                            {"value": "other", "probability": 0.1},
                        ],
                    },
                    {
                        "type": "score",
                        "name": "severity",
                        "score": 1.2,
                        "confidence": 0.6,
                        "probabilities": [
                            {"value": 0, "label": "0", "probability": 0.2},
                            {"value": 1, "label": "1", "probability": 0.4},
                            {"value": 2, "label": "2", "probability": 0.4},
                        ],
                    },
                    {"type": "refusal", "name": "blocked"},
                ],
                "usage": {"input_tokens": 20, "output_tokens": 0},
            },
        )

    model = mf.Model.decision(
        "openai/gpt-6-luna",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(
        state={"ticket": "Broken screen", "tier": "gold"},
        questions={
            "damaged": Noul(
                "Is it damaged?",
                criteria={"true": "Broken", "false": "Fine"},
            ),
            "team": Choice("Team?", criteria={"billing": None, "other": None}),
            "severity": Score("Severity?", criteria=["low", "mid", "high"]),
            "blocked": Noul("Is it blocked?"),
        },
    )

    request = seen[0]
    assert request.url == "https://api.openai.com/v1/decisions"
    assert request.headers["authorization"] == "Bearer oa-key"
    body = _request_json(request)
    assert body["model"] == "gpt-6-luna"
    assert body["input"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_json",
                    "data": {"ticket": "Broken screen", "tier": "gold"},
                }
            ],
        }
    ]
    questions = {item["name"]: item for item in body["questions"]}
    assert questions["damaged"]["type"] == "predicate"
    assert "Criteria" in questions["damaged"]["instructions"]
    assert questions["team"]["choices"] == [
        {"value": "billing"},
        {"value": "other"},
    ]
    assert questions["severity"]["levels"] == [
        {"label": "0", "description": "low"},
        {"label": "1", "description": "mid"},
        {"label": "2", "description": "high"},
    ]

    answers = response.consume()
    assert answers["damaged"].noul == 0.9
    assert answers["team"].choice == "billing"
    assert answers["team"].probabilities == {"billing": 0.9, "other": 0.1}
    assert answers["severity"].probabilities == {0: 0.2, 1: 0.4, 2: 0.4}
    assert answers["severity"].legend == {0: "0", 1: "1", 2: "2"}
    assert isinstance(answers["blocked"], RefusalAnswer)

    with pytest.raises(ValueError, match="locate"):
        model(state="x", questions={"email": Locate("email")})


def test_openai_state_parts_and_unsupported_media(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "oa-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "gpt-6-luna",
                "answers": [{"type": "predicate", "name": "a", "probability": 1.0}],
            },
        )

    model = mf.Model.decision(
        "openai/gpt-6-luna",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    model(
        state=["look", {"type": "image_url", "image_url": {"url": "https://x/y.png"}}],
        questions={"a": Noul("Q")},
    )
    body = _request_json(seen[0])
    assert body["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "https://x/y.png"},
            ],
        }
    ]
    with pytest.raises(ValueError, match="audio"):
        model(
            state=[
                {"type": "input_audio", "input_audio": {"data": "x", "format": "wav"}}
            ],
            questions={"a": Noul("Q")},
        )


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------


def test_gemini_decisions_request_and_decode(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "answers": {
                    "is_defect": {"type": "noul", "noul": 0.97, "confidence": 0.97},
                    "queue": {
                        "type": "choice",
                        "choice": "billing",
                        "probabilities": {"billing": 0.99, "general": 0.01},
                        "confidence": 0.99,
                    },
                    "severity": {
                        "type": "score",
                        "score": 1.1,
                        "legend": {"1": "mid", "0": "low", "2": "high"},
                        "probabilities": {"2": 0.1, "0": 0.1, "1": 0.8},
                        "confidence": 0.8,
                    },
                },
                "usage": {"total_input_tokens": 100, "total_output_tokens": 0},
            },
        )

    model = mf.Model.decision(
        "gemini/gemini-decision-1",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(
        state={"ticket": "Charged twice"},
        questions={
            "is_defect": Noul(
                "Is it a defect?",
                criteria={"true": "Broken", "false": "Preference"},
            ),
            "queue": Choice("Queue?", criteria={"billing": "Payments", "general": ""}),
            "severity": Score("Severity?", criteria=["low", "mid", "high"]),
        },
    )

    request = seen[0]
    assert request.url == "https://generativelanguage.googleapis.com/v1beta/decisions"
    assert request.headers["x-goog-api-key"] == "gem-key"
    body = _request_json(request)
    assert body["model"] == "gemini-decision-1"
    assert body["input"] == json.dumps({"ticket": "Charged twice"})
    assert body["questions"]["is_defect"]["criteria"] == {
        "true_description": "Broken",
        "false_description": "Preference",
    }
    assert body["questions"]["queue"]["criteria"] == {
        "billing": "Payments",
        "general": "",
    }
    assert body["questions"]["severity"]["criteria"] == ["low", "mid", "high"]

    answers = response.consume()
    assert answers["is_defect"].noul == 0.97
    assert answers["is_defect"].confidence == 0.97
    assert list(answers["severity"].probabilities) == [0, 1, 2]
    assert response.metadata.usage.input_tokens == 100


def test_gemini_media_input_blocks(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={"answers": {"a": {"type": "noul", "noul": 0.5, "confidence": 0.5}}},
        )

    model = mf.Model.decision(
        "gemini/gemini-decision-1",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    model(
        state=[
            {"type": "image_url", "image_url": {"url": TINY_PNG}},
            {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}},
            "Compare",
        ],
        questions={"a": Noul("Q")},
    )
    body = _request_json(seen[0])
    assert body["input"] == [
        {
            "type": "image",
            "mime_type": "image/png",
            "data": TINY_PNG.split(";base64,", 1)[1],
        },
        {"type": "audio", "mime_type": "audio/wav", "data": "QUJD"},
        {"type": "text", "text": "Compare"},
    ]


# ---------------------------------------------------------------------------
# Cloudflare
# ---------------------------------------------------------------------------


def test_cloudflare_request_media_and_result_wrapper(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-key")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-123")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "result": {
                    "model": "clef-omni",
                    "answers": {
                        "urgent": {"type": "noul", "noul": 0.9},
                        "team": {
                            "type": "choice",
                            "choice": "technical",
                            "probabilities": {"technical": 0.9, "billing": 0.1},
                            "confidence": 0.8,
                        },
                    },
                    "usage": {"input_tokens": 15, "output_tokens": 0},
                },
                "success": True,
            },
        )

    model = mf.Model.decision(
        "cloudflare/@cf/cloudflare/clef-omni",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(
        state=[
            {"type": "image_url", "image_url": {"url": TINY_PNG}},
            {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            "Ticket text",
        ],
        questions={
            "urgent": Noul("Urgent?"),
            "team": Choice("Team?", criteria={"billing": None, "technical": None}),
        },
    )

    request = seen[0]
    assert (
        request.url
        == "https://api.cloudflare.com/client/v4/accounts/acc-123/ai/run/@cf/cloudflare/clef-omni"
    )
    assert request.headers["authorization"] == "Bearer cf-key"
    body = _request_json(request)
    assert body["model"] == "clef-omni"
    assert body["images"] == [TINY_PNG]
    assert body["audio"] == ["data:audio/wav;base64,QUJD"]
    assert body["videos"] == ["data:video/mp4;base64,AAAA"]
    assert body["state"] == ["Ticket text"]
    assert body["questions"]["urgent"]["type"] == "noul"

    answers = response.consume()
    assert answers["urgent"].noul == 0.9
    assert answers["team"].choice == "technical"


def test_cloudflare_accepts_api_key_env_alias(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "cf-alias")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc")
    model = mf.Model.decision("cloudflare/@cf/cloudflare/clef-flash")
    assert model._get_api_key() == "cf-alias"


def test_cloudflare_requires_account_id_and_rejects_unsupported_types(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-key")
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        mf.Model.decision("cloudflare/@cf/cloudflare/clef-flash")

    def handler(request):  # pragma: no cover - must not be called
        raise AssertionError("request should not be sent")

    model = mf.Model.decision(
        "cloudflare/@cf/cloudflare/clef-flash",
        account_id="acc",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    with pytest.raises(ValueError, match="locate"):
        model(state="x", questions={"a": Locate("Q")})
    with pytest.raises(ValueError, match="data URLs only"):
        model(
            state=[{"type": "image_url", "image_url": {"url": "https://x/y.png"}}],
            questions={"a": Noul("Q")},
        )


# ---------------------------------------------------------------------------
# Perplexity
# ---------------------------------------------------------------------------


def test_perplexity_locate_and_web_grounding(monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "px-key")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx2.Response(
            200,
            json={
                "model": "pplx-decider-latest",
                "answers": {
                    "email": {
                        "type": "locate",
                        "spans": [
                            {
                                "start": 4,
                                "end": 22,
                                "text": "help@brewco.example",
                                "score": 0.99,
                            }
                        ],
                    },
                    "defect": {"type": "noul", "noul": 0.95},
                },
                "usage": {"input_tokens": 30, "output_tokens": 0},
                "search_results": [{"url": "https://example.com"}],
            },
        )

    model = mf.Model.decision(
        "perplexity/pplx-decider-latest",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    response = model(
        state="Mail me at help@brewco.example",
        questions={
            "email": Locate("email address"),
            "defect": Noul("Is it a defect?"),
        },
        extra_body={"mode": "web_grounding"},
    )
    request = seen[0]
    assert request.url == "https://api.perplexity.ai/v1/decisions"
    assert request.headers["authorization"] == "Bearer px-key"
    body = _request_json(request)
    assert body["mode"] == "web_grounding"
    assert body["questions"]["email"] == {
        "type": "locate",
        "instructions": "email address",
    }
    answers = response.consume()
    assert answers["email"].spans[0]["text"] == "help@brewco.example"
    assert answers["defect"].noul == 0.95
    assert response.metadata.search_results == [{"url": "https://example.com"}]


def test_perplexity_validation(monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "px-key")

    def handler(request):  # pragma: no cover - must not be called
        raise AssertionError("request should not be sent")

    model = mf.Model.decision(
        "perplexity/pplx-decider-latest",
        http_transport=_sync_transport(handler),
        retry=False,
    )
    with pytest.raises(ValueError, match="plain string"):
        model(state={"x": "y"}, questions={"email": Locate("email")})
    with pytest.raises(ValueError, match="data URLs only"):
        model(
            state=[{"type": "image_url", "image_url": {"url": "https://x/y.png"}}],
            questions={"a": Noul("Q")},
        )
    with pytest.raises(ValueError, match="box"):
        model(state="x", questions={"a": Box("Locate it")})


# ---------------------------------------------------------------------------
# Engine behavior
# ---------------------------------------------------------------------------


def test_decision_serialization_and_validation(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")
    model = mf.Model.decision("typesafe/jev-latest", enable_cache=True)
    serialized = model.serialize()
    assert serialized["model_type"] == "decision"
    assert serialized["provider"] == "typesafe"
    assert "http_transport" not in serialized["state"]
    assert "api_adapter" not in serialized["state"]
    restored = mf.Model.from_serialized("typesafe", "decision", serialized["state"])
    assert isinstance(restored, type(model))
    assert restored.model_id == "jev-latest"

    def handler(request):  # pragma: no cover - must not be called
        raise AssertionError("request should not be sent")

    transport = _sync_transport(handler)
    model = mf.Model.decision(
        "typesafe/jev-latest",
        http_transport=transport,
        retry=False,
    )
    with pytest.raises(ValueError, match="stream"):
        model(state="x", questions={"a": Noul("Q")}, stream=True)
    with pytest.raises(ValueError, match="non-empty"):
        model(state="x", questions={})
    with pytest.raises(ValueError, match="question names"):
        model(state="x", questions={"bad name": Noul("Q")})
    with pytest.raises(ValueError, match="require `state`"):
        model()
