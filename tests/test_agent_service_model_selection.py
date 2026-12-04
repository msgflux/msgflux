"""Account-scoped model discovery and durable reasoning selection over HTTP."""

from unittest.mock import AsyncMock, Mock

import httpx2
import pytest

from msgflux.accounts import Accounts
from msgflux.data.stores import InMemoryCheckpointStore
from msgflux.models.profiles.catalog import CATALOG_PROVIDERS, _CodexProfiles
from msgflux.models.profiles.loader import ProfileLoader
from msgflux.models.registry import model_registry
from msgflux.models.response import ModelResponse
from msgflux.nn import Agent
from msgflux.runtime.context import get_execution_scope
from msgflux.runtime.service import AgentService, AgentSession, SQLiteServiceStore
from msgflux.runtime.service.http import AgentServiceClient, AgentServiceHTTPError
from msgflux.runtime.service.http.app import create_service_app
from msgflux.runtime.service.records import AgentConfiguration


def test_every_builtin_chat_provider_has_an_explicit_catalog_mapping():
    assert CATALOG_PROVIDERS.keys() == model_registry["chat_completion"].keys()
    assert CATALOG_PROVIDERS["opencode-zen"] == "opencode"
    assert CATALOG_PROVIDERS["openai-codex"] == "openai-codex"


def test_codex_v2_cache_preserves_effort_and_optional_prices(tmp_path, monkeypatch):
    monkeypatch.setattr(_CodexProfiles, "CACHE_FILE", tmp_path / "codex.json")
    profiles = _CodexProfiles._deserialize(
        {
            "id": "openai-codex",
            "models": {
                "codex-model": {
                    "capabilities": {
                        "reasoning": {"supported": True, "effort": ["low", "xhigh"]}
                    },
                    "cost": {"text": {"input": {"price": 0, "cache": {"read": 0}}}},
                },
            },
        }
    )
    _CodexProfiles.save_to_cache(profiles)
    loaded = _CodexProfiles.load_from_cache()
    assert loaded == profiles
    model = loaded["openai-codex"].models["codex-model"]
    assert model.capabilities.reasoning_efforts == ("low", "xhigh")
    assert model.cost.input_per_million == model.cost.cache_read_per_million == 0
    assert model.cost.output_per_million is None


@pytest.mark.asyncio
async def test_catalog_and_manual_model_use_only_the_selected_account(
    tmp_path, monkeypatch
):
    accounts = Accounts(tmp_path / "accounts")
    accounts.set_api_key("opencode-zen", "test-work-key", "work")
    accounts.set_api_key("openai", "test-default-key")
    zencat = ProfileLoader._deserialize(
        {
            "opencode": {
                "models": {
                    "published": {"name": "Published model"},
                    "image": {"type": "image"},
                }
            }
        }
    )["opencode"]
    discover = Mock(
        side_effect=lambda providers: (
            {"opencode-zen": zencat} if providers == ("opencode-zen",) else {}
        )
    )
    monkeypatch.setattr("msgflux.runtime.service.api.discover_profiles", discover)

    model = Mock(model_type="chat_completion")
    agent = Agent(name="coding", model=model)

    async def reject_unknown_model(*_args, **_kwargs):
        assert get_execution_scope().account_name == "work"
        raise ValueError("Provider rejected unknown model namespace/custom-model")

    agent.generator.aforward = AsyncMock(side_effect=reject_unknown_model)
    store = SQLiteServiceStore(tmp_path / "service.sqlite3")
    service = AgentService(store=store, default_agent="coding", accounts=accounts)
    service.register(
        "coding",
        lambda _thread: AgentSession(agent),
        configuration=AgentConfiguration(supports_model_override=True),
    )
    transport = httpx2.ASGITransport(app=create_service_app(service, token="test"))
    try:
        async with httpx2.AsyncClient(transport=transport) as http:
            client = AgentServiceClient("http://test", token="test", client=http)
            accounts = await client.model_accounts()
            assert accounts.accounts == ("default", "work")
            assert accounts.providers_by_account == {
                "default": ("openai",),
                "work": ("opencode-zen",),
            }
            discover.assert_not_called()
            (provider,) = (await client.account_model_catalog("work")).providers
            assert provider.id == "opencode-zen"
            assert [model.id for model in provider.models] == ["published"]
            (provider,) = (await client.account_model_catalog("default")).providers
            assert provider.id == "openai"
            assert provider.models == ()

            with pytest.raises(AgentServiceHTTPError, match="not configured"):
                await client.open_thread(
                    model="openai/unlisted",
                    account_name="work",
                    require_configured_model=True,
                )
            assert await client.threads() == ()

            thread = await client.open_thread(
                model="opencode-zen/namespace/custom-model",
                account_name="work",
                require_configured_model=True,
            )
            assert (
                await client.open_thread(thread_id=thread.thread_id)
            ).account_name == "work"
            await client.prompt(thread.thread_id, "hello", request_id="first")
            receipt = await service.wait(thread.thread_id, "first")
            assert receipt.status == "failed"
            assert "Provider rejected unknown model" in receipt.error
    finally:
        await service.aclose()
        store.close()


@pytest.mark.asyncio
async def test_queued_effort_survives_restart_and_can_return_to_initial_level(
    tmp_path, monkeypatch
):
    profiles = ProfileLoader._deserialize(
        {
            "opencode-go": {
                "models": {
                    "glm-5.3": {
                        "reasoning": True,
                        "reasoning_options": [
                            {"type": "effort", "values": ["low", "high", "max"]}
                        ],
                    },
                }
            }
        }
    )
    monkeypatch.setattr(
        "msgflux.runtime.service.reasoning.discover_profiles",
        lambda _providers: profiles,
    )
    model = Mock(
        model_type="chat_completion",
        provider="opencode-go",
        model_id="glm-5.3",
        sampling_run_params={"reasoning_effort": "low"},
        supports_reasoning_effort=lambda: True,
        supports_reasoning_update=lambda: False,
    )
    agent = Agent(
        name="coding", model=model, checkpoint_store=InMemoryCheckpointStore()
    )

    def response(*_args, **_kwargs):
        result = ModelResponse()
        result.set_response_type("text_generation")
        result.add("Done")
        result.reasoning = None
        return result

    agent.generator.aforward = AsyncMock(side_effect=response)
    journal = tmp_path / "service.sqlite3"

    for starting in (True, False):
        store = SQLiteServiceStore(journal)
        service = AgentService(store=store, default_agent="coding")
        service.register("coding", lambda _thread: AgentSession(agent))
        transport = httpx2.ASGITransport(app=create_service_app(service, token="test"))
        try:
            async with httpx2.AsyncClient(transport=transport) as http:
                client = AgentServiceClient("http://test", token="test", client=http)
                await client.open_thread(thread_id="thread")
                status = await client.thread_reasoning_effort("thread")
                assert status.options == ("low", "high", "max")
                assert status.current == "low"
                if starting:
                    with pytest.raises(AgentServiceHTTPError, match="does not list"):
                        await client.set_thread_reasoning_effort("thread", "medium")
                    assert (
                        await client.set_thread_reasoning_effort("thread", "high")
                    ).pending == "high"
                    continue

                assert status.pending == "high"
                for level in ("high", "low"):
                    if level == "low":
                        assert (
                            await client.set_thread_reasoning_effort("thread", level)
                        ).pending == level
                    await client.prompt("thread", "hello", request_id=level)
                    settled = await service.wait("thread", level)
                    assert settled.status == "completed", settled.error
                    assert (
                        await client.thread_status("thread")
                    ).reasoning_effort == level
                    assert (
                        await client.thread_reasoning_effort("thread")
                    ).pending is None
                assert model.sampling_run_params["reasoning_effort"] == "low"
        finally:
            await service.aclose()
            store.close()


def test_catalog_refresh_uses_last_snapshot_when_network_is_unavailable(tmp_path):
    from msgflux.models.profiles.catalog import _catalog_snapshot

    class UnavailableCatalog(ProfileLoader):
        CACHE_FILE = tmp_path / "catalog.json"
        CACHE_TTL = 0

        @classmethod
        def fetch_profiles_sync(cls, *, timeout=10.0):
            raise httpx2.ConnectError("catalog offline")

    profiles = ProfileLoader._deserialize(
        {"openai": {"models": {"one-model": {"name": "One model"}}}}
    )
    UnavailableCatalog.save_to_cache(profiles)
    assert _catalog_snapshot(UnavailableCatalog) == profiles
