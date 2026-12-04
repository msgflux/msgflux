"""Discovery metadata indexed by msgFlux chat provider and request model ID."""

from threading import Lock
from time import monotonic

from msgflux.logger import logger
from msgflux.models.profiles.base import ProviderProfile
from msgflux.models.profiles.loader import ProfileLoader

# Cover the built-in chat registry explicitly. A local/custom endpoint or a
# provider without a matching chat catalog still supports manual model IDs.
CATALOG_PROVIDERS: dict[str, str | None] = {
    "anthropic": "anthropic",
    "baseten": "baseten",
    "brave": None,
    "cerebras": "cerebras",
    "exa": None,
    "fireworks": "fireworks-ai",
    "gemini": "google",
    "groq": "groq",
    "nvidia": "nvidia",
    "ollama": None,
    "openai": "openai",
    "openai-codex": "openai-codex",
    "opencode-go": "opencode-go",
    "opencode-zen": "opencode",
    "openrouter": "openrouter",
    "sambanova": "sambanova",
    "together": "togetherai",
    "vllm": None,
}


class _CodexProfiles(ProfileLoader):
    API_URL = "https://models.dev/experimental/v2.0/providers/openai-codex.json"
    CACHE_FILE = ProfileLoader.CACHE_FILE.with_name("model_profiles_codex.json")

    @classmethod
    def _deserialize(cls, data: dict) -> dict[str, ProviderProfile]:
        # Our cache uses the same normalized representation for both sources.
        if "models" not in data:
            return super()._deserialize(data)
        models = {}
        for model_id, model in data["models"].items():
            capabilities = model.get("capabilities", {})
            reasoning = capabilities.get("reasoning", {})
            modalities = model.get("modalities", {})
            cost = model.get("cost", {}).get("text", {})
            pricing = cost.get("input", {})
            output = cost.get("output", {})
            if pricing.get("unit", "token") != "token":
                pricing = {}
            if output.get("unit", "token") != "token":
                output = {}
            cache = pricing.get("cache", {})
            cache_write = cache.get("write")
            models[model_id] = {
                **model,
                "reasoning": reasoning.get("supported", False),
                "reasoning_options": [
                    {"type": "effort", "values": reasoning.get("effort", ())}
                ],
                "tool_call": capabilities.get("tools", {}).get("supported", False),
                "structured_output": capabilities.get("structured_output", False),
                "temperature": capabilities.get("temperature", False),
                "modalities": {
                    direction: [value.split("/", 1)[0] for value in values]
                    for direction, values in modalities.items()
                },
                "cost": {
                    "input": pricing.get("price"),
                    "output": output.get("price"),
                    "cache_read": cache.get("read"),
                    "cache_write": (
                        cache_write if isinstance(cache_write, (int, float)) else None
                    ),
                },
            }
        return super()._deserialize({"openai-codex": {**data, "models": models}})


_catalog_lock = Lock()
_retry_at: dict[type[ProfileLoader], float] = {}


def discover_profiles(providers: tuple[str, ...]) -> dict[str, ProviderProfile]:
    """Read available catalog profiles, falling back to cached metadata."""
    ids = {provider: CATALOG_PROVIDERS.get(provider) for provider in providers}
    profiles = {}
    with _catalog_lock:
        if any(key and key != "openai-codex" for key in ids.values()):
            profiles.update(_catalog_snapshot(ProfileLoader))
        if "openai-codex" in ids.values():
            profiles.update(_catalog_snapshot(_CodexProfiles))
    return {
        provider: profiles[key]
        for provider, key in ids.items()
        if key is not None and key in profiles
    }


def _catalog_snapshot(loader: type[ProfileLoader]) -> dict[str, ProviderProfile]:
    if (profiles := loader.load_from_cache()) is not None:
        return profiles
    if monotonic() < _retry_at.get(loader, 0):
        return loader.load_from_cache(allow_stale=True) or {}
    try:
        profiles = loader.fetch_profiles_sync(timeout=5.0)
    except Exception as error:
        _retry_at[loader] = monotonic() + 30
        logger.warning(f"Could not refresh models.dev catalog: {error}")
        return loader.load_from_cache(allow_stale=True) or {}
    try:
        loader.save_to_cache(profiles)
    except OSError as error:
        logger.warning(f"Could not cache models.dev catalog: {error}")
    return profiles
