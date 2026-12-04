"""Profile loader for models.dev API.

Handles fetching, caching, and deserialization of model profiles.
"""

import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Optional

import httpx2

from msgflux.envs import envs
from msgflux.models.profiles.base import (
    ModelCapabilities,
    ModelCost,
    ModelLimits,
    ModelModalities,
    ModelProfile,
    ProviderProfile,
)


def get_cache_dir() -> Path:
    """Get cache directory following HuggingFace convention.

    Priority:
    1. MSGFLUX_CACHE_HOME env var
    2. XDG_CACHE_HOME/msgflux
    3. ~/.cache/msgflux

    Returns:
        Path to cache directory
    """
    cache_home = os.environ.get("MSGFLUX_CACHE_HOME")
    if cache_home:
        return Path(cache_home)

    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "msgflux"

    return Path.home() / ".cache" / "msgflux"


class ProfileLoader:
    """Loader for model profiles from models.dev."""

    API_URL = "https://models.dev/api.json"
    CACHE_FILE = get_cache_dir() / "model_profiles.json"
    CACHE_TTL = envs.profile_cache_ttl
    CACHE_SCHEMA = 1

    @classmethod
    def is_cache_valid(cls) -> bool:
        """Check if cache exists and is not expired.

        Returns:
            True if cache is valid, False otherwise
        """
        if not cls.CACHE_FILE.exists():
            return False

        try:
            with open(cls.CACHE_FILE) as f:
                data = json.load(f)
                cached_at = data.get("_cached_at", 0)
                age = time.time() - cached_at
                return data.get("_schema") == cls.CACHE_SCHEMA and age < cls.CACHE_TTL
        except Exception:
            return False

    @classmethod
    def load_from_cache(
        cls, *, allow_stale: bool = False
    ) -> Optional[Dict[str, ProviderProfile]]:
        """Load profiles from cache if valid.

        Returns:
            Dictionary of provider profiles if cache is valid, None otherwise
        """
        if not allow_stale and not cls.is_cache_valid():
            return None

        try:
            with open(cls.CACHE_FILE) as f:
                data = json.load(f)
                # Remove metadata
                data.pop("_cached_at", None)
                # Convert dict to ProviderProfile objects
                return cls._deserialize(data)
        except Exception:
            return None

    @classmethod
    def save_to_cache(cls, profiles: Dict[str, ProviderProfile]):
        """Save profiles to cache with timestamp.

        Args:
            profiles: Dictionary of provider profiles to cache
        """
        cls.CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

        # Serialize profiles + add timestamp
        data = cls._serialize(profiles)
        data["_cached_at"] = time.time()
        data["_schema"] = cls.CACHE_SCHEMA

        with NamedTemporaryFile("w", dir=cls.CACHE_FILE.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                json.dump(data, file, indent=2)
                file.close()
                temporary.replace(cls.CACHE_FILE)
            finally:
                temporary.unlink(missing_ok=True)

    @classmethod
    def fetch_profiles_sync(
        cls, *, timeout: float = 10.0
    ) -> Dict[str, ProviderProfile]:
        """Fetch profiles from models.dev API (sync).

        Returns:
            Dictionary of provider profiles

        Raises:
            Exception: If fetch fails
        """
        response = httpx2.get(cls.API_URL, timeout=timeout)
        response.raise_for_status()
        raw_data = response.json()

        # Convert to ProviderProfile objects
        return cls._deserialize(raw_data)

    @staticmethod
    def _reasoning_efforts(model: dict) -> tuple[str, ...]:
        for option in model.get("reasoning_options") or ():
            if option.get("type") == "effort":
                return tuple(
                    value for value in option["values"] if isinstance(value, str)
                )
        return ()

    @staticmethod
    def _deserialize(raw_data: dict) -> Dict[str, ProviderProfile]:
        """Convert raw JSON data to ProviderProfile objects.

        Args:
            raw_data: Raw JSON data from models.dev

        Returns:
            Dictionary of provider profiles
        """
        providers = {}

        for provider_id, provider_data in raw_data.items():
            # Skip metadata fields
            if provider_id.startswith("_"):
                continue

            models = {}
            for model_id, model_data in provider_data.get("models", {}).items():
                # Parse capabilities
                capabilities = ModelCapabilities(
                    tool_call=model_data.get("tool_call", False),
                    structured_output=model_data.get("structured_output", False),
                    reasoning=model_data.get("reasoning", False),
                    attachment=model_data.get("attachment", False),
                    temperature=model_data.get("temperature", False),
                    reasoning_efforts=ProfileLoader._reasoning_efforts(model_data),
                )

                # Parse modalities
                modalities_data = model_data.get("modalities", {})
                modalities = ModelModalities(
                    input=modalities_data.get("input", ["text"]),
                    output=modalities_data.get("output", ["text"]),
                )

                # Parse cost
                cost_data = model_data.get("cost", {})
                cost = ModelCost(
                    input_per_million=cost_data.get("input"),
                    output_per_million=cost_data.get("output"),
                    cache_read_per_million=cost_data.get("cache_read"),
                    cache_write_per_million=cost_data.get("cache_write"),
                )

                # Parse limits
                limit_data = model_data.get("limit", {})
                limits = ModelLimits(
                    context=limit_data.get("context", 0),
                    output=limit_data.get("output", 0),
                )

                # Create model profile
                model_profile = ModelProfile(
                    id=model_data.get("id", model_id),
                    name=model_data.get("name", model_id),
                    provider_id=provider_id,
                    capabilities=capabilities,
                    modalities=modalities,
                    cost=cost,
                    limits=limits,
                    knowledge=model_data.get("knowledge"),
                    release_date=model_data.get("release_date"),
                    last_updated=model_data.get("last_updated"),
                    open_weights=model_data.get("open_weights", False),
                    model_type=model_data.get("type") or "chat",
                )

                models[model_id] = model_profile

            # Create provider profile
            provider_profile = ProviderProfile(
                id=provider_data.get("id", provider_id),
                name=provider_data.get("name", provider_id),
                api_base=provider_data.get("api"),
                env_vars=provider_data.get("env", []),
                doc_url=provider_data.get("doc"),
                models=models,
            )

            providers[provider_id] = provider_profile

        return providers

    @staticmethod
    def _serialize(profiles: Dict[str, ProviderProfile]) -> dict:
        """Convert ProviderProfile objects to JSON-serializable dict.

        Args:
            profiles: Dictionary of provider profiles

        Returns:
            JSON-serializable dictionary
        """
        result = {}

        for provider_id, provider in profiles.items():
            models_dict = {}
            for model_id, model in provider.models.items():
                models_dict[model_id] = {
                    "id": model.id,
                    "name": model.name,
                    "tool_call": model.capabilities.tool_call,
                    "structured_output": model.capabilities.structured_output,
                    "reasoning": model.capabilities.reasoning,
                    "reasoning_options": [
                        {
                            "type": "effort",
                            "values": model.capabilities.reasoning_efforts,
                        }
                    ],
                    "type": model.model_type,
                    "attachment": model.capabilities.attachment,
                    "temperature": model.capabilities.temperature,
                    "modalities": {
                        "input": model.modalities.input,
                        "output": model.modalities.output,
                    },
                    "cost": {
                        "input": model.cost.input_per_million,
                        "output": model.cost.output_per_million,
                        "cache_read": model.cost.cache_read_per_million,
                        "cache_write": model.cost.cache_write_per_million,
                    },
                    "limit": {
                        "context": model.limits.context,
                        "output": model.limits.output,
                    },
                    "knowledge": model.knowledge,
                    "release_date": model.release_date,
                    "last_updated": model.last_updated,
                    "open_weights": model.open_weights,
                }

            result[provider_id] = {
                "id": provider.id,
                "name": provider.name,
                "api": provider.api_base,
                "env": provider.env_vars,
                "doc": provider.doc_url,
                "models": models_dict,
            }

        return result
