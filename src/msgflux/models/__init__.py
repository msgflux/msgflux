from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from msgflux.models.chat.capabilities import (
        ChatAPIModeCapabilities,
        ChatModelCapabilities,
        ChatProviderCapabilities,
    )
    from msgflux.models.chat.compaction import ContextTokenEstimate, ModelCompaction
    from msgflux.models.chat.context import (
        ChatContextAdapter,
        OpenAIResponsesContextAdapter,
    )
    from msgflux.models.chat.extensions import ChatModelExtension, ChatRequestContext
    from msgflux.models.configuration import ModelConfiguration
    from msgflux.models.model import Model
    from msgflux.models.model_credentials import (
        BearerTokenCredentialResolver,
        ModelCredentialResolver,
        ResolvedModelCredentials,
    )

__all__ = [
    "BearerTokenCredentialResolver",
    "ChatAPIModeCapabilities",
    "ChatContextAdapter",
    "ChatModelExtension",
    "ChatModelCapabilities",
    "ChatRequestContext",
    "ChatProviderCapabilities",
    "ContextTokenEstimate",
    "Model",
    "ModelConfiguration",
    "ModelCompaction",
    "ModelCredentialResolver",
    "OpenAIResponsesContextAdapter",
    "ResolvedModelCredentials",
]


def __getattr__(name: str):
    if name in {
        "BearerTokenCredentialResolver",
        "ModelCredentialResolver",
        "ResolvedModelCredentials",
    }:
        value = getattr(import_module("msgflux.models.model_credentials"), name)
        globals()[name] = value
        return value
    if name in {
        "ChatAPIModeCapabilities",
        "ChatModelCapabilities",
        "ChatProviderCapabilities",
    }:
        value = getattr(import_module("msgflux.models.chat.capabilities"), name)
        globals()[name] = value
        return value
    if name in {"ChatContextAdapter", "OpenAIResponsesContextAdapter"}:
        value = getattr(import_module("msgflux.models.chat.context"), name)
        globals()[name] = value
        return value
    if name in {"ChatModelExtension", "ChatRequestContext"}:
        value = getattr(import_module("msgflux.models.chat.extensions"), name)
        globals()[name] = value
        return value
    if name in {"ContextTokenEstimate", "ModelCompaction"}:
        value = getattr(import_module("msgflux.models.chat.compaction"), name)
        globals()[name] = value
        return value
    if name == "ModelConfiguration":
        value = getattr(import_module("msgflux.models.configuration"), name)
        globals()[name] = value
        return value
    if name != "Model":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module("msgflux.models.model"), name)
    globals()[name] = value
    return value
