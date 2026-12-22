"""Metadata discovery and explicit construction of Agent extension factories."""

from importlib import metadata  # noqa: F401 - tests patch metadata.entry_points here

from msgflux.nn.extensions.base import AgentExtension
from msgflux.utils.factories import (
    ExtensionConfig,
    ExtensionInfo,
    ExtensionOption,
    FactoryCatalog,
)

GROUP = "msgflux.agent_extensions"

__all__ = [
    "AgentExtensionCatalog",
    "ExtensionConfig",
    "ExtensionInfo",
    "ExtensionOption",
    "GROUP",
]


class AgentExtensionCatalog(FactoryCatalog):
    """Discover installed entry points and trusted, explicitly configured factories.

    Listing is metadata-only. Validation imports only selected factories and
    checks arguments without invoking them; each creation invokes its factory.
    """

    group = GROUP
    label = "Agent extension"
    extension_type = AgentExtension
    type_name = "AgentExtension"
    type_article = "an"

    def create(self, name: str) -> AgentExtension:
        """Construct one extension; its selected alias owns execution-local state."""
        return super().create(name)

    def _validate_created(self, extension: AgentExtension) -> None:
        if extension._agent_ref is not None and extension._agent_ref() is not None:
            raise ValueError("factory returned an extension already bound to an Agent")
