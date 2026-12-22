"""Optional service extensions attached to an AgentService host."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from msgflux.utils.factories import (
    ExtensionConfig,
    ExtensionInfo,
    ExtensionOption,
    FactoryCatalog,
)

if TYPE_CHECKING:
    from msgflux.runtime.service.api import AgentService
    from msgflux.runtime.service.http.asgi import Router

__all__ = [
    "GROUP",
    "ServiceExtension",
    "ServiceExtensionCatalog",
    "ServiceExtensionConfig",
    "ServiceExtensionInfo",
    "ServiceExtensionInstallation",
    "ServiceExtensionOption",
    "close_service_extensions",
]

GROUP = "msgflux.service_extensions"
ServiceExtensionConfig = ExtensionConfig
ServiceExtensionInfo = ExtensionInfo
ServiceExtensionOption = ExtensionOption


class ServiceExtension:
    """A named capability attached to an AgentService HTTP host.

    The host binds the extension during application construction, registers
    optional HTTP routes on the service router, and drives its asynchronous
    startup and cleanup hooks through the ASGI lifespan. Extensions are only
    attached when explicitly selected by the host; installing the package alone
    does not expose any endpoint.
    """

    name: str = ""

    def on_register(self, service: AgentService) -> None:
        """Validate and bind extension state to the owning service."""

    def register_http(self, router: Router) -> None:
        """Register optional HTTP routes on the service router."""

    async def on_startup(self) -> None:
        """Run asynchronous setup before the HTTP server accepts traffic."""

    async def aclose(self) -> None:
        """Release resources when the owning HTTP application shuts down."""


class ServiceExtensionCatalog(FactoryCatalog):
    """Discover installed service extensions and configured factories."""

    group = GROUP
    label = "service extension"
    extension_type = ServiceExtension
    type_name = "ServiceExtension"


def _validate_extensions(
    extensions: Iterable[ServiceExtension],
) -> tuple[ServiceExtension, ...]:
    selected = tuple(extensions)
    names: set[str] = set()
    for extension in selected:
        if not isinstance(extension, ServiceExtension):
            raise TypeError(
                f"`extensions` must contain ServiceExtension instances, "
                f"given `{type(extension)}`"
            )
        if not isinstance(extension.name, str) or not extension.name.strip():
            raise ValueError("`ServiceExtension.name` must be a non-empty string")
        if extension.name in names:
            raise ValueError(f"Duplicate service extension {extension.name!r}")
        names.add(extension.name)
    return selected


class ServiceExtensionInstallation:
    """Own the registration and lifecycle of one app's service extensions."""

    def __init__(self, extensions: Iterable[ServiceExtension] = ()) -> None:
        self.extensions = _validate_extensions(extensions)
        self._closed = False

    def bind(self, service: AgentService, router: Router) -> None:
        for extension in self.extensions:
            extension.on_register(service)
            extension.register_http(router)

    async def startup(self) -> None:
        try:
            for extension in self.extensions:
                await extension.on_startup()
        except BaseException as error:
            try:
                await self.aclose()
            except Exception as cleanup_error:
                error.add_note(
                    "Service extension cleanup after startup failure also failed: "
                    f"{cleanup_error}"
                )
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        errors: list[Exception] = []
        for extension in reversed(self.extensions):
            try:
                await extension.aclose()
            except Exception as error:
                errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise ExceptionGroup("Service extension cleanup failed", errors)


async def close_service_extensions(
    extensions: Sequence[ServiceExtension],
) -> None:
    """Close extensions when app construction failed before lifespan ownership."""
    if not extensions:
        return
    errors: list[Exception] = []
    for extension in reversed(extensions):
        try:
            await extension.aclose()
        except Exception as error:
            errors.append(error)
    if len(errors) == 1:
        raise errors[0]
    if errors:
        raise ExceptionGroup("Service extension cleanup failed", errors)
