"""Registration and context API for Python extensions running in mfx."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from importlib import metadata
from inspect import isawaitable
from math import isfinite
from re import fullmatch
from typing import Literal

from msgflux.runtime.service.records import EventRecord, ServiceThread, SnapshotRecord
from msgflux.tui.activity import (
    ToolFailure,
    ToolFormatter,
    ToolMessage,
    ToolOutcome,
    ToolPresenter,
    Usage,
)
from msgflux.tui.panels import DEFAULT_PANEL_AREAS, PanelArea, PanelTab
from msgflux.utils.imports import load_factory


@dataclass(frozen=True)
class Context:
    """Current view of the service thread available to extension callbacks."""

    thread: ServiceThread
    snapshot: SnapshotRecord | None
    event: EventRecord | None
    notify: Callable[[str], None]
    usage: Usage | None = None


CommandHandler = Callable[[str, Context], str | None | Awaitable[str | None]]
CompletionHandler = Callable[[str, Context], tuple[str, ...] | list[str]]
WidgetRenderer = Callable[[Context, int], tuple[str, ...] | list[str]]
ShortcutHandler = Callable[[Context], str | None | Awaitable[str | None]]
PanelHandler = Callable[[str, Context], PanelTab | Awaitable[PanelTab]]
PanelViewFactory = Callable[[Context], PanelTab]


@dataclass(frozen=True)
class Command:
    name: str
    description: str
    handler: CommandHandler
    complete: CompletionHandler | None
    requires_argument: bool


@dataclass(frozen=True)
class StatusField:
    render: Callable[[Context], str]
    placement: Literal["top", "bottom"]
    interval: float | None


class ExtensionAPI:
    """Register commands, shortcuts and status widgets in this mfx process."""

    def __init__(self):
        self.commands: dict[str, Command] = {}
        self.shortcuts: dict[str, ShortcutHandler] = {}
        self.widgets: dict[str, WidgetRenderer] = {}
        self.status_fields: dict[str, StatusField] = {}
        self.observers: list[Callable[[Context], None]] = []
        self.panels: dict[str, PanelHandler] = {}
        self.panel_areas: dict[str, PanelArea] = dict(DEFAULT_PANEL_AREAS)
        self.panel_views: dict[str, PanelViewFactory] = {}
        self.tool_formatters: dict[str, ToolFormatter] = {}
        self.tool_presenters: dict[str, ToolPresenter] = {}

    def register_command(
        self,
        name: str,
        handler: CommandHandler,
        *,
        description: str,
        complete: CompletionHandler | None = None,
        requires_argument: bool = False,
    ) -> None:
        if not fullmatch(r"[a-z][a-z0-9-]*", name):
            raise ValueError(f"Invalid mfx command name {name!r}")
        self._register(
            self.commands,
            name,
            Command(name, description, handler, complete, requires_argument),
        )

    def register_shortcut(self, key: str, handler: ShortcutHandler) -> None:
        if not fullmatch(r"(?:alt|ctrl|super)-(?:shift-)?[a-z0-9]", key) or key in {
            "ctrl-a",
            "ctrl-c",
            "ctrl-d",
            "ctrl-e",
            "ctrl-j",
            "ctrl-q",
            "ctrl-y",
            "ctrl-z",
        }:
            raise ValueError(f"Unavailable mfx shortcut {key!r}")
        self._register(self.shortcuts, key, handler)

    def register_widget(self, name: str, render: WidgetRenderer) -> None:
        self._register(self.widgets, name, render)

    def register_panel(self, scheme: str, open_link: PanelHandler) -> None:
        """Open a panel when the user clicks a link with the registered URI scheme."""
        if not fullmatch(r"[a-z][a-z0-9+.-]*", scheme):
            raise ValueError(f"Invalid mfx panel scheme {scheme!r}")
        self._register(self.panels, scheme, open_link)

    def register_panel_area(
        self, area: PanelArea, *, default_view: PanelViewFactory | None = None
    ) -> None:
        """Append an area that can be addressed by tabs and the panel command."""
        if not isinstance(area, PanelArea):
            raise TypeError("area must be a PanelArea")
        if not isinstance(area.key, str) or not fullmatch(r"[a-z][a-z0-9-]*", area.key):
            raise ValueError(f"Invalid mfx panel area {area.key!r}")
        if not all(
            isinstance(label, str) and label.strip()
            for label in (area.label, area.short_label)
        ):
            raise ValueError("Panel area labels must be non-empty strings")
        if not isinstance(area.empty_message, str):
            raise TypeError("Panel area empty message must be a string")
        self._register(self.panel_areas, area.key, area)
        if default_view is not None:
            self.panel_views[area.key] = default_view

    def register_tool_formatter(
        self,
        name: str,
        *,
        arguments: Callable[[object], str | None] | None = None,
        result: Callable[[object], str | None] | None = None,
    ) -> None:
        """Customize the transcript previews for the tool's registered name."""
        self._register(self.tool_formatters, name, ToolFormatter(arguments, result))

    def register_tool_presenter(
        self,
        name: str,
        present: Callable[[ToolOutcome], ToolMessage | ToolFailure | None],
        *,
        show_pending: bool = True,
        replace: bool = False,
    ) -> None:
        """Control how a settled tool call appears in the transcript."""
        presenter = ToolPresenter(present, show_pending)
        if replace:
            self.tool_presenters[name] = presenter
        else:
            self._register(self.tool_presenters, name, presenter)

    def register_status(
        self,
        name: str,
        render: Callable[[Context], str],
        *,
        placement: Literal["top", "bottom"] = "bottom",
        interval: float | None = None,
    ) -> None:
        """Add a status field with an optional refresh period in seconds."""
        if placement not in {"top", "bottom"}:
            raise ValueError("Status placement must be top or bottom")
        if interval is not None and (not isfinite(interval) or interval <= 0):
            raise ValueError("Status interval must be finite and positive")
        self._register(
            self.status_fields, name, StatusField(render, placement, interval)
        )

    def register_observer(self, callback: Callable[[Context], None]) -> None:
        """Observe each service snapshot or live event for the current thread."""
        self.observers.append(callback)

    @staticmethod
    def _register(entries, name, value):
        if name in entries:
            raise ValueError(f"Duplicate mfx registration {name!r}")
        entries[name] = value


async def load_extensions(registry, configs):
    installed = metadata.entry_points(group="msgflux.mfx_extensions") if configs else ()
    for name, config in configs.items():
        try:
            if config.factory is not None:
                setup = load_factory(config.factory)
            else:
                matches = [entry for entry in installed if entry.name == name]
                if len(matches) != 1:
                    raise ValueError(
                        "configure a factory or install one matching entry point"
                    )
                setup = matches[0].load()
            result = setup(registry, **config.options)
            if isawaitable(result):
                await result
        except Exception as error:
            raise ValueError(f"mfx extension {name!r}: {error}") from error
