"""Panel content contracts and viewport state for mfx."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import msgspec

_NORMAL_WIDTH = 0.4
_EXPANDED_WIDTH = 0.75


class PanelArea(msgspec.Struct, frozen=True):
    """A named area of the side panel with a label for each header width."""

    key: str
    label: str
    short_label: str
    empty_message: str
    contextual: bool = False
    directory_header: bool = False


DEFAULT_PANEL_AREAS = MappingProxyType(
    {
        area.key: area
        for area in (
            PanelArea(
                "files",
                "Files",
                "Files",
                "Open a file link to preview it here.",
                contextual=True,
            ),
            PanelArea(
                "changes", "Changes", "Diff", "No changes to show.", contextual=True
            ),
            PanelArea(
                "outputs",
                "Outputs",
                "Out",
                "Click a tool result to open it here.",
                contextual=True,
            ),
        )
    }
)
PANEL_AREAS = tuple(DEFAULT_PANEL_AREAS)


@dataclass(frozen=True)
class PanelOption:
    key: str
    label: str
    detail: str = ""
    workspace_path: bool = False
    short_label: str = ""


@dataclass(frozen=True)
class PanelContent:
    """Rendered rows for the supplied width, with optional heading and status."""

    rows: Sequence[str]
    heading: str = ""
    status: str = ""
    target_row: int | None = None
    options: tuple[PanelOption, ...] = ()
    selected_option: str | None = None
    menu_title: str = ""
    menu_action: PanelOption | None = None
    fill_options: bool = False
    highlight_rows: frozenset[int] = frozenset()
    row_actions: tuple[str | None, ...] = ()
    menu_choices: tuple[PanelOption, ...] = ()
    selected_choice: str | None = None
    activity_spans: tuple[tuple[range, str], ...] = ()


@dataclass
class PanelTab:
    """A view with a stable, unique key and an optional asynchronous refresh."""

    key: str
    title: str
    render: Callable[[int, str], PanelContent]
    refresh: Callable[[], Awaitable[bool]] | None = None
    jump: bool = False
    scroll: int = 0
    select_option: Callable[[str], None] | None = None
    option_scroll: int = 0
    area: str = "files"
    reveal_option: bool = False
    find: Callable[[str], None] | None = None
    next_match: Callable[[], None] | None = None
    rendering: bool = False
    sections: tuple[PanelSection, ...] = ()
    reset_scroll_on_option: bool = True
    on_scroll: Callable[[], None] | None = None
    move_menu_selection: Callable[[int], None] | None = None
    handle_key: Callable[[str], bool] | None = None

    def choose(self, key):
        if self.reset_scroll_on_option:
            self.scroll = 0
        self.select_option(key)


class PanelSection(msgspec.Struct, kw_only=True):
    """One independently navigable view in a vertical panel composition."""

    tab: PanelTab
    minimum: int = 3
    preferred: int | None = None
    collapsed: bool = False
    preferred_height: Callable[[], int | None] | None = None


def section_heights(sections, height, *, focused=0):
    """Keep headers visible and give the focused preview priority in tight layouts."""
    start = max(0, min(focused, len(sections) - height))
    sizes = [int(start <= index < start + height) for index in range(len(sections))]
    remaining = height - sum(sizes)
    expanded = [
        index
        for index, section in enumerate(sections)
        if sizes[index] and not section.collapsed
    ]
    targets = {index: _section_targets(sections[index]) for index in expanded}
    priority = expanded
    if remaining < sum(minimum - 1 for minimum, _ in targets.values()):
        priority = sorted(expanded, key=lambda index: index != focused)
    for index in priority:
        minimum, _ = targets[index]
        extra = min(remaining, minimum - 1)
        sizes[index] += extra
        remaining -= extra
    for index in expanded:
        _, preferred = targets[index]
        if preferred is not None:
            extra = min(remaining, max(0, preferred - sizes[index]))
            sizes[index] += extra
            remaining -= extra
    flexible = [index for index in expanded if targets[index][1] is None]
    if flexible:
        share, remainder = divmod(remaining, len(flexible))
        for order, index in enumerate(flexible):
            sizes[index] += share + (order < remainder)
    return sizes


def _section_targets(section):
    minimum = max(1, section.minimum)
    if section.preferred_height is None:
        return minimum, section.preferred
    preferred = section.preferred_height()
    if preferred is None:
        return minimum, section.preferred
    preferred = max(2, preferred)
    return min(minimum, preferred), preferred


@dataclass(frozen=True)
class PanelScrollbar:
    x: int
    top: int
    height: int
    thumb: int
    thumb_size: int
    maximum: int

    @classmethod
    def for_view(cls, x, top, height, total, scroll):
        if height < 2 or total <= height:
            return None
        size = min(height - 1, max(1, round(height * height / total)))
        maximum = total - height
        thumb = top + round((height - size) * scroll / maximum)
        return cls(x, top, height, thumb, size, maximum)

    def offset(self, row):
        if self.thumb <= row < self.thumb + self.thumb_size:
            return row - self.thumb
        return self.thumb_size // 2

    def scroll_at(self, row, offset):
        travel = self.height - self.thumb_size
        position = max(0, min(travel, row - self.top - offset))
        return round(position * self.maximum / travel)


class Panel:
    def __init__(
        self, areas: Mapping[str, PanelArea] | None = None, *, initial_area=None
    ):
        self.tabs = []
        self.areas = DEFAULT_PANEL_AREAS if areas is None else areas
        self.area = initial_area if initial_area is not None else next(iter(self.areas))
        self._selected = {}
        self._preview = None
        self._inspector = None
        self._last_inspectors = {}
        self._inspector_focus = False
        self._visible = False
        self.allow_auto_open = True
        self.width_ratio = _NORMAL_WIDTH
        self.resizing = False
        self.focused = False
        self.scroll_drag = None
        self.directory: PanelTab | None = None
        self.directory_visible = False
        self.find_query: str | None = None
        self.default_tabs: dict[str, PanelTab] = {}
        self._collapsed_directories: set[str] = set()
        self._focused_sections: dict[str, str] = {}

    def __bool__(self):
        return self._visible or self._preview is not None or self._inspector is not None

    @property
    def inspecting(self):
        return self._preview is None and self._inspector is not None

    def inspect(self, tab):
        if self._inspector is None:
            self._inspector_focus = self.focused
        self._inspector = tab
        self._last_inspectors[tab.area] = tab
        self.focused = True

    def reopen_inspector(self, area):
        if self._preview is not None or any(tab.area == area for tab in self.tabs):
            return False
        if tab := self._last_inspectors.get(area):
            self.inspect(tab)
            return True
        return False

    def close_inspector(self):
        if not self.inspecting:
            return False
        self._inspector = None
        self.focused = self._inspector_focus
        return True

    @property
    def display_area(self):
        return self._preview.area if self._preview is not None else self.area

    @property
    def header_areas(self):
        return tuple(
            area
            for area in self.areas.values()
            if not area.contextual or area.key == self.display_area
        )

    @property
    def items(self):
        if self.inspecting:
            return []
        return [
            index
            for index, tab in enumerate(self.tabs)
            if tab.area == self.display_area
        ]

    @property
    def active(self):
        if self._preview is not None:
            return self.tabs.index(self._preview)
        key = self._selected.get(self.area)
        return next(
            (index for index, tab in enumerate(self.tabs) if tab.key == key), None
        )

    @property
    def current(self):
        if self.inspecting:
            return self._inspector
        if self.display_area == "files" and self.directory is not None:
            if self.directory_visible or self.active is None:
                return self.directory
        if (directory := self.area_directory) is not None and self.directory_open:
            return directory
        if (index := self.active) is not None:
            return self.tabs[index]
        area = self.area
        if tab := self.default_tabs.get(area):
            return tab
        empty_message = self.areas[area].empty_message
        return PanelTab(
            f"empty:{area}",
            area,
            lambda *_: PanelContent((empty_message,)),
            area=area,
        )

    @property
    def area_directory(self):
        area = self.display_area
        if (
            self._preview is None
            and not self.inspecting
            and self.areas[area].directory_header
        ):
            return self.default_tabs.get(area)
        return None

    @property
    def directory_open(self):
        return self.active is None or self.area not in self._collapsed_directories

    def toggle_area_directory(self):
        if self.active is None:
            return
        if self.directory_open:
            self._collapsed_directories.add(self.area)
        else:
            self._collapsed_directories.discard(self.area)

    @property
    def focused_section(self):
        current = self.current
        if not current.sections:
            return None
        focused = self._focused_sections.get(current.key)
        return next(
            (section for section in current.sections if section.tab.key == focused),
            current.sections[0],
        )

    def focus_section(self, section):
        self._focused_sections[self.current.key] = section.tab.key

    def move_section(self, amount):
        sections = self.current.sections
        index = sections.index(self.focused_section)
        self.focus_section(sections[(index + amount) % len(sections)])

    def open(self, tab, *, activate=True):
        if tab.area not in self.areas:
            raise ValueError(f"Unknown panel area: {tab.area}")
        for index, existing in enumerate(self.tabs):
            if existing.key == tab.key:
                tab.scroll = existing.scroll
                tab.option_scroll = existing.option_scroll
                self.tabs[index] = tab
                break
        else:
            index = len(self.tabs)
            self.tabs.append(tab)
        self._selected.setdefault(tab.area, tab.key)
        if activate:
            self.select(index)

    def preview(self, tab):
        self.open(tab, activate=False)
        self._preview = tab

    def select(self, index):
        tab = self.tabs[index]
        if self._preview is tab:
            return
        self.select_area(tab.area)
        if tab.area == "files":
            self.directory_visible = False
        if self.areas[tab.area].directory_header:
            self._collapsed_directories.add(tab.area)
        self._selected[tab.area] = tab.key

    def select_area(self, area):
        if area not in self.areas:
            raise ValueError(f"Unknown panel area: {area}")
        self.area = area
        self._preview = None
        self._inspector = None
        self._visible = True

    def show_default(self):
        self._selected.pop(self.area, None)
        self._collapsed_directories.discard(self.area)

    def cycle_area(self, amount):
        areas = tuple(self.areas)
        index = areas.index(self.display_area)
        if not amount:
            return self.display_area
        direction = 1 if amount > 0 else -1
        ordered = (
            areas[(index + direction * step) % len(areas)]
            for step in range(1, len(areas) + 1)
        )
        visible = tuple(key for key in ordered if not self.areas[key].contextual)
        return (
            visible[(abs(amount) - 1) % len(visible)] if visible else self.display_area
        )

    def hide(self):
        self._visible = False
        self._preview = None
        self._inspector = None
        self.focused = self.resizing = False
        self.scroll_drag = None

    def close(self, index, *, keep_visible=False):
        tab = self.tabs.pop(index)
        keep_visible = keep_visible or (
            self._visible and (self._preview is tab or self.area in self.default_tabs)
        )
        if self._preview is tab:
            self._preview = None
        if self._selected.get(tab.area) == tab.key:
            same_area = [item for item in self.tabs if item.area == tab.area]
            self._selected.pop(tab.area, None)
            if same_area:
                self._selected[tab.area] = same_area[0].key
        if not self.tabs and not keep_visible and self._inspector is None:
            self.hide()

    def close_key(self, key):
        for index, tab in enumerate(self.tabs):
            if tab.key == key:
                self.close(index)
                return True
        return False

    def move(self, amount):
        items = self.items
        if items:
            active = items.index(self.active) if self.active in items else 0
            self.select(items[max(0, min(active + amount, len(items) - 1))])

    def toggle_width(self):
        self.width_ratio = _NORMAL_WIDTH if self.expanded else _EXPANDED_WIDTH

    @property
    def expanded(self):
        return self.width_ratio > _NORMAL_WIDTH

    def resize(self, column, width):
        self.width_ratio = min(1.0, max(0.0, (width - column) / width))

    def fitted_width(self, width):
        if width < 40:
            return width
        return min(width - 16, max(24, round(width * self.width_ratio)))
