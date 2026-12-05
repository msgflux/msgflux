"""Panel content contracts and viewport state for mfx."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

_NORMAL_WIDTH = 0.4
_EXPANDED_WIDTH = 0.75


@dataclass(frozen=True)
class PanelOption:
    key: str
    label: str
    detail: str = ""


@dataclass(frozen=True)
class PanelContent:
    """Rendered rows for the supplied width, with optional heading and status."""

    rows: tuple[str, ...]
    heading: str = ""
    status: str = ""
    target_row: int | None = None
    options: tuple[PanelOption, ...] = ()
    selected_option: str | None = None
    menu_title: str = ""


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
    def __init__(self):
        self.tabs = []
        self.active = 0
        self.width_ratio = _NORMAL_WIDTH
        self.resizing = False
        self.focused = False
        self.scroll_drag = None

    def __bool__(self):
        return bool(self.tabs)

    @property
    def current(self):
        return self.tabs[self.active]

    def open(self, tab):
        for index, existing in enumerate(self.tabs):
            if existing.key == tab.key:
                tab.scroll = existing.scroll
                self.tabs[index] = tab
                self.active = index
                return
        self.active = len(self.tabs)
        self.tabs.append(tab)

    def close(self, index):
        self.tabs.pop(index)
        self.active = max(
            0, min(self.active - (index < self.active), len(self.tabs) - 1)
        )
        if not self.tabs:
            self.focused = False
            self.scroll_drag = None

    def close_key(self, key):
        for index, tab in enumerate(self.tabs):
            if tab.key == key:
                self.close(index)
                return True
        return False

    def move(self, amount):
        self.active = max(0, min(self.active + amount, len(self.tabs) - 1))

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
