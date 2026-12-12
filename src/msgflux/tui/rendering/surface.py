# Adapted from Pydantic AI Pax (51ab4e437), ui/prompt/prompt_surface.py.
# The MIT License (MIT)
#
# Copyright (c) Pydantic Services Inc. 2024 to present
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Draw a pinned composer and scrollable transcript with termflow."""

import asyncio
import os
import re
from contextlib import asynccontextmanager, suppress
from functools import lru_cache
from shutil import get_terminal_size
from time import monotonic

import msgspec
from prompt_toolkit.utils import get_cwidth
from termflow.ansi import fg_color, make_clipboard_copy
from termflow.ansi.utils import visible_length, wrap_ansi
from termflow.live import DEFAULT, Rect, ScreenBuffer, render_diff
from termflow.live.buffer import BOLD, REVERSE, WIDE_TAIL
from termflow.tui.layout import truncate

from msgflux.tui.activity import ToolCard
from msgflux.tui.builtin.approvals import ApprovalPicker
from msgflux.tui.builtin.tool_formatters import ShellCommand
from msgflux.tui.dialogs.choice_picker import ChoicePicker
from msgflux.tui.dialogs.effort_picker import EffortPicker
from msgflux.tui.dialogs.model_picker import AccountPicker, ModelPicker
from msgflux.tui.panels import (
    PanelContent,
    PanelScrollbar,
    PanelSection,
    PanelTab,
    section_heights,
)
from msgflux.tui.rendering.markdown import (
    markdown_rows,
    one_line,
    panel_links,
    safe,
    shorten_path,
)
from msgflux.tui.rendering.palette import (
    ACCENT,
    MUTED,
    activity_background,
    semantic_color,
)
from msgflux.tui.rendering.shell import shell_command_ansi
from msgflux.tui.subagents import SubagentCard
from msgflux.tui.terminal.terminal_output import TerminalOutput
from msgflux.utils.errors import exception_message

# The terminal modes below follow Pax's alternate-screen path.
_ENTER = (
    "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?2004h\x1b[>4;1m\x1b[>5u"
    "\x1b[?1002h\x1b[?1006h\x1b[?1004h"
)
_LEAVE = (
    "\x1b[?1004l\x1b[?1006l\x1b[?1002l\x1b[<u\x1b[>4;0m\x1b[?2004l"
    "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l"
)
_TOOL_DOTS = {"Done": "#6ed391", "Failed": "#ff707a", "Running": None}
_TOOL_HEADING_COLOR = "#c9c9c9"
_TOOL_NAME_COLOR = "#eeeeee"
_MUTED_COLOR = "#999999"
# Keep multiple layouts of the 300-entry history across terminal resizes.
_HISTORY_ROWS_CACHE_SIZE = 1024
_HISTORY_SLICE_SECONDS = 0.006


@lru_cache(maxsize=_HISTORY_ROWS_CACHE_SIZE)
def _message_rows(role, text, width, accent):
    if role in {"assistant", "commentary"}:
        return markdown_rows(text, width, accent)
    if role == "/status":
        return (f"{fg_color(accent)}{role}\x1b[0m", *_status_rows(text, width), "")
    if role == "reasoning":
        color = fg_color("#909090")
        rows = _plain_rows(text, max(1, width - 2))
        return (
            *(
                f"{color}{'◇ ' if index == 0 else '  '}{row}"
                for index, row in enumerate(rows)
            ),
            "",
        )
    rows = _plain_rows(text, width)
    if role == "user":
        rows = [f"{fg_color('#eeeeee')}{row}" for row in rows]
    elif role in {"fold", "task", "usage"}:
        return tuple(f"{fg_color('#909090')}{row}" for row in rows)
    elif role == "run_timing":
        return (*(f"{fg_color(_MUTED_COLOR)}{row}" for row in rows), "")
    elif role == "service" or role.startswith("/"):
        title = "Service" if role == "service" else role
        return (f"{fg_color(accent)}{title}\x1b[0m", *rows, "")
    return (*rows, "")


def _status_rows(text, width):
    muted = fg_color(_MUTED_COLOR)
    header, *fields = safe(text).expandtabs().split("\n")
    name, gap, version = header.partition(" ")
    lines = [f"{name}{gap}{muted}{version}\x1b[0m"]
    for field in fields:
        label, gap, value = field.partition("  ")
        lines.append(f"{muted}{label}\x1b[0m{gap}{value}" if gap else field)
    return wrap_ansi("\n".join(lines), width, break_words=True)


# After sanitizing controls and expanding tabs, printable Latin-1 occupies
# one cell per character. Other scripts may need wide or combining cells.
_OUTSIDE_LATIN1 = re.compile(r"[^\x00-\xff]")


def _plain_rows(text, width):
    text = safe(text).expandtabs()
    if width > 0 and (text.isascii() or not _OUTSIDE_LATIN1.search(text)):
        lines = text.removesuffix("\n").split("\n")
        if all(len(line) <= width for line in lines):
            return lines
        return [
            line[start : start + width]
            for line in lines
            for start in range(0, max(1, len(line)), width)
        ]
    return wrap_ansi(text, width, break_words=True)


@lru_cache(maxsize=512)
def _completed_streaming_line_rows(line, width):
    return tuple(_plain_rows(line, width))


@lru_cache(maxsize=1)
def _streaming_rows(text, width):
    if width <= 0:
        return (*_plain_rows(text, width), "")
    *complete, tail = text.split("\n")
    rows = []
    for line in complete:
        wrap = _completed_streaming_line_rows if len(line) <= 4096 else _plain_rows
        rows.extend(wrap(line, width))
    if tail or not rows:
        rows.extend(_plain_rows(tail, width))
    return (*rows, "")


@lru_cache(maxsize=_HISTORY_ROWS_CACHE_SIZE)
def _tool_rows(name, parts, result, status, width, accent):
    dot = _TOOL_DOTS.get(status, "#909090") or accent
    title = f"{fg_color(dot)}● {_tool_title(name, parts, accent)}"
    heading = wrap_ansi(title, width, break_words=True)
    body = (
        wrap_ansi(safe(result).expandtabs(), max(1, width - 4), break_words=True)
        if result
        else []
    )
    muted = fg_color(_MUTED_COLOR)
    output = (
        (f"{muted}  └ {body[0]}", *(f"{muted}    {line}" for line in body[1:]))
        if body
        else ()
    )
    return (*heading, *output, "")


def _tool_title(name, parts, accent):
    arguments = "".join(
        shell_command_ansi(part.text, accent, _TOOL_HEADING_COLOR)
        if isinstance(part, ShellCommand)
        else one_line(part)
        for part in parts
    )
    name = f"{fg_color(_TOOL_NAME_COLOR)}\x1b[1m{one_line(name)}\x1b[22m"
    return name + (f"{fg_color(_TOOL_HEADING_COLOR)} {arguments}" if arguments else "")


def _subagent_rows(card, width, mode, accent, *, prefix=""):
    available = max(1, width - get_cwidth(prefix))
    title = truncate(one_line(card.title(mode)), available)
    yield f"{prefix}{fg_color(accent)}{title}\x1b[0m", False, card
    if not card.expanded_in(mode):
        return
    branch = f"{prefix}  │ " if available >= 14 else prefix
    remaining = max(1, width - get_cwidth(branch))
    for entry in card.entries:
        if isinstance(entry, SubagentCard):
            yield from _subagent_rows(entry, width, mode, accent, prefix=branch)
        elif isinstance(entry, ToolCard):
            if entry.change is not None:
                for row in _change_rows(entry.change, entry.status, remaining, accent):
                    if row:
                        yield f"{branch}{row}", False, entry
            else:
                mark = _TOOL_DOTS.get(entry.status) or _MUTED_COLOR
                title = _tool_title(
                    entry.name, entry.argument_parts or (entry.arguments,), accent
                )
                line = truncate(f"{fg_color(mark)}↳ {title}", remaining)
                yield (
                    f"{branch}{line}\x1b[0m",
                    False,
                    entry if entry.has_output else None,
                )
        else:
            for line in _plain_rows(entry.text, remaining):
                yield f"{branch}{line}", False, None


@lru_cache(maxsize=_HISTORY_ROWS_CACHE_SIZE)
def _change_rows(change, status, width, accent):
    dot = fg_color(_TOOL_DOTS.get(status) or accent)
    title = f"{dot}● " + _tool_title(
        change.operation.capitalize(), (f"path={change.path}",), accent
    )
    summary = f"{fg_color(_MUTED_COLOR)}  └ {change.summary or 'View diff'}  ↗"
    return (
        *wrap_ansi(title, width, break_words=True),
        *wrap_ansi(summary, width, break_words=True),
        "",
    )


def _draft_rows(text, cursor, width):
    rows = [""]
    column = 0
    for index, character in enumerate(safe(text).replace("\t", "⇥")):
        cells = get_cwidth(character)
        if character == "\n":
            if index == cursor:
                position = (len(rows) - 1, column)
            rows.append("")
            column = 0
            continue
        if column and column + cells > width:
            rows.append("")
            column = 0
        if index == cursor:
            position = (len(rows) - 1, column)
        rows[-1] += character
        column += cells
    if cursor == len(text):
        position = (len(rows) - 1, column)
    return rows, position


class PanelViewport(msgspec.Struct):
    tab: PanelTab | None = None
    section: PanelSection | None = None
    rect: Rect | None = None
    content_rect: Rect | None = None
    options: dict[int, str] = msgspec.field(default_factory=dict)
    menu_choices: dict[tuple[int, int], str] = msgspec.field(default_factory=dict)
    actions: dict[int, str] = msgspec.field(default_factory=dict)
    page: int = 0
    option_page: int = 0
    scroll_max: int = 0
    option_scroll_max: int = 0
    scrollbar: PanelScrollbar | None = None

    def scroll_to(self, position, *, options=False):
        if self.tab is None:
            return
        maximum = self.option_scroll_max if options else self.scroll_max
        position = min(max(0, position), maximum)
        previous = self.tab.option_scroll if options else self.tab.scroll
        if position == previous:
            return
        if self.tab.on_scroll is not None:
            self.tab.on_scroll()
        if options:
            self.tab.option_scroll = position
        else:
            self.tab.scroll = position

    def map_actions(self, actions, *, offset, scroll, top, height):
        for index, action in enumerate(actions, start=offset):
            if action and scroll <= index < scroll + height:
                self.actions[top + index - scroll] = action


class Surface:
    def __init__(self, output, accent, *, panel_light=False):
        self.output = output
        self.writer = TerminalOutput(output)
        self._terminal_title = None
        self.accent = accent
        self.accent_color = int(accent[1:], 16)
        self.panel = 0x212121
        self.panel_light = panel_light
        self.panel_bg = DEFAULT if panel_light else 0x181619
        self.panel_fg = DEFAULT if panel_light else 0xEEEEEE
        self.panel_accent = (
            0x745500
            if panel_light
            else int(ACCENT[1:], 16)
            if accent.casefold() == "#ffc300"
            else self.accent_color
        )
        self.panel_muted = int(semantic_color(MUTED, light=panel_light)[1:], 16)
        self.panel_highlight = 0xFFF0B8 if panel_light else 0x393021
        self.user_panel = 0x3E3E3E
        self.paper = 0xEEEEEE
        self.previous = None
        self.cursor = None
        self.size = None
        self.scroll = 0
        self.page = 1
        self.fold_rows = {}
        self.fold_anchor = None
        self.picker_rows = {}
        self.approval_rect = None
        self.panel_rect = None
        self.panel_view = PanelViewport()
        self.panel_sections = []
        self.panel_tabs = {}
        self.panel_header = {}
        self.directory_button = None
        self.area_directory_row = None
        self.panel_find_button = None
        self.panel_find_cursor = None
        self.link_rows = {}
        self.history_rect = None
        self.history_pending = False
        self._history_revision = None
        self._history_depth = None
        self._history_width = None
        self.clear_selection()

    def clear_selection(self):
        self.selection_rect = None
        self.selection_anchor = self.selection_end = None
        self.selecting = False

    def begin_selection(self, x, y):
        self.clear_selection()
        viewport = self.panel_view_at(y)
        for rect in (self.history_rect, viewport.content_rect):
            if rect and (
                rect.x <= x < rect.x + rect.width and rect.y <= y < rect.y + rect.height
            ):
                self.selection_rect = rect
                self.selection_anchor = (y, x)
                self.selecting = True
                return

    @property
    def panel_content_rect(self):
        return self.panel_view.content_rect

    @property
    def panel_options(self):
        return self.panel_view.options

    @property
    def panel_page(self):
        return self.panel_view.page

    @property
    def panel_option_page(self):
        return self.panel_view.option_page

    @property
    def panel_scrollbar(self):
        return self.panel_view.scrollbar

    def panel_view_at(self, y):
        return next(
            (
                view
                for view in self.panel_sections
                if view.rect.y <= y < view.rect.y + view.rect.height
            ),
            self.panel_view,
        )

    def panel_view_for(self, key):
        return next(
            (
                view
                for view in (self.panel_view, *self.panel_sections)
                if view.tab and view.tab.key == key
            ),
            None,
        )

    def drag_selection(self, x, y):
        if self.selecting:
            rect = self.selection_rect
            self.selection_end = (
                min(max(y, rect.y), rect.y + rect.height - 1),
                min(max(x, rect.x), rect.x + rect.width - 1),
            )

    def finish_selection(self, x, y):
        if not self.selecting:
            return False
        if self.selection_end is None and self.selection_anchor == (y, x):
            self.clear_selection()
            return True
        self.drag_selection(x, y)
        self.selecting = False
        return False

    def selection_spans(self, frame):
        if self.selection_end is None:
            return
        (top, left), (bottom, right) = sorted(
            (self.selection_anchor, self.selection_end)
        )
        rect = self.selection_rect
        for row in range(top, bottom + 1):
            start = row * frame.width + (left if row == top else rect.x)
            stop = row * frame.width + (
                right + 1 if row == bottom else rect.x + rect.width
            )
            if frame.chars[start] == WIDE_TAIL:
                start -= 1
            if stop < (row + 1) * frame.width and frame.chars[stop] == WIDE_TAIL:
                stop += 1
            yield start, stop

    def selected_text(self):
        if self.previous is None:
            return ""
        return "\n".join(
            "".join(self.previous.chars[start:stop]).rstrip()
            for start, stop in self.selection_spans(self.previous)
        )

    def highlight_selection(self, frame):
        if self.selection_rect not in (self.history_rect, self.panel_content_rect):
            self.clear_selection()
            return
        spans = tuple(self.selection_spans(frame))
        if self.previous is None or any(
            frame.chars[start:stop] != self.previous.chars[start:stop]
            for start, stop in spans
        ):
            self.clear_selection()
            return
        for start, stop in spans:
            for index in range(start, stop):
                frame.attrs[index] |= REVERSE

    @asynccontextmanager
    async def opened(self):
        with self.writer.opened():
            try:
                self._write(_ENTER)
                await self.drain()
                yield
            finally:
                # Finish any partial frame before changing terminal modes again.
                self._write(_LEAVE)
                self.set_title(None)
                with suppress(TimeoutError):
                    async with asyncio.timeout(1):
                        await self.drain()

    async def drain(self):
        await self.writer.drain()

    def set_title(self, title):
        if title == self._terminal_title:
            return
        if title is None:
            self._write("\x1b[23;0t")
        else:
            if self._terminal_title is None:
                self._write("\x1b[22;0t")
            self._write(f"\x1b]0;{one_line(title)}\x1b\\")
        self._terminal_title = title

    def dimensions(self):
        with suppress(OSError, ValueError):
            size = os.get_terminal_size(self.output.fileno())
            if all(size):
                return size
        return get_terminal_size()

    def paint(
        self,
        transcript,
        draft,
        thread,
        status,
        size,
        *,
        matches=(),
        selection=0,
        widgets=(),
        status_bars=("", ""),
        wrap_status=False,
        picker=None,
        login=None,
        panel=None,
        animation="",
    ):
        modal = picker is not None or login is not None
        self.prepare_frame(size, modal=modal)
        width, height = size
        self.set_title(thread.title)
        if width < 4 or height < 3:
            self.previous = self.cursor = None
            return
        frame = ScreenBuffer(width, height)
        region = self.transcript_layout(
            frame, self.visible_panel(panel, picker, modal, width)
        )
        margin, content_width = region.rect.x, region.width
        if picker is not None and not isinstance(picker, ApprovalPicker):
            self.draw_picker(region, picker)
            self.present(frame, None)
            return
        if content_width == 0:
            self.history_rect = None
            self.highlight_selection(frame)
            self.present(frame, None)
            return
        rows, (cursor_row, cursor_column) = _draft_rows(
            draft.text, draft.cursor_position, content_width - 2
        )
        upper_status, lower_status = status_bars
        inline_status = (
            status
            if status in {"Ready", "Running", "Interrupting"}
            and content_width >= len(status) + 4
            and height >= 3 + bool(lower_status)
            else ""
        )
        footer_status = "" if inline_status else status
        footer = self.status_footer(
            footer_status, lower_status, content_width, height, wrap=wrap_status
        )
        footer_rows = len(footer)
        composer_height = min(len(rows), 20, max(1, height - 3 - footer_rows))
        start = max(0, min(cursor_row, len(rows) - composer_height))
        top = height - composer_height - footer_rows
        header_rows = 1
        separator = int(top > header_rows)
        available = top - header_rows - separator
        menu_height = min(len(matches), 5, max(0, available - 1))
        widget_height = min(len(widgets), 3, max(0, available - menu_height - 1))
        visible = available - menu_height - widget_height
        self.page = max(1, visible)

        self.header(region, thread.model or "default model", upper_status, animation)
        self.history(region, transcript, header_rows, visible, margin)
        below = header_rows + visible
        for row, line in enumerate(widgets[:widget_height], start=below):
            region.text(0, row, one_line(line), fg=self.accent_color)
        self.menu(region, matches, selection, below + widget_height, menu_height)
        if separator:
            self.prompt_separator(region, top - 1, inline_status)
        for index, line in enumerate(rows[start : start + composer_height]):
            y = top + index
            if index + start == 0:
                region.text(0, y, "➤", fg=self.accent_color)
            region.text(2, y, line)
        for y, (message, fields) in enumerate(footer, start=height - footer_rows):
            self.status_line(region, y, message, fields)

        cursor = (
            top + cursor_row - start + 1,
            margin + min(content_width, cursor_column + 3),
        )
        if login is not None or isinstance(picker, ApprovalPicker):
            cursor = self.draw_modal(frame, login, picker, top)
        self.highlight_selection(frame)
        self.present(frame, self.panel_find_cursor or cursor)

    @staticmethod
    def visible_panel(panel, picker, modal, width):
        if not modal:
            return panel
        if isinstance(picker, ApprovalPicker) and picker.diff_key and width >= 40:
            return panel
        return None

    def draw_modal(self, frame, login, picker, prompt_top):
        self.history_rect = None
        if login is not None:
            return self.draw_login(frame, login)
        self.draw_approval_dialog(frame, picker, prompt_top)
        return None

    def prepare_frame(self, size, *, modal):
        self.history_pending = False
        if size != self.size or modal:
            self.clear_selection()
            self.history_rect = None
        self.size = size
        self.fold_rows.clear()
        self.approval_rect = None
        self.picker_rows.clear()
        self.link_rows.clear()
        self.panel_tabs.clear()
        self.panel_header.clear()
        self.directory_button = None
        self.area_directory_row = None
        self.panel_find_button = None
        self.panel_find_cursor = None
        self.panel_rect = None
        self.panel_view = PanelViewport()
        self.panel_sections.clear()

    def transcript_layout(self, frame, panel):
        width = frame.width
        if panel:
            panel_width = panel.fitted_width(width)
            width -= panel_width
            self.panel_rect = Rect(width, 0, panel_width, frame.height)
            self.draw_panel(frame.region(self.panel_rect), panel)
        margin = min(4, max(0, (width - 48) // 12))
        return frame.region(Rect(margin, 0, width - 2 * margin, frame.height))

    def draw_panel(self, region, panel):
        region.fill(bg=self.panel_bg)
        for y in range(region.height):
            region.text(0, y, "│", fg=self.panel_accent, bg=self.panel_bg)
        self.draw_panel_header(region, panel)
        top = 1 + (region.height >= 12)
        items = panel.items
        active = panel.active
        count = min(len(items), max(1, (region.height - 2) // 3))
        workspace = panel.area_directory
        if workspace is None:
            self.draw_panel_tabs(region, panel, items, active, count, top)
            top += count + (bool(count) and region.height >= 12)
        else:
            bottom = region.height - count
            self.draw_panel_tabs(
                region, panel, items, active, count, bottom, below=True
            )
            region = region.sub(Rect(0, 0, region.width, bottom))
            if top < region.height:
                self.area_directory_row = region.rect.y + top
                indicator = "▾" if panel.directory_open else "▸"
                region.text(
                    2,
                    top,
                    truncate(
                        f"{indicator} {one_line(workspace.title)}", region.width - 3
                    ),
                    fg=self.panel_fg,
                    attrs=BOLD,
                    bg=self.panel_bg,
                )
                top += 1
        directory = ""
        if (
            not panel.inspecting
            and panel.display_area == "files"
            and panel.directory is not None
        ):
            directory = "Back" if panel.directory_visible else "Directory"
        if (
            panel.find_query is not None
            and panel.current.find is not None
            and top < region.height - 2
        ):
            top = self.draw_panel_find(region, panel.find_query, top)
        current = panel.current
        if current.sections:
            self.draw_panel_sections(region, panel, current.sections, top)
        else:
            self.panel_view.tab = current
            self.draw_panel_content(region, self.panel_view, top, directory=directory)

    def draw_panel_tabs(self, region, panel, items, active, count, top, *, below=False):
        position = items.index(active) if active in items else 0
        first = min(position, len(items) - count)
        for y, index in enumerate(items[first : first + count], start=top):
            tab = panel.tabs[index]
            self.panel_tabs[y] = index
            bg = self.panel_bg
            region.sub(Rect(1, y, region.width - 2, 1)).fill(bg=bg)
            selected = index == active and (not below or not panel.directory_open)
            label = ("\u203a " if selected else "  ") + one_line(tab.title)
            region.text(
                2,
                y,
                truncate(label, region.width - (7 if below else 5)),
                fg=self.panel_accent if selected else self.panel_fg,
                bg=bg,
                attrs=BOLD if selected else 0,
            )
            region.text(region.width - 2, y, "\u00d7", fg=self.panel_accent, bg=bg)
            if below:
                symbol = "▾" if selected else "▸"
                region.text(region.width - 4, y, symbol, fg=self.panel_muted, bg=bg)

    def draw_panel_sections(self, region, panel, sections, top):
        height = max(0, region.height - top)
        focused_section = panel.focused_section
        focused_index = sections.index(focused_section)
        sizes = section_heights(sections, height, focused=focused_index)
        for section, rows in zip(sections, sizes):
            if not rows:
                continue
            block = region.sub(Rect(0, top, region.width, rows))
            view = PanelViewport(section.tab, section, block.rect)
            self.panel_sections.append(view)
            focused = section is focused_section
            if focused:
                self.panel_view = view
            indicator = "▸" if rows == 1 else "▾"
            block.text(
                2,
                0,
                truncate(
                    f"{indicator} {one_line(section.tab.title)}",
                    max(0, block.width - 3),
                ),
                fg=self.panel_accent if panel.focused and focused else self.panel_fg,
                attrs=BOLD,
                bg=self.panel_bg,
            )
            if rows > 1:
                self.draw_panel_content(block, view, 1)
            top += rows

    def draw_panel_find(self, region, query, top):
        available = max(0, region.width - 9)
        query = one_line(query)
        visible = query[-available:] if available else ""
        text = truncate(f"Find {visible}", region.width - 3)
        region.text(2, top, text, fg=self.panel_accent, bg=self.panel_bg)
        self.panel_find_cursor = (
            top + 1,
            region.rect.x + min(region.width - 1, 3 + visible_length(text)),
        )
        return top + 1

    def draw_panel_header(self, region, panel):
        x = 2
        areas = panel.header_areas
        labels = tuple(one_line(area.label) for area in areas)
        available = region.width - 7
        if (
            region.width < 30
            or sum(map(get_cwidth, labels)) + len(labels) - 1 > available
        ):
            labels = tuple(one_line(area.short_label) for area in areas)
        active = next(
            i for i, area in enumerate(areas) if area.key == panel.display_area
        )
        start = 0
        used = sum(get_cwidth(label) + 1 for label in labels[: active + 1]) - 1
        while start < active and used > available:
            used -= get_cwidth(labels[start]) + 1
            start += 1
        for area, label in zip(areas[start:], labels[start:]):
            if x + get_cwidth(label) > region.width - 5:
                break
            selected = panel.display_area == area.key
            end = region.text(
                x,
                0,
                label,
                fg=self.panel_accent if selected else self.panel_fg,
                bg=self.panel_bg,
                attrs=BOLD if selected else 0,
            )
            for column in range(x, end):
                self.panel_header[region.rect.x + column] = area
            x = end + 1
        for column, label, action in (
            (region.width - 4, "↔", "resize"),
            (region.width - 2, "\u00d7", "close"),
        ):
            if column > 0:
                region.text(column, 0, label, fg=self.panel_accent, bg=self.panel_bg)
                self.panel_header[region.rect.x + column] = action

    def draw_panel_content(self, region, view, top, *, directory=""):
        preview = view.tab
        width = max(1, region.width - 3)
        try:
            content = preview.render(width, f"#{self.panel_accent:06x}")
            if not isinstance(content, PanelContent):
                raise TypeError("A panel renderer must return PanelContent.")
        except Exception as error:
            content = PanelContent(tuple(_plain_rows(exception_message(error), width)))
        top = self.draw_panel_options(region, view, content, top)
        heading = _plain_rows(content.heading, width) if content.heading else ()
        heading_scrolls = bool(heading) and len(heading) > region.height - top - 2
        if not heading_scrolls:
            for line in heading:
                region.text(2, top, line, fg=self.panel_muted, bg=self.panel_bg)
                top += 1
        footer = view.section is None or bool(content.status or preview.find)
        height = max(0, region.height - top - footer)
        view.page = height
        rows, target = content.rows, content.target_row
        highlighted = content.highlight_rows
        action_offset = 0
        if heading_scrolls:
            action_offset = len(heading) + 1
            rows = (*heading, "", *rows)
            highlighted = {index + len(heading) + 1 for index in highlighted}
            if target is not None:
                target += len(heading) + 1
        if preview.jump and target is not None:
            preview.scroll = target
            preview.jump = False
        view.scroll_max = max(0, len(rows) - height)
        preview.scroll = max(0, min(preview.scroll, view.scroll_max))
        visible = rows[preview.scroll : preview.scroll + height]
        view.content_rect = Rect(
            region.rect.x + 2, region.rect.y + top, width, len(visible)
        )
        for index, line in enumerate(visible):
            row = preview.scroll + index
            color = next(
                (
                    color
                    for span, color in content.activity_spans
                    if row - action_offset in span
                ),
                None,
            )
            self.draw_panel_row(
                region,
                top + index,
                width,
                line,
                color,
                highlight=row in highlighted or (row == target and color is None),
            )
        view.map_actions(
            content.row_actions,
            offset=action_offset,
            scroll=preview.scroll,
            top=region.rect.y + top,
            height=len(visible),
        )
        view.scrollbar = self.draw_panel_scrollbar(
            region,
            top,
            height,
            len(rows),
            preview.scroll,
            markers=content.activity_spans,
            offset=action_offset,
        )
        self.draw_panel_footer(
            region, preview, content.status, directory, width, visible=footer
        )

    def draw_panel_row(self, region, y, width, line, color, *, highlight):
        bg = self.panel_bg
        if highlight:
            bg = self.panel_highlight
        elif color:
            bg = activity_background(color, light=self.panel_light)
        if color:
            marker = int(semantic_color(color, light=self.panel_light)[1:], 16)
            region.text(1, y, "▏", fg=marker, bg=self.panel_bg)
        if bg != self.panel_bg:
            region.sub(Rect(2, y, width, 1)).fill(bg=bg)
        region.ansi(2, y, line, bg=bg)

    def draw_panel_footer(self, region, preview, status, directory, width, *, visible):
        if not visible:
            return
        footer = region.height - 1
        start = region.width - 2
        if directory and region.width >= len(directory) + 4:
            start -= len(directory)
            self.directory_button = (
                region.rect.x + start,
                region.rect.x + start + len(directory),
                footer,
            )
            region.text(
                start, footer, directory, fg=self.panel_accent, bg=self.panel_bg
            )
        if preview.find is not None and start >= 10:
            shortcut = " (Ctrl+F)"
            hint = shortcut if start >= 10 + len(shortcut) else ""
            start -= 6 + len(hint)
            self.panel_find_button = (
                region.rect.x + start,
                region.rect.x + start + 4 + len(hint),
                region.rect.y + footer,
            )
            region.text(start, footer, "Find", fg=self.panel_accent, bg=self.panel_bg)
            region.text(start + 4, footer, hint, fg=self.panel_muted, bg=self.panel_bg)
        status_width = min(width, max(0, start - 3))
        region.text(
            2,
            footer,
            truncate(one_line(status), status_width),
            bg=self.panel_bg,
        )

    def directory_at(self, x, y):
        return self.panel_footer_at(self.directory_button, x, y)

    def panel_find_at(self, x, y):
        return self.panel_footer_at(self.panel_find_button, x, y)

    @staticmethod
    def panel_footer_at(button, x, y):
        return button is not None and button[2] == y and button[0] <= x < button[1]

    def draw_panel_options(self, region, view, content, top):
        preview = view.tab
        remaining = region.height - top
        if remaining < 5:
            return self.draw_compact_panel_options(region, view, content, top)
        if not (content.options or content.menu_action or content.menu_choices):
            return top
        width = max(1, region.width - 4)
        self.panel_menu_heading(region, view, content, top, width)
        if not content.options:
            return top + 1
        gap = int(region.height - top >= 10)
        remaining = region.height - top - 2 - gap
        count = min(
            len(content.options),
            remaining if content.fill_options else max(1, (remaining - 1) // 3),
        )
        if content.fill_options:
            view.option_page = count
        if preview.reveal_option:
            for index, option in enumerate(content.options):
                if option.key == content.selected_option:
                    preview.option_scroll = max(
                        index - count + 1, min(index, preview.option_scroll)
                    )
                    break
            preview.reveal_option = False
        view.option_scroll_max = len(content.options) - count
        preview.option_scroll = min(preview.option_scroll, view.option_scroll_max)
        first = preview.option_scroll
        for y, option in enumerate(
            content.options[first : first + count], start=top + 1 + gap
        ):
            self.draw_panel_option(region, view, content, option, y, width)
        divider_y = top + count + 1 + gap
        if content.fill_options:
            return divider_y
        region.text(2, divider_y, "─" * width, fg=self.panel_accent, bg=self.panel_bg)
        return divider_y + 1

    def draw_compact_panel_options(self, region, view, content, top):
        if content.menu_choices and region.height - top >= 2:
            self.draw_panel_menu_choices(
                region, view, content, top, max(1, region.width - 4)
            )
            return top + 1
        if (
            view.section is None
            or content.menu_action is None
            or region.height - top < 3
        ):
            return top
        self.panel_menu_heading(region, view, content, top, max(1, region.width - 4))
        return top + 1

    def draw_panel_option(self, region, view, content, option, y, width):
        selected = option.key == content.selected_option
        bg = self.panel_bg
        region.sub(Rect(1, y, region.width - 2, 1)).fill(bg=bg)
        view.options[region.rect.y + y] = option.key
        label = one_line(option.label)
        detail_space = max(0, width - min(visible_length(label), width // 2) - 2)
        detail = (
            truncate(option.detail, detail_space)
            if content.fill_options
            else option.detail
        )
        detail_width = visible_length(detail)
        if detail_width + 6 > width:
            detail, detail_width = "", 0
        if selected:
            region.text(2, y, "\u203a", fg=self.panel_accent, bg=bg, attrs=BOLD)
        label_width = width - 2 - (detail_width + 2 if detail else 0)
        fit_label = shorten_path if option.workspace_path else truncate
        region.text(
            4,
            y,
            fit_label(label, label_width),
            fg=self.panel_fg,
            bg=bg,
            attrs=BOLD if selected else 0,
        )
        if detail:
            region.ansi(2 + width - detail_width, y, detail, bg=bg)

    def panel_menu_heading(self, region, view, content, top, width):
        if content.menu_choices:
            self.draw_panel_menu_choices(region, view, content, top, width)
            return
        title_width = width
        if (action := content.menu_action) is not None:
            label = truncate(one_line(action.label), width)
            size = visible_length(label)
            title_width = max(0, width - size - 2)
            region.text(
                2 + width - size, top, label, fg=self.panel_accent, bg=self.panel_bg
            )
            view.options[region.rect.y + top] = action.key
        title = truncate(content.menu_title, title_width)
        region.ansi(2, top, f"\x1b[1m{title}\x1b[22m", bg=self.panel_bg)

    def draw_panel_menu_choices(self, region, view, content, top, width):
        choices = content.menu_choices
        labels = tuple(one_line(choice.label) for choice in choices)
        available = width - len(choices) + 1
        if sum(map(get_cwidth, labels)) > available:
            labels = tuple(
                one_line(choice.short_label or choice.label) for choice in choices
            )
        x = 2
        for index, (choice, label) in enumerate(zip(choices, labels)):
            limit = max(0, region.width - x - 1)
            room = min(limit, max(1, available - len(choices) + index + 1))
            selected = choice.key == content.selected_choice
            text = label[:1] if room == 1 else truncate(label, room)
            end = region.text(
                x,
                top,
                text,
                fg=self.panel_accent if selected else self.panel_fg,
                attrs=BOLD if selected else 0,
                bg=self.panel_bg,
            )
            for column in range(x, end):
                view.menu_choices[(region.rect.x + column, region.rect.y + top)] = (
                    choice.key
                )
            available -= end - x
            x = end + 1

    def draw_panel_scrollbar(
        self, region, top, height, total, scroll, *, markers=(), offset=0
    ):
        x = region.width - 1
        bar = PanelScrollbar.for_view(
            region.rect.x + x, region.rect.y + top, height, total, scroll
        )
        if bar is not None or (markers and height and total):
            height = min(height, total)
            track = {}
            for span, color in reversed(markers):
                marker = int(semantic_color(color, light=self.panel_light)[1:], 16)
                first = (span.start + offset) * height // total
                last = (span.stop - 1 + offset) * height // total
                for index in range(first, last + 1):
                    track[top + index] = marker
            for y in range(top, top + height):
                thumb = (
                    bar is not None
                    and bar.thumb <= region.rect.y + y < bar.thumb + bar.thumb_size
                )
                marker = track.get(y)
                glyph, fg, bg = "│", 0x909090, self.panel_bg
                if thumb:
                    glyph, fg = "█", self.panel_accent
                if marker is not None:
                    glyph, fg, bg = ("▊", fg, marker) if thumb else ("•", marker, bg)
                if bar is not None or marker is not None:
                    region.text(x, y, glyph, fg=fg, bg=bg)
        return bar

    def picker_at(self, x, y):
        box = self.approval_rect
        if box is None or box.x <= x < box.x + box.width:
            return self.picker_rows.get(y)
        return None

    def panel_at(self, x):
        return self.panel_rect is not None and (
            self.panel_rect.x <= x < self.panel_rect.x + self.panel_rect.width
        )

    def panel_link_at(self, x, y):
        return next(
            (
                uri
                for left, right, uri in self.link_rows.get(y, ())
                if left <= x < right
            ),
            None,
        )

    def draw_approval_dialog(self, frame, picker, prompt_top):
        available = self.panel_rect.x if self.panel_rect is not None else frame.width
        width = min(available, 76)
        bottom = min(frame.height, max(3, prompt_top - 1))
        height = min(bottom, max(6, len(picker.matches) + 3))
        left, top = (available - width) // 2, bottom - height
        self.approval_rect = Rect(left, top, width, height)
        box = frame.region(self.approval_rect)
        box.fill(bg=self.panel)
        box.sub(Rect(0, 0, width, 1)).fill(bg=self.accent_color)
        box.text(
            0,
            0,
            truncate(one_line(f" {picker.title} "), width),
            fg=0x181818,
            bg=self.accent_color,
            attrs=BOLD,
        )
        feedback = picker.typed_choice is not None
        first_row = 2 if feedback and height > 3 else 1
        if feedback and height > 3:
            field = picker.query or "Type feedback"
            box.text(
                1,
                1,
                truncate(one_line(field), width - 2),
                fg=self.paper,
                bg=self.user_panel,
            )
        self.page = max(1, height - first_row - 1)
        first = max(0, picker.index - self.page + 1)
        for y, (label, _) in enumerate(
            picker.matches[first : first + self.page], start=first_row
        ):
            index = first + y - first_row
            self.picker_rows[top + y] = index
            selected = index == picker.index
            if selected:
                box.text(1, y, "\u203a", fg=self.accent_color, bg=self.panel)
            box.text(
                3,
                y,
                truncate(one_line(label), width - 3),
                fg=self.paper,
                bg=self.panel,
                attrs=BOLD if selected else 0,
            )
        box.text(
            1,
            height - 1,
            truncate(picker.hint or "Enter select · Esc close", width - 2),
            fg=0xB0B0B0,
            bg=self.panel,
        )

    def draw_login(self, frame, login):
        width, height = min(frame.width, 76), min(frame.height, 14)
        left, top = (frame.width - width) // 2, (frame.height - height) // 2
        box = frame.region(Rect(left, top, width, height))
        box.fill(bg=self.panel)
        stage = {
            "account": "Account",
            "provider": "Provider",
            "api_key": "API key",
            "oauth": "OAuth",
        }[login.step]
        title = f" Login · {stage} "
        if login.step != "account":
            title += f"· {login.account} "
        box.sub(Rect(0, 0, width, 1)).fill(bg=self.accent_color)
        box.text(0, 0, one_line(title), fg=0x181818, bg=self.accent_color, attrs=BOLD)
        cursor = None
        if login.step in {"account", "provider"}:
            column = self.draw_login_choices(box, login)
            cursor = top + 2, left + column + 1
            if height == 3:
                return cursor
            escape = "close" if login.step == "account" else "back"
            help_text = f"↑↓ select · Enter continue · Esc {escape}"
        else:
            help_text = self.draw_login_auth(box, login)
        note = login.error or help_text
        fg = 0xFF707A if login.error else 0xB0B0B0
        box.text(1, height - 1, one_line(note), fg=fg, bg=self.panel)
        return cursor

    def draw_login_choices(self, box, login):
        placeholder = (
            "Type a new account name" if login.step == "account" else "Type to filter"
        )
        field = box.sub(Rect(1, 1, box.width - 2, 1))
        field.fill(bg=self.user_panel)
        query = one_line(login.query)
        field.text(
            1,
            0,
            query or placeholder,
            fg=self.paper if query else 0x909090,
            bg=self.user_panel,
        )
        start = 3 if box.height >= 6 else 2
        limit = box.height - start - int(box.height > 3)
        first = max(0, login.index - limit + 1)
        for index, choice in enumerate(
            login.choices[first : first + limit], start=first
        ):
            y = start + index - first
            selected = index == login.index
            bg = self.user_panel if selected else self.panel
            fg = self.accent_color if selected else self.paper
            prefix = "➤ " if selected else "  "
            box.sub(Rect(0, y, box.width, 1)).fill(bg=bg)
            box.text(1, y, one_line(prefix + login.label(choice)), fg=fg, bg=bg)
        if not login.choices:
            box.text(1, start, "No matches", fg=self.paper, bg=self.panel)
        return min(2 + get_cwidth(query), box.width - 2)

    def draw_login_auth(self, box, login):
        if box.height > 3:
            box.text(1, 1, login.provider.provider, fg=self.paper, bg=self.panel)
        row = 2 if box.height > 3 else 1
        if login.step == "api_key":
            field = (
                "Saving…"
                if login.busy
                else (login.mask or "Enter or paste the API key")
            )
            box.text(1, row, field, fg=self.paper, bg=self.user_panel)
            return "Enter save · Esc back"
        if login.output:
            lines = [
                part
                for line in login.output
                for part in _plain_rows(line, max(1, box.width - 2))
            ]
        else:
            lines = ["Complete sign-in in your browser."]
        for y, line in enumerate(lines[-(box.height - row - 1) :], start=row):
            box.text(1, y, line, fg=self.paper, bg=self.panel)
        return "Ctrl+O copy link · Esc back" if login.url else "Esc back"

    def present(self, frame, cursor):
        diff = render_diff(self.previous, frame)
        if diff or cursor != self.cursor:
            caret = "" if cursor is None else f"\x1b[{cursor[0]};{cursor[1]}H\x1b[?25h"
            self._write(f"\x1b[?25l{diff}{caret}")
        self.previous, self.cursor = frame, cursor

    def invalidate(self):
        self.previous = self.cursor = None

    def copy(self, text):
        self._write(make_clipboard_copy(text))

    def draw_picker(self, region, picker):
        compact = region.height < 7
        start = 1 if compact else 2
        end = region.height - (1 if compact else 3)
        self.page = max(1, end - start)
        if isinstance(picker, ChoicePicker):
            title = picker.title
        else:
            title = (
                picker.directory.label if picker.directory else "Resume by directory"
            )
        region.text(
            0,
            0,
            truncate(one_line(f" {title} "), region.width),
            fg=0x181818,
            bg=self.accent_color,
        )
        if not compact and (picker.query or not isinstance(picker, EffortPicker)):
            region.text(0, 1, one_line(f"Filter: {picker.query}"))
        if isinstance(picker, EffortPicker):
            self.draw_effort_choices(region, picker, start)
            self.picker_preview(region, picker, end, compact)
            return
        if isinstance(picker, AccountPicker):
            self.draw_model_accounts(region, picker, start)
            self.picker_preview(region, picker, end, compact)
            return
        if isinstance(picker, ModelPicker):
            self.draw_model_choices(region, picker, start)
            self.picker_preview(region, picker, end, compact)
            return
        matches = picker.matches
        first = max(0, picker.index - self.page + 1)
        for index, entry in enumerate(matches[first : first + self.page], start=first):
            y = start + index - first
            self.picker_rows[y] = index
            if isinstance(picker, ChoicePicker):
                if picker.command == "/model":
                    self.draw_picker_option(region, y, entry[0], index == picker.index)
                    continue
                label = f" {entry[0]}"
            elif picker.directory is None:
                count = len(entry.threads)
                noun = "thread" if count == 1 else "threads"
                label = f" ▸ {entry.label} · {count} {noun}"
            else:
                preview = picker.previews.get(entry.thread_id)
                label = " " + (
                    entry.title or preview or f"{entry.agent_id} · {entry.thread_id}"
                )
            selected = index == picker.index
            fg = 0x181818 if selected else DEFAULT
            bg = self.accent_color if selected else DEFAULT
            region.text(0, y, " " * region.width, bg=bg)
            region.text(0, y, truncate(one_line(label), region.width), fg=fg, bg=bg)
        self.picker_preview(region, picker, end, compact)

    def draw_picker_option(self, region, y, label, selected, *, edge=None):
        if selected:
            region.text(1, y, "\u203a", fg=self.accent_color, attrs=BOLD)
        width = (region.width if edge is None else edge) - 3
        text = truncate(one_line(label), max(0, width))
        region.text(3, y, text, attrs=BOLD if selected else 0)
        return 3 + get_cwidth(text)

    def draw_effort_choices(self, region, picker, start):
        first = max(0, picker.index - self.page + 1)
        label_width = max(get_cwidth(level) for level, _ in picker.choices)
        bar_column = label_width + 6
        bar_width = min(picker.bar_width, max(0, region.width - bar_column))
        marker_column = bar_column + picker.bar_width + 3
        for index, (level, _) in enumerate(
            picker.matches[first : first + self.page], start=first
        ):
            y = start + index - first
            self.picker_rows[y] = index
            self.draw_picker_option(region, y, level, index == picker.index)
            if bar_width:
                filled = min(picker.ranks.get(level, 0), bar_width)
                region.text(bar_column, y, "▰" * filled, fg=self.accent_color)
                region.text(
                    bar_column + filled, y, "▱" * (bar_width - filled), fg=0x909090
                )
            if marker_column < region.width:
                if level == picker.current:
                    marker, color = "● current", self.accent_color
                elif level == picker.pending:
                    marker, color = "○ pending", 0x909090
                else:
                    continue
                region.text(
                    marker_column,
                    y,
                    truncate(marker, region.width - marker_column),
                    fg=color,
                )

    def draw_model_accounts(self, region, picker, start):
        if not picker.matches:
            return
        capacity = self.page
        stop = start + capacity
        width = max(1, region.width - 4)
        blocks = []
        for label, account in picker.matches:
            providers = picker.providers.get(account)
            details = ()
            if providers is not None:
                text = " · ".join(providers) or "No chat providers configured"
                details = wrap_ansi(one_line(text), width)
            blocks.append(
                (label, details, None if providers is None else len(providers))
            )

        first = picker.index
        used = 1 + len(blocks[first][1])
        while first > 0 and used + 1 + len(blocks[first - 1][1]) <= capacity:
            first -= 1
            used += 1 + len(blocks[first][1])

        y = start
        shown = 0
        for index, (label, details, count) in enumerate(blocks[first:], start=first):
            if y >= stop:
                break
            self.picker_rows[y] = index
            self.draw_model_account_heading(
                region, y, label, count, selected=index == picker.index
            )
            y += 1
            shown += 1
            for line in details[: stop - y]:
                self.picker_rows[y] = index
                region.text(3, y, line, fg=0x909090)
                y += 1
        self.page = max(1, shown)

    def draw_model_account_heading(self, region, y, label, count, *, selected):
        edge = region.width
        if count is not None:
            noun = "provider" if count == 1 else "providers"
            badge = f"{count} {noun}"
            if len(badge) + 6 > region.width:
                badge = str(count)
            column = region.width - len(badge) - 1
            if column >= 5:
                region.text(column, y, badge, fg=0x909090)
                edge = column - 1
        self.draw_picker_option(region, y, label, selected, edge=edge)

    def draw_model_choices(self, region, picker, start):
        rows = picker.visible_rows(self.page)
        self.page = max(1, sum(index is not None for index, _, _ in rows))
        for y, (index, label, detail) in enumerate(rows, start=start):
            if index is None:
                region.text(
                    0,
                    y,
                    truncate(one_line(f" {label}"), region.width),
                    fg=self.accent_color,
                    attrs=BOLD,
                )
                continue
            self.picker_rows[y] = index
            column = self.draw_picker_option(region, y, label, index == picker.index)
            available = region.width - column
            if detail and available >= 6:
                name = truncate(one_line(detail), available - 3)
                region.text(
                    column,
                    y,
                    f" ({name})",
                    fg=0x909090,
                )

    def picker_preview(self, region, picker, y, compact):
        if isinstance(picker, ChoicePicker):
            message = picker.hint or (
                "Enter select · Esc close · Type to filter"
                if picker.matches
                else "No matches"
            )
            region.text(0, y, truncate(message, region.width))
            return
        if picker.directory is None:
            message = (
                "Enter open directory · Esc close · Type to filter"
                if picker.matches
                else "No matching directories"
            )
            region.text(0, y, truncate(message, region.width))
            return
        thread = picker.selected
        if thread is None:
            region.text(0, y, "No matching threads")
            return
        preview = picker.previews.get(thread.thread_id, "Loading preview…")
        preview = (
            "Preview unavailable" if preview is None else preview or "No prompt yet"
        )
        region.text(0, y, truncate(one_line(preview), region.width))
        if not compact:
            binding = one_line(f"{thread.agent_id} · {thread.thread_id}")
            region.text(0, y + 1, truncate(binding, region.width))
            region.text(
                0, y + 2, "↑↓ select · Enter resume · Esc directories · Type to filter"
            )

    def header(self, region, model, status, animation):
        region.text(0, 0, "mfx", fg=self.accent_color)
        left = 5
        if animation:
            region.text(left, 0, animation, fg=self.accent_color)
            left += 2
        self.status_line(region, 0, model, status, left=left)

    def prompt_separator(self, region, y, status):
        region.text(0, y, "━" * region.width, fg=0xFFFFFF)
        if status:
            left = min(4, (region.width - len(status) - 2) // 2)
            color = (
                self.accent_color if status in {"Running", "Interrupting"} else DEFAULT
            )
            region.text(left, y, f" {status} ", fg=color, attrs=BOLD)

    def status_line(self, region, y, text, fields, *, left=0, fg=DEFAULT):
        width = max(0, region.width - left)
        fields = truncate(one_line(fields), width // 2) if width >= 8 else ""
        if fields:
            right = region.width - get_cwidth(fields)
            region.text(right, y, fields, fg=self.accent_color)
            width = max(0, right - left - 2)
        text = truncate(one_line(text), width) if width else ""
        region.text(left, y, text, fg=fg)

    @staticmethod
    def status_footer(status, fields, width, height, *, wrap):
        if not wrap or not status:
            return ((status, fields),) if status or fields else ()
        lines = _plain_rows(one_line(status), width)
        limit = min(2, max(1, height - 3))
        rows = [(line, "") for line in lines[:limit]]
        last = rows[-1][0]
        if len(lines) > limit:
            last = (_plain_rows(last, width - 1)[0] if width > 1 else "") + "…"
        fields_width = min(get_cwidth(one_line(fields)), width // 2)
        if len(lines) > limit or get_cwidth(last) + fields_width + 2 > width:
            fields = ""
        rows[-1] = (last, fields)
        return rows

    def history_entry_rows(self, message, width, subagent_display):
        if isinstance(message, SubagentCard):
            yield from _subagent_rows(message, width, subagent_display, self.accent)
            return
        if isinstance(message, ToolCard):
            if message.change is not None:
                lines = _change_rows(message.change, message.status, width, self.accent)
            else:
                lines = _tool_rows(
                    message.name,
                    message.argument_parts or (message.arguments,),
                    message.text,
                    message.status,
                    width,
                    self.accent,
                )
            target = message if message.change or message.has_output else None
            yield from ((line, False, target if line else None) for line in lines)
            return
        highlighted = message.role == "user"
        width = max(1, width - 4) if highlighted else width
        lines = (
            _streaming_rows(message.text, width)
            if message.role == "streaming"
            else _message_rows(message.role, message.text, width, self.accent)
        )
        turn = message.turn if message.role == "fold" else None
        yield from ((line, highlighted and bool(line), turn) for line in lines)

    def history_rows(self, transcript, width, height):
        if self._history_revision is not transcript.history_revision:
            self._history_revision = transcript.history_revision
            self._history_depth = 0 if self._history_revision is not None else None
            self._history_width = None
        entries = transcript.visible_messages()
        mode = transcript.subagent_display
        if self._history_depth is None:
            return [
                row
                for entry in entries
                for row in self.history_entry_rows(entry, width, mode)
            ]

        first_frame = self._history_width != width
        depth = 0 if first_frame else self._history_depth
        self._history_width = width
        entries = tuple(entries)
        deadline = monotonic() + _HISTORY_SLICE_SECONDS
        # Scroll is measured from the newest row, so prepending older rows
        # keeps the current viewport anchored. Read live entries on every frame.
        required_rows = height + self.scroll
        rows = []
        for index, entry in enumerate(reversed(entries), 1):
            rows.extend(reversed(tuple(self.history_entry_rows(entry, width, mode))))
            if (
                index > depth
                and len(rows) >= required_rows
                and (first_frame or monotonic() >= deadline)
            ):
                break
        else:
            index = len(entries)
        self.history_pending = index < len(entries)
        self._history_depth = index if self.history_pending else None
        rows.reverse()
        return rows

    def history(self, region, transcript, start, height, margin):
        history = self.history_rows(transcript, region.width, height)
        self.anchor_fold(history, start, height)
        self.scroll = min(self.scroll, max(0, len(history) - height))
        end = len(history) - self.scroll
        rows = history[max(0, end - height) : end]
        rect = Rect(margin, start, region.width, len(rows))
        self.history_rect = rect
        for y, (line, highlighted, turn) in enumerate(rows, start=start):
            if turn is not None:
                self.fold_rows[y] = (margin, margin + region.width, turn)
            if highlighted:
                region.text(0, y, " " * region.width, bg=self.user_panel)
                region.ansi(2, y, line, bg=self.user_panel)
            else:
                region.ansi(0, y, line)
            offset = margin + (2 if highlighted else 0)
            edge = margin + region.width
            self.link_rows[y] = tuple(
                (offset + left, min(offset + right, edge), uri)
                for left, right, uri in panel_links(line)
            )

    def anchor_fold(self, history, start, height):
        if self.fold_anchor is None:
            return
        turn, y = self.fold_anchor
        self.fold_anchor = None
        for index, (_, _, candidate) in enumerate(history):
            if candidate == turn:
                self.scroll = max(0, len(history) - height - index + y - start)
                break

    def turn_at(self, x, y):
        if hit := self.fold_rows.get(y):
            left, right, turn = hit
            if left <= x < right:
                return turn
        return None

    def menu(self, region, matches, selection, start, height):
        if not height:
            return
        names = [one_line(name.rstrip()) for name, _ in matches]
        description_column = 3 + max(map(get_cwidth, names))
        first = max(0, selection - height + 1)
        for index in range(first, first + height):
            _, description = matches[index]
            y = start + index - first
            selected = index == selection
            foreground = 0x181818 if selected else self.accent_color
            background = self.accent_color if selected else self.panel
            region.text(0, y, " " * region.width, bg=background)
            region.text(1, y, names[index], fg=foreground, bg=background)
            if description_column < region.width:
                region.text(
                    description_column,
                    y,
                    one_line(description),
                    fg=self.paper if not selected else foreground,
                    bg=background,
                )

    def _write(self, text):
        self.writer.write(text)
