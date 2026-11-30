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

import os
import re
from contextlib import contextmanager, suppress
from functools import lru_cache
from shutil import get_terminal_size

from prompt_toolkit.utils import get_cwidth
from termflow.ansi import fg_color
from termflow.ansi.utils import wrap_ansi
from termflow.live import DEFAULT, Rect, ScreenBuffer, render_diff
from termflow.render import RenderStyle
from termflow.render.document import render_markdown_lines
from termflow.tui.layout import truncate

from msgflux.tui.activity import ToolCard

# The terminal modes below follow Pax's alternate-screen path.
_ENTER = "\x1b[?1049h\x1b[?25l\x1b[?7l\x1b[?2004h\x1b[>4;1m\x1b[>5u"
_LEAVE = "\x1b[<u\x1b[>4;0m\x1b[?2004l\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l"
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_TOOL_DOTS = {"Done": "#6ed391", "Failed": "#ff707a", "Running": None}


def _safe(text):
    return _CONTROL.sub("�", text)


def _one_line(text):
    return _safe(text).replace("\n", " ").expandtabs()


def _assistant_rows(text, width, accent):
    return (
        *render_markdown_lines(_safe(text), width, style=RenderStyle(bright=accent)),
        "",
    )


@lru_cache(maxsize=300)
def _message_rows(role, text, width, accent):
    if role == "assistant":
        return _assistant_rows(text, width, accent)
    rows = wrap_ansi(_safe(text).expandtabs(), width, break_words=True)
    if role == "user":
        rows = [f"{fg_color('#eeeeee')}{row}" for row in rows]
    elif role in {"fold", "usage"}:
        return tuple(f"{fg_color('#909090')}{row}" for row in rows)
    elif role == "service":
        return (f"{fg_color(accent)}Service\x1b[0m", *rows, "")
    return (*rows, "")


@lru_cache(maxsize=300)
def _tool_rows(title, result, status, width, accent):
    dot = _TOOL_DOTS.get(status, "#909090") or accent
    prefix = f"{fg_color(dot)}●\x1b[0m "
    heading = wrap_ansi(prefix + _one_line(title), width, break_words=True)
    body = wrap_ansi(_safe(result).expandtabs(), max(1, width - 2), break_words=True)
    return (*heading, *(f"  {line}" for line in body), "")


def _draft_rows(text, cursor, width):
    rows = [""]
    column = 0
    for index, character in enumerate(_safe(text).replace("\t", "⇥")):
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


class Surface:
    def __init__(self, output, accent):
        self.output = output
        self.accent = accent
        self.accent_color = int(accent[1:], 16)
        self.border = 0x555555
        self.panel = 0x212121
        self.user_panel = 0x3E3E3E
        self.paper = 0xEEEEEE
        self.previous = None
        self.cursor = None
        self.size = None
        self.scroll = 0
        self.page = 1

    @contextmanager
    def opened(self):
        try:
            self._write(_ENTER)
            yield
        finally:
            self._write(_LEAVE)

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
    ):
        self.size = size
        width, height = size
        if width < 4 or height < 3:
            self.previous = self.cursor = None
            return
        frame = ScreenBuffer(width, height)
        margin = min(4, max(0, (width - 48) // 12))
        content_width = width - 2 * margin
        region = frame.region(Rect(margin, 0, content_width, height))
        rows, (cursor_row, cursor_column) = _draft_rows(
            draft.text, draft.cursor_position, content_width - 2
        )
        composer_height = min(len(rows), max(1, min(6, height - 5)))
        start = max(0, min(cursor_row, len(rows) - composer_height))
        top = height - composer_height - 1
        decorated = top >= 4
        header_rows = 3 if decorated else 1
        menu_height = min(len(matches), 5, max(0, top - header_rows - 2))
        widget_height = min(
            len(widgets), 3, max(0, top - header_rows - menu_height - 2)
        )
        separator = int(decorated)
        visible = top - header_rows - separator - menu_height - widget_height
        self.page = max(1, visible)

        upper_status, lower_status = status_bars
        self.header(region, thread, decorated, upper_status)
        self.history(region, transcript, header_rows, visible)
        below = header_rows + visible
        for row, line in enumerate(widgets[:widget_height], start=below):
            region.text(0, row, _one_line(line), fg=self.accent_color)
        self.menu(region, matches, selection, below + widget_height, menu_height)
        if decorated:
            region.text(0, top - 1, "─" * content_width, fg=self.border)
        for index, line in enumerate(rows[start : start + composer_height]):
            y = top + index
            region.text(0, y, " " * content_width, bg=self.panel)
            prefix = "> " if index + start == 0 else "  "
            region.text(0, y, prefix, fg=self.accent_color, bg=self.panel)
            region.text(2, y, line, fg=self.paper, bg=self.panel)
        self.status_line(region, height - 1, status, lower_status)

        cursor = (
            top + cursor_row - start + 1,
            margin + min(content_width, cursor_column + 3),
        )
        diff = render_diff(self.previous, frame)
        if diff or cursor != self.cursor:
            self._write(f"\x1b[?25l{diff}\x1b[{cursor[0]};{cursor[1]}H\x1b[?25h")
        self.previous, self.cursor = frame, cursor

    def header(self, region, thread, decorated, status):
        region.text(0, 0, " mfx ", fg=0x181818, bg=self.accent_color)
        title = f"{thread.agent_id}  ·  {thread.model or 'default model'}"
        workspace = f"  ·  {_one_line(thread.cwd)}" if thread.cwd else ""
        if decorated and get_cwidth(title + workspace) <= region.width - 7:
            title += workspace
        if decorated:
            region.text(7, 0, _one_line(title))
            self.status_line(region, 1, thread.thread_id, status, fg=self.accent_color)
            region.text(0, 2, "─" * region.width, fg=self.border)
        else:
            self.status_line(region, 0, title, status, left=7)

    def status_line(self, region, y, text, fields, *, left=0, fg=DEFAULT):
        width = max(0, region.width - left)
        fields = truncate(_one_line(fields), width // 2) if width >= 8 else ""
        if fields:
            right = region.width - get_cwidth(fields)
            region.text(right, y, fields, fg=self.accent_color)
            width = max(0, right - left - 2)
        text = truncate(_one_line(text), width) if width else ""
        region.text(left, y, text, fg=fg)

    def history(self, region, transcript, start, height):
        history = []
        for message in transcript.visible_messages():
            if isinstance(message, ToolCard):
                lines = _tool_rows(
                    message.title,
                    message.text,
                    message.status,
                    region.width,
                    self.accent,
                )
                history.extend((line, False) for line in lines)
                continue
            highlighted = message.role == "user"
            width = max(1, region.width - 4) if highlighted else region.width
            lines = (
                _assistant_rows(message.text, width, self.accent)
                if message.role == "streaming"
                else _message_rows(message.role, message.text, width, self.accent)
            )
            history.extend((line, highlighted and bool(line)) for line in lines)
        self.scroll = min(self.scroll, max(0, len(history) - height))
        end = len(history) - self.scroll
        for y, (line, highlighted) in enumerate(
            history[max(0, end - height) : end], start=start
        ):
            if highlighted:
                region.text(0, y, " " * region.width, bg=self.user_panel)
                region.ansi(2, y, line, bg=self.user_panel)
            else:
                region.ansi(0, y, line)

    def menu(self, region, matches, selection, start, height):
        first = max(0, selection - height + 1)
        for index in range(first, first + height):
            name, description = matches[index]
            y = start + index - first
            selected = index == selection
            foreground = 0x181818 if selected else self.accent_color
            background = self.accent_color if selected else self.panel
            region.text(0, y, " " * region.width, bg=background)
            x = region.text(
                1, y, _one_line(name.rstrip()), fg=foreground, bg=background
            )
            region.text(
                x + 2,
                y,
                _one_line(description),
                fg=self.paper if not selected else foreground,
                bg=background,
            )

    def _write(self, text):
        self.output.write(text)
        self.output.flush()
