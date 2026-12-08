"""Render a verified unified diff with change colors and code highlighting."""

from collections import OrderedDict
from functools import lru_cache
from pathlib import PurePosixPath
from re import match
from time import monotonic

from termflow.ansi import bg_color, fg_color
from termflow.ansi.utils import visible_length, wrap_ansi
from termflow.syntax import Highlighter

from msgflux.tui.rendering.markdown import safe
from msgflux.tui.rendering.palette import DIFF_ADD, DIFF_REMOVE

_RESET = "\x1b[0m"
_FOREGROUND_RESET = "\x1b[39m"
_STYLES = {
    "+": (DIFF_ADD, "#183721"),
    "-": (DIFF_REMOVE, "#401e26"),
}
_RENDER_SLICE_SECONDS = 0.006


@lru_cache(maxsize=48)
def approval_diff_rows(diff, width, *, numbered=False):
    """Show source lines with a change gutter and tint, preserving wrapped rows."""
    return tuple(_diff_rows(diff, width, numbered=numbered))


class ProgressiveDiff:
    """Render and retain a diff in small batches as the panel is painted."""

    def __init__(self, diff):
        self.diff = diff
        self.frames = OrderedDict()

    def rows(self, width):
        if width not in self.frames:
            if len(self.frames) == 2:
                self.frames.popitem(last=False)
            self.frames[width] = ([], _diff_rows(self.diff, width, numbered=False))
        self.frames.move_to_end(width)
        rows, pending = self.frames[width]
        if pending is None:
            return rows, False

        deadline = monotonic() + _RENDER_SLICE_SECONDS
        for row in pending:
            rows.append(row)
            if monotonic() >= deadline:
                return rows, True
        self.frames[width] = rows, None
        return rows, False


@lru_cache(maxsize=16)
def _language_highlighter(_language):
    # Each entry owns one lexer's cache, so file extensions cannot grow it.
    return Highlighter()


def _highlight_line(language, source):
    code = _language_highlighter(language).highlight_lines([source, ""], language)[0]
    return code.replace(_RESET, _FOREGROUND_RESET)


_cached_highlight = lru_cache(maxsize=2048)(_highlight_line)


def _highlight_source(language, source):
    if len(source) <= 512:
        return _cached_highlight(language, source)
    return _highlight_line(language, source)


def _wrap_diff_line(text, width):
    # For ASCII the width check agrees with wrap_ansi's per-character count.
    # Unicode clusters can have different widths under those two calculations.
    if text.isascii() and "\n" not in text and visible_length(text) <= width:
        return (text,)
    return wrap_ansi(text, width, break_words=True) or ("",)


def _diff_rows(diff, width, *, numbered):
    language = "text"
    in_hunk = False
    numbered = numbered and width > 10
    old, new = 0, 0
    lines = diff.splitlines()
    show_code = numbered and any(line.startswith("@@ ") for line in lines)
    for raw in lines:
        line = safe(raw).expandtabs()
        if line.startswith("diff --git "):
            in_hunk = False
        if not in_hunk and line.startswith(("+++ ", "--- ")):
            name = line[4:].split("\t", 1)[0]
            if name != "/dev/null":
                path = PurePosixPath(name)
                language = (path.suffix.lstrip(".") or path.name).lower()
        if (
            show_code
            and not in_hunk
            and line.startswith(("diff --git ", "index ", "+++ ", "--- "))
        ):
            continue
        if hunk := match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line):
            in_hunk = True
            old, new = map(int, hunk.groups())
            yield from _wrap_diff_line(f"{fg_color('#9ec1f0')}{line}{_RESET}", width)
        elif in_hunk and numbered and line[:1] in {"+", "-", " "}:
            mark, source = line[0], line[1:]
            number = old if mark == "-" else new
            yield from _numbered_rows(language, number, mark, source, width)
            old += mark != "+"
            new += mark != "-"
        elif in_hunk and line[:1] in _STYLES:
            mark, source = line[0], line[1:]
            foreground, background = _STYLES[mark]
            code = _highlight_source(language, source)
            gutter = f"{fg_color(foreground)}{mark} {_FOREGROUND_RESET}"
            yield from _wrap_diff_line(
                f"{bg_color(background)}{gutter}{code}{_RESET}", width
            )
        else:
            color = "#d4d4d4" if in_hunk else "#aeb8c8"
            yield from _wrap_diff_line(f"{fg_color(color)}{line}{_RESET}", width)


def _numbered_rows(language, number, mark, source, width):
    foreground, background = _STYLES.get(mark, ("#aeb8c8", None))
    gutter = f"{number:>4} {mark} "
    indentation = " " * len(gutter)
    code = _highlight_source(language, source)
    lines = _wrap_diff_line(code, max(1, width - len(gutter)))
    tint = bg_color(background) if background else ""
    for index, line in enumerate(lines):
        padding = (
            " " * max(0, width - len(gutter) - visible_length(line)) if tint else ""
        )
        label = gutter if index == 0 else indentation
        yield (
            f"{tint}{fg_color(foreground)}{label}{_FOREGROUND_RESET}"
            f"{line}{tint}{padding}{_RESET}"
        )
