"""Render a verified unified diff with change colors and code highlighting."""

from functools import lru_cache
from pathlib import PurePosixPath
from re import match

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


@lru_cache(maxsize=48)
def approval_diff_rows(diff, width, *, numbered=False):
    """Show source lines with a change gutter and tint, preserving wrapped rows."""
    rows = []
    language = "text"
    in_hunk = False
    numbered = numbered and width > 10
    old, new = 0, 0
    highlighter = Highlighter()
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
            rows.extend(
                wrap_ansi(
                    f"{fg_color('#9ec1f0')}{line}{_RESET}", width, break_words=True
                )
            )
        elif in_hunk and numbered and line[:1] in {"+", "-", " "}:
            mark, source = line[0], line[1:]
            number = old if mark == "-" else new
            rows.extend(
                _numbered_rows(highlighter, language, number, mark, source, width)
            )
            old += mark != "+"
            new += mark != "-"
        elif in_hunk and line[:1] in _STYLES:
            mark, source = line[0], line[1:]
            foreground, background = _STYLES[mark]
            code = highlighter.highlight_lines([source, ""], language)[0]
            code = code.replace(_RESET, _FOREGROUND_RESET)
            gutter = f"{fg_color(foreground)}{mark} {_FOREGROUND_RESET}"
            rows.extend(
                wrap_ansi(
                    f"{bg_color(background)}{gutter}{code}{_RESET}",
                    width,
                    break_words=True,
                )
            )
        else:
            color = "#d4d4d4" if in_hunk else "#aeb8c8"
            rows.extend(
                wrap_ansi(f"{fg_color(color)}{line}{_RESET}", width, break_words=True)
                or ("",)
            )
    return tuple(rows)


def _numbered_rows(highlighter, language, number, mark, source, width):
    foreground, background = _STYLES.get(mark, ("#aeb8c8", None))
    gutter = f"{number:>4} {mark} "
    indentation = " " * len(gutter)
    code = highlighter.highlight_lines([source, ""], language)[0]
    code = code.replace(_RESET, _FOREGROUND_RESET)
    lines = wrap_ansi(code, max(1, width - len(gutter)), break_words=True) or ("",)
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
