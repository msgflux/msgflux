"""Render a verified unified diff with change colors and code highlighting."""

from functools import lru_cache
from pathlib import PurePosixPath

from termflow.ansi import bg_color, fg_color
from termflow.ansi.utils import wrap_ansi
from termflow.syntax import Highlighter

from msgflux.tui.rendering.markdown import safe

_RESET = "\x1b[0m"
_FOREGROUND_RESET = "\x1b[39m"
_STYLES = {
    "+": ("#6ed391", "#183721"),
    "-": ("#ff8c8c", "#401e26"),
}


@lru_cache(maxsize=8)
def approval_diff_rows(diff, width):
    """Show source lines with a change gutter and tint, preserving wrapped rows."""
    rows = []
    language = "text"
    in_hunk = False
    highlighter = Highlighter()
    for raw in diff.splitlines():
        line = safe(raw).expandtabs()
        if line.startswith("diff --git "):
            in_hunk = False
        if not in_hunk and line.startswith(("+++ ", "--- ")):
            name = line[4:].split("\t", 1)[0]
            if name != "/dev/null":
                path = PurePosixPath(name)
                language = (path.suffix.lstrip(".") or path.name).lower()
        if line.startswith("@@"):
            in_hunk = True
            rows.extend(
                wrap_ansi(
                    f"{fg_color('#9ec1f0')}{line}{_RESET}", width, break_words=True
                )
            )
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
