"""Shared terminal Markdown rendering without clipboard side effects."""

import re
from dataclasses import replace
from functools import lru_cache
from io import StringIO

from prompt_toolkit.utils import get_cwidth
from termflow.ansi import visible_length
from termflow.ansi.utils import truncate_ansi, wrap_ansi
from termflow.parser import (
    CodeBlockEndEvent,
    CodeBlockStartEvent,
    LinkEvent,
    ListItemContentEvent,
    Parser,
    TableEndEvent,
    TextEvent,
)
from termflow.render import Renderer, RenderFeatures, RenderStyle

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


_OSC_LINK = re.compile(r"\x1b\]8;[^;]*;([^\x1b\x07]*)(?:\x1b\\|\x07)")


def safe(text):
    return _CONTROL.sub("�", text)


def one_line(text):
    return safe(text).replace("\n", " ").expandtabs()


def shorten_path(path, width):
    if get_cwidth(path) <= width:
        return path
    if width <= 1:
        return "…"[: max(width, 0)]
    parent, slash, name = path.rpartition("/")
    budget = width - get_cwidth(name) - 3
    if slash and budget > 0:
        prefix = truncate_ansi(parent, budget, suffix="")
        if prefix != parent and not parent[len(prefix) :].startswith("/"):
            prefix = prefix.rpartition("/")[0]
        lead = f"{prefix}/" if prefix or path.startswith("/") else ""
        return f"{lead}…/{name}"
    tail = []
    remaining = width - 1
    for char in reversed(path):
        remaining -= get_cwidth(char)
        if remaining < 0:
            break
        tail.append(char)
    return "…" + "".join(reversed(tail))


class _MarkdownRenderer(Renderer):
    def render(self, event):
        if isinstance(event, TextEvent):
            uri = event.text.strip().removeprefix("<").removesuffix(">")
            if re.fullmatch(r"file://[^\s<>]+", uri, re.IGNORECASE):
                event = LinkEvent(text=uri, url=uri)
        if not isinstance(
            event,
            (
                TableEndEvent,
                CodeBlockStartEvent,
                CodeBlockEndEvent,
                ListItemContentEvent,
            ),
        ):
            return super().render(event)

        style = self.style
        self.set_style(replace(style, symbol="#D99B00"))
        try:
            return super().render(event)
        finally:
            self.set_style(style)


@lru_cache(maxsize=1)
def markdown_rows(text, width, accent):
    text = safe(text)
    try:
        output = StringIO()
        renderer = _MarkdownRenderer(
            output=output,
            width=width,
            style=RenderStyle(bright=accent, link="#d47c70"),
            features=RenderFeatures(clipboard=False),
        )
        renderer.render_all(Parser().parse_document(text))
        rows = output.getvalue().rstrip("\n").split("\n")
    except Exception:
        # Renderer errors are local to one answer, including saved answers.
        rows = text.expandtabs().split("\n")
    return (
        *(
            part
            for row in rows
            for part in (
                wrap_ansi(row, width, break_words=True)
                if visible_length(row) > width
                else (row,)
            )
        ),
        "",
    )


def panel_links(line):
    """Yield display columns for hyperlinks in one rendered row."""
    column, previous, target = 0, 0, ""
    for marker in _OSC_LINK.finditer(line):
        end = column + visible_length(line[previous : marker.start()])
        if target and end > column:
            yield column, end, target
        target = marker[1]
        column, previous = end, marker.end()
    if target:
        end = column + visible_length(line[previous:])
        if end > column:
            yield column, end, target
