"""Shared terminal Markdown rendering without clipboard side effects."""

import re
from dataclasses import replace
from functools import lru_cache
from io import StringIO

from termflow.ansi import visible_length
from termflow.ansi.utils import wrap_ansi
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
