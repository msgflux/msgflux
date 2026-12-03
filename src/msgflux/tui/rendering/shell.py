"""Highlight executables and flags in Bash tool previews."""

import re

from pygments.lexers.shell import BashLexer
from pygments.token import (
    Comment,
    Keyword,
    Name,
    Operator,
    Punctuation,
    Text,
    Whitespace,
)
from termflow.ansi import fg_color

from msgflux.tui.rendering.markdown import one_line

_LEXER = BashLexer()
_SEPARATORS = {"&&", "||", "|", "|&", ";", "&"}
_FLAG = re.compile(r"--?[A-Za-z][A-Za-z0-9_-]*")
_FLAG_COLOR = "#d47c70"


def shell_command_ansi(source: str, accent: str, foreground: str) -> str:
    command_position = True
    word_start = True
    options = True
    normal = fg_color(foreground)
    chunks = []
    for start, token, text in _LEXER.get_tokens_unprocessed(source):
        color = None
        separator = (token in Operator or token in Punctuation) and text in _SEPARATORS
        if separator or (token in Whitespace and "\n" in text):
            command_position = word_start = options = True
        elif token in Whitespace:
            word_start = True
        elif token not in Comment:
            if word_start and command_position:
                assignment = token in Name.Variable and source.startswith(
                    "=", start + len(text)
                )
                if not assignment and token not in Keyword:
                    color = accent
                    command_position = False
            elif word_start and options and token in Text:
                if text == "--":
                    options = False
                elif _FLAG.fullmatch(text):
                    color = _FLAG_COLOR
            word_start = False
        display = one_line(text)
        chunks.append(f"{fg_color(color)}{display}{normal}" if color else display)
    return "".join(chunks)
