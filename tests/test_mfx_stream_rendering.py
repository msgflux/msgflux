"""Wrapping and caching behavior for the MFX transcript."""

import pytest


@pytest.mark.parametrize("width", [0, 1, 8, 80])
def test_plain_rows_match_ansi_wrapping(width):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from termflow.ansi.utils import wrap_ansi

    from msgflux.tui.rendering.markdown import safe
    from msgflux.tui.rendering.surface import _plain_rows

    for text in (
        "",
        "\n",
        "\n\n",
        "abc def\n\tvalue\n\n",
        "ends in whitespace  ",
        "a long ASCII line " * 12,
        "日本語 👩‍💻 e\u0301 🇧🇷\n",
        "a\x1b\x00\r\nb",
    ):
        assert _plain_rows(text, width) == wrap_ansi(
            safe(text).expandtabs(), width, break_words=True
        )


@pytest.mark.parametrize("kind", ["message", "tool", "change"])
def test_transcript_reuses_rows_when_returning_to_a_width(kind):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.activity import WorkspaceChange
    from msgflux.tui.rendering.surface import _change_rows, _message_rows, _tool_rows
    from msgflux.tui.transcript import Transcript

    capacity = Transcript().messages.maxlen
    match kind:
        case "tool":
            renderer = _tool_rows
            entries = [
                ("Read", (f"path=example-{i}.py",), "Result", "Done")
                for i in range(capacity)
            ]
        case "change":
            renderer = _change_rows
            entries = [
                (WorkspaceChange(f"example-{i}.py", "update", "", 1, 1), "Done")
                for i in range(capacity)
            ]
        case _:
            renderer = _message_rows
            entries = [("user", f"Resize example {i}") for i in range(capacity)]

    def render(width):
        return [renderer(*entry, width, "#ffc300") for entry in entries]

    expected = render(100)
    render(80)
    before = renderer.cache_info()
    assert render(100) == expected
    after = renderer.cache_info()
    assert after.hits - before.hits == capacity
    assert after.misses == before.misses


@pytest.mark.parametrize("width", [1, 4, 12])
def test_streaming_rows_match_plain_word_wrapping(width):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.rendering.surface import _plain_rows, _streaming_rows

    text = "A\t界\n\nemoji 🌋\ne\u0301\t\x1b\x00\n"
    for end in range(len(text) + 1):
        part = text[:end]
        assert _streaming_rows(part, width) == (*_plain_rows(part, width), "")
