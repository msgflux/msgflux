"""Wrapping behavior for incrementally rendered mfx text."""

import pytest


@pytest.mark.parametrize("width", [1, 4, 12])
def test_streaming_rows_match_plain_word_wrapping(width):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from msgflux.tui.rendering.surface import _plain_rows, _streaming_rows

    text = "A\t界\n\nemoji 🌋\ne\u0301\t\x1b\x00\n"
    for end in range(len(text) + 1):
        part = text[:end]
        assert _streaming_rows(part, width) == (*_plain_rows(part, width), "")
