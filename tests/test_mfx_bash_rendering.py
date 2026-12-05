"""Regression coverage for styled Bash argument previews."""

from io import StringIO
from json import dumps

import pytest

from msgflux.runtime.service.records import EventRecord, ServiceThread, SnapshotRecord
from msgflux.tui.transcript import Transcript


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_bash_command_colors_executables_and_flags(snapshot, batch):
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document
    from termflow.live.buffer import BOLD

    from msgflux.tui.rendering.surface import Surface

    command = "git diff --cached --check && git commit -m 'feat: keep --quoted'"
    arguments = {
        "command": [command, "uv run --no-sync pytest | tee log"] if batch else command,
        "timeout_ms": 5000,
    }
    transcript = Transcript()
    if snapshot:
        call = {"name": "bash", "arguments": dumps(arguments)}
        message = {
            "role": "assistant",
            "tool_calls": [{"id": "call", "function": call}],
        }
        transcript.snapshot(SnapshotRecord("thread", messages=(message,)))
    else:
        transcript.event(
            EventRecord("tool.start", "", {"tool_name": "bash", "arguments": arguments})
        )

    surface = Surface(StringIO(), "#ffc300")
    surface.paint(
        transcript, Document(), ServiceThread("thread", "main"), "Ready", (160, 16)
    )
    frame = surface.previous
    y, row = next(
        (y, frame.row_text(y))
        for y in range(frame.height)
        if "command=" in frame.row_text(y)
    )

    def color_at(fragment):
        return frame.fg[y * frame.width + row.index(fragment)]

    name_start = row.index("bash command=")
    name_end = name_start + len("bash")
    offset = y * frame.width
    assert all(
        attrs & BOLD for attrs in frame.attrs[offset + name_start : offset + name_end]
    )
    for column in (name_end, row.index("diff"), row.index("timeout_ms")):
        assert not frame.attrs[offset + column] & BOLD

    assert color_at("bash command=") == 0xEEEEEE
    assert color_at("git diff") == color_at("git commit") == 0xFFC300
    assert color_at("--cached") == color_at("--check") == color_at("-m") == 0xD47C70
    assert color_at("diff") == color_at("commit") == color_at("--quoted") == 0xC9C9C9
    assert color_at("timeout_ms") == 0xC9C9C9
    if batch:
        assert color_at("uv run") == color_at("tee log") == 0xFFC300
        assert color_at("--no-sync") == 0xD47C70
