"""Coverage for elapsed run time in the MFX transcript."""

from datetime import datetime
from io import StringIO

import pytest

from msgflux.runtime.service.records import EventRecord, ServiceThread, SnapshotRecord
from msgflux.tui.transcript import Transcript

_START = "2026-12-03T20:27:11Z"
_END = "2026-12-03T20:33:00Z"
_ROOT = ("agent:main",)


def test_run_timing_is_muted_after_the_final_response():
    pytest.importorskip("prompt_toolkit")
    pytest.importorskip("termflow")
    from prompt_toolkit.document import Document

    from msgflux.tui.rendering.surface import Surface

    transcript = Transcript()
    prompt = transcript.add("user", "Question")
    transcript.pending_turn = prompt.turn
    transcript.event(EventRecord("run.start", _START, {}, "root", _ROOT))
    nested = (*_ROOT, "agent:child")
    transcript.event(EventRecord("run.start", _START, {}, "child", nested))
    transcript.event(EventRecord("run.end", _END, {}, "child", nested))
    transcript.event(
        EventRecord("message.end", _END, {"content": "Final response"}, "root", _ROOT)
    )
    assert all(message.role != "run_timing" for message in transcript.messages)
    finished = EventRecord("run.end", _END, {"outcome": "completed"}, "root", _ROOT)
    transcript.event(finished)
    transcript.event(finished)

    answer, timing = list(transcript.messages)[-2:]
    assert answer.text == "Final response"
    local_time = (
        datetime.fromisoformat(_END).astimezone().strftime("%I:%M %p").lstrip("0")
    )
    assert timing.text == f"Worked for 5m 49s • {local_time}"
    assert timing.turn == answer.turn == prompt.turn
    assert transcript.latest_answer() == answer.text

    surface = Surface(StringIO(), "#ffc300")
    surface.paint(
        transcript, Document(), ServiceThread("thread", "main"), "Ready", (90, 20)
    )
    frame = surface.previous
    rows = [frame.row_text(y) for y in range(frame.height)]
    y, row = next((y, row) for y, row in enumerate(rows) if timing.text in row)
    assert any(answer.text in row for row in rows[:y])
    start = y * frame.width + row.index(timing.text)
    assert set(frame.fg[start : start + len(timing.text)]) == {0x999999}


@pytest.mark.parametrize(
    ("event_type", "outcome"),
    [("run.interrupted", None), ("run.error", None), ("run.end", "failed")],
)
def test_unsuccessful_runs_do_not_show_completion_timing(event_type, outcome):
    transcript = Transcript()
    transcript.event(EventRecord("run.start", _START, {}, "root", _ROOT))
    transcript.event(EventRecord(event_type, _END, {"outcome": outcome}, "root", _ROOT))
    assert all(message.role != "run_timing" for message in transcript.messages)


def test_timing_survives_reconnect_when_the_run_is_still_active():
    transcript = Transcript()
    transcript.event(EventRecord("run.start", _START, {}, "root", _ROOT))
    transcript.snapshot(
        SnapshotRecord(
            "thread", active_runs=({"run_id": "root", "source_path": list(_ROOT)},)
        )
    )
    transcript.event(EventRecord("run.end", _END, {}, "root", _ROOT))
    assert transcript.messages[-1].text.startswith("Worked for 5m 49s • ")
