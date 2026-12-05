"""A bounded view of one observed subagent execution."""

from collections import deque
from dataclasses import dataclass, field
from time import time

from msgflux.utils.time import parse_utc_timestamp

_SUBAGENT_STATES = {
    "running": ("◌", "Running"),
    "completed": ("✓", "Done"),
    "failed": ("\u00d7", "Failed"),
    "paused": ("Ⅱ", "Paused"),
    "interrupted": ("—", "Cancelled"),
}
_RUN_STATES = {
    "run.start": "running",
    "run.resume": "running",
    "run.error": "failed",
    "run.paused": "paused",
    "run.interrupted": "interrupted",
}


@dataclass(eq=False)
class SubagentCard:
    run_id: str
    parent_id: str | None
    name: str
    turn: int | None
    started_at: float | None = None
    status: str = "running"
    finished_at: float | None = None
    entries: deque = field(default_factory=lambda: deque(maxlen=48))
    tool_count: int = 0
    expanded: bool | None = None
    role = "subagent"

    def expanded_in(self, mode):
        return self.expanded if self.expanded is not None else mode == "expanded"

    def observe(self, event):
        status = _RUN_STATES.get(event.type)
        if event.type == "run.end":
            outcome = event.data.get("outcome", "completed")
            status = outcome if outcome in _SUBAGENT_STATES else "completed"
        if status is not None:
            self.status = status
            stamp = parse_utc_timestamp(event.timestamp)
            if status == "running":
                self.finished_at = None
                if self.started_at is None:
                    self.started_at = stamp
            else:
                self.finished_at = stamp

    @property
    def text(self):
        return self.title("collapsed")

    def title(self, mode):
        marker = "▾" if self.expanded_in(mode) else "▸"
        symbol, status = _SUBAGENT_STATES[self.status]
        detail = [status]
        if self.tool_count:
            tool = "tool" if self.tool_count == 1 else "tools"
            detail.append(f"{self.tool_count} {tool}")
        if self.started_at is not None:
            end = self.finished_at if self.finished_at is not None else time()
            detail.append(f"{max(0, end - self.started_at):.1f}s")
        return f"{marker} {symbol} {self.name} · " + " · ".join(detail)


def is_subagent(run_id, source_path, data):
    parent = data.get("parent_run_id") or data.get("root_run_id")
    return bool(parent and parent != run_id) or len(agent_path(source_path)) > 1


def agent_path(source_path):
    return [
        part.removeprefix("agent:") for part in source_path if part.startswith("agent:")
    ]
