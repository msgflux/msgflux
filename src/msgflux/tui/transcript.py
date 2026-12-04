"""Project service snapshots and live events into a terminal transcript."""

import re
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from html import unescape
from itertools import islice

from msgflux.tui.activity import ToolCard, ToolFailure, ToolMessage, Usage
from msgflux.utils.time import parse_utc_timestamp

_RUN_END = {
    "run.end": "",
    "run.error": "Run failed",
    "run.paused": "Run paused",
    "run.interrupted": "",
}
_REASONING_EVENTS = {
    "reasoning.delta": "reasoning",
    "reasoning_summary.delta": "reasoning_summary",
}
_STEER_MESSAGE = re.compile(
    r"<incoming_user_message>\n(.*?)\n</incoming_user_message>", re.DOTALL
)


@dataclass(eq=False)
class Message:
    role: str
    text: str
    turn: int | None = None


def message_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _run_timing_label(started_at, ended_at):
    minutes, seconds = divmod(int(ended_at - started_at), 60)
    hours, minutes = divmod(minutes, 60)
    duration = f"{seconds}s"
    if hours or minutes:
        duration = f"{minutes}m {duration}"
    if hours:
        duration = f"{hours}h {duration}"
    local = datetime.fromtimestamp(ended_at, UTC).astimezone()
    period = "AM" if local.hour < 12 else "PM"
    return (
        f"Worked for {duration} • {local.hour % 12 or 12}:{local.minute:02d} {period}"
    )


class Transcript:
    def __init__(self, tool_formatters=None, *, tool_presenters=None):
        self.messages = deque(maxlen=300)
        self.tool_formatters = {} if tool_formatters is None else tool_formatters
        self.tool_presenters = {} if tool_presenters is None else tool_presenters
        self.streaming = {}
        self.reasoning = {}
        self.commentary = {}
        self.run_status = ""
        self.active_run_id = None
        self.inbox_receipts = set()
        self.running_tools = {}
        self.usage = None
        self.context_usage = None
        self.reported_usage = Usage(None, None, None)
        self.turn_number = 0
        self.turn_prompts = {}
        self.folded = set()
        self.run_turns = {}
        self._run_starts = {}
        self.pending_turn = None

    def add(self, role, text, *, turn=None):
        if role == "user":
            self.turn_number += 1
            turn = self.turn_number
            oldest = turn - self.messages.maxlen
            self.folded = {entry for entry in self.folded if entry > oldest}
            self.run_turns = {
                run: entry for run, entry in self.run_turns.items() if entry > oldest
            }
        message = Message(role, text, turn)
        if role == "user":
            self.turn_prompts[turn] = message
            self.turn_prompts.pop(oldest, None)
        self.messages.append(message)
        return message

    def latest_answer(self):
        return next(
            (
                entry.text
                for entry in reversed(self.messages)
                if entry.role == "assistant"
            ),
            "",
        )

    def bind_run(self, run_id, turn):
        if run_id is not None and turn is not None:
            self.run_turns[run_id] = turn

    def insert_steer(self, run_id, text, *, after=None):
        prior_turn = self.run_turns.get(run_id)
        message = self.add("user", text)
        if after is not None and after in self.messages:
            # A fast drain can arrive before the response discloses its ID.
            # Place the steer back at that boundary before showing later output.
            index = self.messages.index(after) + 1
            self.messages.pop()
            if prior_turn is not None:
                for entry in islice(self.messages, index, None):
                    if entry.turn == prior_turn:
                        entry.turn = message.turn
            self.messages.insert(index, message)
        self.bind_run(run_id, message.turn)

    def fold(self, number=None):
        turns = {
            entry.turn for entry in self.messages if entry.turn in self.turn_prompts
        }
        turns.update(
            turn
            for run_id, _ in self.streaming
            if (turn := self.run_turns.get(run_id)) in self.turn_prompts
        )
        if not turns:
            return False
        selected = max(turns) if number is None else number
        if selected not in turns:
            return False
        self.folded.symmetric_difference_update({selected})
        return True

    def visible_messages(self):
        streamed = [
            Message("streaming", "".join(chunks), self.run_turns.get(run_id))
            for (run_id, _), chunks in self.streaming.items()
        ]
        entries = (*self.messages, *streamed)
        groups = {}
        for entry in entries:
            if entry.turn in self.turn_prompts:
                events = groups.setdefault(entry.turn, [])
                if entry.role != "user":
                    events.append(entry)
        for entry in entries:
            turn = entry.turn
            if turn in groups:
                events = groups.pop(turn)
                yield self.turn_prompts[turn]
                if events or turn in self.folded:
                    collapsed = turn in self.folded
                    marker = "▸" if collapsed else "▾"
                    count = len(events)
                    label = "event" if count == 1 else "events"
                    yield Message(
                        "fold", f"{marker} Turn {turn} · {count} {label}", turn
                    )
                    if not collapsed:
                        yield from events
            elif turn not in self.turn_prompts:
                yield entry

    def discard(self, message):
        if message in self.messages:
            self.messages.remove(message)
        if message.role == "user" and self.turn_prompts.get(message.turn) is message:
            self.turn_prompts.pop(message.turn, None)
            self.folded.discard(message.turn)
            if message.turn == self.turn_number:
                bound = message.turn in self.run_turns.values()
                if not bound:
                    self.turn_number -= 1

    def clear(self):
        self.messages.clear()
        self.reasoning.clear()
        self.commentary.clear()
        self.turn_prompts.clear()
        self.folded.clear()

    def snapshot(self, record):
        self.messages.clear()
        self.turn_prompts.clear()
        self.streaming.clear()
        self.reasoning.clear()
        self.commentary.clear()
        self.usage = None
        self.context_usage = None
        self.running_tools.clear()
        self.inbox_receipts.clear()
        self.active_run_id = None
        self.turn_number = 0
        self.run_turns.clear()
        active_sources = {
            (run.get("run_id"), tuple(run.get("source_path", ())))
            for run in record.active_runs
        }
        self._run_starts = {
            source: start
            for source, start in self._run_starts.items()
            if source in active_sources
        }
        calls = {}
        for message in record.messages or ():
            self.history_message(message, calls)
        self.folded.intersection_update(range(1, self.turn_number + 1))
        current = self.turn_number or None
        for run in record.active_runs:
            if len(run.get("source_path", ())) <= 1:
                self.bind_run(run.get("run_id"), current)
                self.active_run_id = run.get("run_id")
        for run in record.active_runs:
            if root_id := run.get("root_run_id"):
                self.bind_run(run.get("run_id"), self.run_turns.get(root_id))
        for state in record.running_tools:
            key = (
                state.get("run_id"),
                tuple(state.get("source_path", ())),
                state.get("tool_call_id") or state.get("tool_name"),
            )
            card = calls.pop(key[2], None)
            card = self.tool_card(state, card, turn=self.run_turns.get(key[0]))
            self.running_tools[key] = card
            self.show_pending_tool(card)
        self.restore_run_output(record.active_runs)
        for card in calls.values():
            card.status = "Recorded"
        self.run_status = "Running" if record.active_runs else ""

    def restore_run_output(self, runs):
        for run in runs:
            source = tuple(run.get("source_path", ()))
            if len(source) <= 1:
                key = (run.get("run_id"), source)
                if text := message_text(run.get("streaming_message")):
                    self.streaming[key] = [text]
                for field in _REASONING_EVENTS.values():
                    if text := message_text(run.get(field)):
                        self.add_reasoning((*key, field), text)

    def history_message(self, message, calls):
        role = message.get("role")
        turn = self.turn_number or None
        if role in {"user", "assistant"} and (
            text := message_text(message.get("content"))
        ):
            presentation = (
                "commentary"
                if role == "assistant" and message.get("phase") == "commentary"
                else role
            )
            if role == "user":
                self.restore_user(text, message.get("inbox_receipts"))
            else:
                self.add(presentation, text, turn=turn)
        if role == "assistant":
            for call in message.get("tool_calls") or ():
                function = call.get("function") or {}
                name = function.get("name")
                arguments = function.get("arguments")
                call_id = call.get("id")
                card = self.tool_card(
                    {"tool_name": name, "arguments": arguments},
                    turn=turn,
                )
                if call_id:
                    calls[call_id] = card
                else:
                    card.status = "Recorded"
                self.show_pending_tool(card)
        elif role == "tool":
            card = calls.pop(message.get("tool_call_id"), None)
            if card is None:
                card = self.tool_card({"tool_name": message.get("name")}, turn=turn)
            self.finish_tool(card, {"result": message.get("content")})
        if usage := Usage.from_data(message.get("usage")):
            self.context_usage = usage
            self.record_usage(usage, turn)

    def restore_user(self, text, receipts):
        if receipts:
            self.inbox_receipts.update(receipts)
        # Older snapshots expose the inbox envelope without receipt metadata.
        parts = list(_STEER_MESSAGE.finditer(text))
        if parts and "\n".join(part[0] for part in parts) == text:
            for part in parts:
                self.add("user", unescape(part[1]))
            return
        self.add("user", text)

    def record_usage(self, usage, turn):
        self.usage = usage
        if summary := usage.summary():
            self.add("usage", summary, turn=turn)

    def tool_card(self, data, card=None, *, turn=None):
        name = data.get("tool_name") or data.get("name")
        display = data.get("display_name")
        if card is None:
            card = ToolCard.from_call(
                display or name or "Tool",
                data.get("arguments"),
                formatter=self.tool_formatters.get(name),
                presenter=self.tool_presenters.get(name),
                tool_name=name,
            )
        else:
            if display:
                card.name = display
            if data.get("arguments") is not None:
                card.set_arguments(data["arguments"])
        if card.turn is None:
            card.turn = turn
        return card

    def show_pending_tool(self, card):
        if card.show_pending and card not in self.messages:
            self.messages.append(card)

    def finish_tool(self, card, data):
        presentation = card.presentation(data)
        if isinstance(presentation, ToolMessage):
            if presentation.text is None:
                self.discard(card)
                return
            if isinstance(presentation.text, str):
                if card in self.messages:
                    position = self.messages.index(card)
                    self.messages[position] = Message(
                        "commentary", presentation.text, card.turn
                    )
                else:
                    self.add("commentary", presentation.text, turn=card.turn)
                return
        if isinstance(presentation, ToolFailure):
            data = {**data, "error": presentation.error}
        card.finish(data)
        if card not in self.messages:
            self.messages.append(card)

    def tool_event(self, record):
        data = record.data
        turn = self.run_turns.get(record.run_id)
        identity = data.get("tool_call_id") or data.get("tool_name") or data.get("name")
        key = (record.run_id, record.source_path, identity)
        card = self.tool_card(data, self.running_tools.get(key), turn=turn)
        if record.type == "tool.end":
            self.running_tools.pop(key, None)
            self.finish_tool(card, data)
        else:
            self.running_tools[key] = card
            self.show_pending_tool(card)

    def event(self, record):
        if record.type == "run.start":
            if len(record.source_path) <= 1:
                self.bind_run(record.run_id, self.pending_turn)
            else:
                root_id = record.data.get("root_run_id") or record.data.get(
                    "parent_run_id"
                )
                self.bind_run(record.run_id, self.run_turns.get(root_id))
        if record.type in {"tool.start", "tool.end"}:
            self.tool_event(record)
        elif record.type in _REASONING_EVENTS:
            self.reasoning_event(record)
        elif record.type == "commentary.delta":
            self.commentary_event(record)
        elif record.type == "model.response":
            self.settle_model_output(record)
            self.usage = Usage.from_data(record.data.get("usage"))
            if self.usage is not None:
                if len(record.source_path) <= 1:
                    self.context_usage = self.usage
                self.reported_usage = self.reported_usage.add(self.usage)
                self.record_usage(self.usage, self.run_turns.get(record.run_id))
        else:
            if record.type in _RUN_END:
                self.settle_tools(record)
                self.settle_model_output(record)
            self.run_event(record)

    def settle_tools(self, record):
        for key in tuple(self.running_tools):
            run_id, path, _ = key
            if (
                run_id == record.run_id
                and path[: len(record.source_path)] == record.source_path
            ):
                self.running_tools.pop(key).status = "Ended"

    def reasoning_event(self, record):
        if len(record.source_path) <= 1 and (
            text := message_text(record.data.get("delta"))
        ):
            self.add_reasoning(
                (record.run_id, record.source_path, _REASONING_EVENTS[record.type]),
                text,
            )

    def add_reasoning(self, key, text):
        if (entry := self.reasoning.get(key)) is not None:
            entry.text += text
        else:
            self.reasoning[key] = self.add(
                "reasoning", text, turn=self.run_turns.get(key[0])
            )

    def commentary_event(self, record):
        source = record.source_path
        if len(source) > 1 or not (text := message_text(record.data.get("delta"))):
            return
        key = (record.run_id, source)
        if (entry := self.commentary.get(key)) is None:
            self.commentary[key] = self.add(
                "commentary", text, turn=self.run_turns.get(record.run_id)
            )
        else:
            entry.text += text

    def settle_model_output(self, record):
        self.commentary.pop((record.run_id, record.source_path), None)
        for field in _REASONING_EVENTS.values():
            self.reasoning.pop((record.run_id, record.source_path, field), None)

    def run_event(self, record):
        if len(record.source_path) > 1:
            return
        key = (record.run_id, record.source_path)
        kind = record.type
        turn = self.run_turns.get(record.run_id)
        if kind == "run.start":
            self.active_run_id = record.run_id
            self.run_status = "Running"
            started_at = parse_utc_timestamp(record.timestamp)
            if record.run_id is not None and started_at is not None:
                self._run_starts.setdefault(key, started_at)
        elif kind == "message.delta":
            if text := message_text(record.data.get("delta")):
                self.streaming.setdefault(key, []).append(text)
        elif kind == "message.end":
            chunks = self.streaming.pop(key, ())
            if text := message_text(record.data.get("content")) or "".join(chunks):
                self.add("assistant", text, turn=turn)
        elif kind in _RUN_END:
            self.end_run(record, key, turn)

    def end_run(self, record, key, turn):
        if text := "".join(self.streaming.pop(key, ())):
            self.add("assistant", text, turn=turn)
        if self.active_run_id in {None, record.run_id}:
            self.active_run_id = None
            self.run_status = _RUN_END[record.type]
        error = message_text(record.data.get("error"))
        if record.type == "run.interrupted":
            detail = (
                f" · {error}" if error and error != "Service run interrupted" else ""
            )
            self.add("interruption", f"⏸ Run interrupted{detail}", turn=turn)
        elif error:
            self.add("service", error, turn=turn)
        started_at = self._run_starts.pop(key, None)
        if (
            record.type == "run.end"
            and record.data.get("outcome", "completed") == "completed"
            and started_at is not None
            and (ended_at := parse_utc_timestamp(record.timestamp)) is not None
            and ended_at >= started_at
        ):
            self.add("run_timing", _run_timing_label(started_at, ended_at), turn=turn)
