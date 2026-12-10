"""Project service snapshots and live events into a terminal transcript."""

import re
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime
from html import unescape
from itertools import islice

from msgflux.tui.activity import (
    ToolCard,
    ToolFailure,
    ToolMessage,
    Usage,
    WorkspaceChange,
)
from msgflux.tui.subagents import SubagentCard, agent_path, is_subagent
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
    def __init__(
        self,
        tool_formatters=None,
        *,
        tool_presenters=None,
        subagent_display="collapsed",
    ):
        self.messages = deque(maxlen=300)
        self.subagent_display = subagent_display
        self.subagents: dict[str, SubagentCard] = {}
        self.tasks: dict[str, Message] = {}
        self.changes = {}
        self.tool_formatters = {} if tool_formatters is None else tool_formatters
        self.tool_presenters = {} if tool_presenters is None else tool_presenters
        self.streaming = {}
        self.history_revision = None
        self.earlier_turns = 0
        self.history_visible = True
        self._history_matches = None
        self.snapshot_message_ids = set()
        self.reasoning = {}
        self.commentary = {}
        self.run_status = ""
        self.active_run_id = None
        self.inbox_receipts = set()
        self.running_tools = {}
        self.recent_tools = {}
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
            turn for turn, _ in self.streaming.values() if turn in self.turn_prompts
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
            Message("streaming", "".join(chunks), turn)
            for turn, chunks in self.streaming.values()
        ]
        entries = (
            entry
            for entry in (*self.messages, *streamed)
            if entry.role != "subagent" or self.subagent_display != "hidden"
        )
        entries = tuple(entries)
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
                        "fold",
                        f"{marker} Turn {turn + self.earlier_turns} · {count} {label}",
                        turn,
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

    def clear(self, *, preserve_changes=False):
        self.messages.clear()
        self.history_visible = False
        if not preserve_changes:
            self.changes.clear()
        self.subagents.clear()
        self.tasks.clear()
        self.reasoning.clear()
        self.commentary.clear()
        self.turn_prompts.clear()
        self.folded.clear()

    def snapshot(self, record):
        self.messages.clear()
        self.tasks.clear()
        self.turn_prompts.clear()
        self.streaming.clear()
        self.snapshot_message_ids.clear()
        self.reasoning.clear()
        self.commentary.clear()
        self.usage = None
        self.context_usage = None
        self.running_tools.clear()
        self.inbox_receipts.clear()
        self.active_run_id = None
        self.turn_number = 0
        self.run_turns.clear()
        self.earlier_turns = 0
        self.history_visible = True
        previous_pages = self._history_matches is not None
        paged = isinstance(record.at_item_id, str)
        if previous_pages or paged:
            # A new observation supplies its own saved pages. Keep live-only
            # changes, including child-run changes absent from root history.
            self.changes = {
                key: value
                for key, value in self.changes.items()
                if not isinstance(key, tuple) or len(key) == 3
            }
        self._history_matches = self.live_change_matches() if paged else None
        active_sources = {
            (run.get("run_id"), tuple(run.get("source_path", ())))
            for run in record.active_runs
        }
        self._run_starts = {
            source: start
            for source, start in self._run_starts.items()
            if source in active_sources
        }
        calls = self.restore_history(record.messages, self._history_matches)
        self.folded.intersection_update(range(1, self.turn_number + 1))
        current = self.turn_number or None
        for run in record.active_runs:
            if len(run.get("source_path", ())) <= 1 and not is_subagent(
                run.get("run_id"), run.get("source_path", ()), run
            ):
                self.bind_run(run.get("run_id"), current)
                self.active_run_id = run.get("run_id")
        for run in record.active_runs:
            if root_id := run.get("root_run_id"):
                self.bind_run(run.get("run_id"), self.run_turns.get(root_id))
        self.restore_subagents(record.active_runs)
        for state in record.running_tools:
            key = (
                state.get("run_id"),
                tuple(state.get("source_path", ())),
                state.get("tool_call_id") or state.get("tool_name"),
            )
            child = self.subagents.get(key[0])
            card = calls.pop(key[2], None) if child is None else None
            card = self.tool_card(state, card, turn=self.run_turns.get(key[0]))
            self.running_tools[key] = card
            if child is not None:
                child.tool_count += 1
            self.show_pending_tool(
                card, child.entries if child is not None else self.messages
            )
        for task in record.background_tasks:
            self.task_activity(task)
        self.restore_run_output(record.active_runs)
        for card in calls.values():
            card.status = "Recorded"
        self.run_status = "Running" if record.active_runs else ""
        self.history_revision = object()

    def prepend_history(self, messages):
        if not messages:
            return
        older = Transcript(self.tool_formatters, tool_presenters=self.tool_presenters)
        calls = older.restore_history(messages, self._history_matches)
        for card in calls.values():
            card.status = "Recorded"
        shift = -self.earlier_turns - older.turn_number
        self.earlier_turns += older.turn_number
        self.changes = {
            **{
                (key[0] + shift, key[1])
                if isinstance(key, tuple) and len(key) == 2 and key[0] is not None
                else key: change
                for key, change in older.changes.items()
            },
            **self.changes,
        }
        self.inbox_receipts.update(older.inbox_receipts)
        self.snapshot_message_ids.update(older.snapshot_message_ids)
        remaining = self.messages.maxlen - len(self.messages)
        if self.history_visible and remaining > 0:
            entries = list(older.messages)[-remaining:]
            turns = {entry.turn for entry in entries}
            prompts = {
                turn: entry
                for turn, entry in older.turn_prompts.items()
                if turn in turns
            }
            for entry in set(entries).union(prompts.values()):
                if entry.turn is not None:
                    entry.turn += shift
            self.turn_prompts.update(
                {turn + shift: entry for turn, entry in prompts.items()}
            )
            self.messages.extendleft(reversed(entries))
            self.history_revision = object()

    def task_activity(self, data, *, run_id=None, ended=False):
        task_id = data.get("task_id")
        if not task_id or task_id in self.subagents:
            return
        current = self.tasks.pop(task_id, None) if ended else self.tasks.get(task_id)
        status = data.get("status") or ("completed" if ended else "queued")
        tool = data.get("tool_name") or "Background task"
        progress = data.get("progress") or {}
        detail = progress.get("message") or progress.get("stage")
        label = f"{tool} · {status}"
        if isinstance(detail, str) and detail:
            label += f" · {detail[:160]}"
        if current is not None:
            current.text = label
        else:
            current = self.add("task", label, turn=self.run_turns.get(run_id))
        if not ended:
            self.tasks[task_id] = current

    def restore_subagents(self, runs):
        previous = self.subagents
        self.subagents = {}
        for run in runs:
            run_id = run.get("run_id")
            sources = agent_path(run.get("source_path", ()))
            if (
                not run_id
                or run_id in self.subagents
                or not is_subagent(run_id, run.get("source_path", ()), run)
            ):
                continue
            parent_id = run.get("parent_run_id") or run.get("root_run_id")
            card = SubagentCard(
                run_id,
                parent_id,
                sources[-1] if sources else run.get("namespace") or "Agent",
                self.run_turns.get(run_id),
                started_at=parse_utc_timestamp(run.get("started_at")),
            )
            if original := previous.get(run_id):
                card.expanded = original.expanded
            self.subagents[run_id] = card
        for card in self.subagents.values():
            if card.parent_id != card.run_id:
                self.subagent_entries(card.parent_id).append(card)

    def subagent_entries(self, run_id):
        child = self.subagents.get(run_id)
        return child.entries if child is not None else self.messages

    def toggle_subagent(self, run_id):
        if card := self.subagents.get(run_id):
            card.expanded = not card.expanded_in(self.subagent_display)

    def observe_subagent(self, record):
        child = self.subagents.get(record.run_id)
        if (
            child is None
            and record.run_id
            and record.type in {"run.start", "run.resume"}
        ):
            sources = agent_path(record.source_path)
            if is_subagent(record.run_id, record.source_path, record.data):
                parent_id = record.data.get("parent_run_id") or record.data.get(
                    "root_run_id"
                )
                child = SubagentCard(
                    record.run_id,
                    parent_id,
                    sources[-1] if sources else record.data.get("namespace") or "Agent",
                    self.run_turns.get(record.run_id),
                )
                self.subagents[record.run_id] = child
                if task := self.tasks.pop(record.run_id, None):
                    self.discard(task)
                self.subagent_entries(
                    parent_id if parent_id != record.run_id else None
                ).append(child)
        if child is not None:
            child.observe(record)
        return child

    def restore_run_output(self, runs):
        for run in runs:
            source = tuple(run.get("source_path", ()))
            if len(source) <= 1 and run.get("run_id") not in self.subagents:
                key = (run.get("run_id"), source)
                message_id = run.get("message_id")
                if message_id not in self.snapshot_message_ids and (
                    text := message_text(run.get("streaming_message"))
                ):
                    self.streaming[(*key, message_id)] = (
                        self.run_turns.get(key[0]),
                        [text],
                    )
                for field in _REASONING_EVENTS.values():
                    if text := message_text(run.get(field)):
                        self.add_reasoning((*key, field), text)

    def live_change_matches(self):
        # Snapshots may lack run IDs. Match each saved change to at most one
        # entry already seen live by its call ID and diff.
        live_changes = defaultdict(deque)
        for key, change in self.changes.items():
            if isinstance(key, tuple) and len(key) == 3:
                live_changes[key[-1], change].append(key)
        return live_changes

    def restore_history(self, messages, live_changes=None):
        if live_changes is None:
            live_changes = self.live_change_matches()
        calls = {}
        for message in messages or ():
            self.history_message(message, calls, live_changes)
        return calls

    def history_message(self, message, calls, live_changes):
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
                if message_id := message.get("message_id"):
                    self.snapshot_message_ids.add(message_id)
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
            self.finish_tool(
                card,
                {
                    "result": message.get("content"),
                    "workspace_change": message.get("workspace_change"),
                },
                change_id=message.get("tool_call_id"),
                live_changes=live_changes,
            )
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

    def show_pending_tool(self, card, entries=None):
        entries = self.messages if entries is None else entries
        if card.show_pending and card not in entries:
            entries.append(card)

    def finish_tool(
        self,
        card,
        data,
        entries=None,
        *,
        change_id=None,
        source=None,
        live_changes=None,
    ):
        entries = self.messages if entries is None else entries
        card.change = WorkspaceChange.from_data(data.get("workspace_change"))
        if card.change is not None:
            self.record_change(card, change_id, source, live_changes)
        presentation = card.presentation(data)
        if isinstance(presentation, ToolMessage):
            if presentation.text is None:
                card.finish(data)
                if card in entries:
                    entries.remove(card)
                return
            if isinstance(presentation.text, str):
                card.finish(data)
                message = Message("commentary", presentation.text, card.turn)
                if card in entries:
                    entries[entries.index(card)] = message
                else:
                    entries.append(message)
                return
        if isinstance(presentation, ToolFailure):
            data = {**data, "error": presentation.error}
        card.finish(data)
        if card not in entries:
            entries.append(card)

    def record_change(self, card, change_id, source, live_changes):
        if change_id is None:
            self.changes[object()] = card.change
            return
        history_key = (card.turn, change_id)
        if source is not None:
            key = (*source, change_id)
            if (
                key not in self.changes
                and card.turn is not None
                and self.changes.get(history_key) == card.change
            ):
                del self.changes[history_key]
        elif live_changes is not None and (
            matching := live_changes.get((change_id, card.change))
        ):
            key = matching.popleft()
        else:
            key = history_key
        self.changes[key] = card.change

    def tool_event(self, record):
        data = record.data
        turn = self.run_turns.get(record.run_id)
        identity = data.get("tool_call_id") or data.get("tool_name") or data.get("name")
        key = (record.run_id, record.source_path, identity)
        existing = self.running_tools.get(key)
        card = self.tool_card(data, existing, turn=turn)
        child = self.subagents.get(record.run_id)
        entries = self.subagent_entries(record.run_id)
        if child is not None and existing is None:
            child.tool_count += 1
        if record.type == "tool.end":
            self.running_tools.pop(key, None)
            self.finish_tool(
                card,
                data,
                entries,
                change_id=data.get("tool_call_id"),
                source=(record.run_id, record.source_path) if record.run_id else None,
            )
            self.recent_tools.pop(key, None)
            self.recent_tools[key] = card
            if len(self.recent_tools) > 300:
                del self.recent_tools[next(iter(self.recent_tools))]
        else:
            self.running_tools[key] = card
            self.show_pending_tool(card, entries)
        return card

    def event(self, record):
        if record.type in {"task.start", "task.update", "task.end"}:
            self.task_activity(
                record.data, run_id=record.run_id, ended=record.type == "task.end"
            )
            return
        self.bind_event_run(record)
        child = self.observe_subagent(record)
        if record.type in {"tool.start", "tool.end"}:
            return self.tool_event(record)
        elif record.type == "model.response":
            self.model_usage_event(record, child=child is not None)
        elif record.type == "tool.blocked":
            self.blocked_tool_event(record, child)
        elif child is not None:
            self.subagent_output_event(child, record)
        elif record.type in _REASONING_EVENTS:
            self.reasoning_event(record)
        elif record.type == "commentary.delta":
            self.commentary_event(record)
        else:
            if record.type in _RUN_END:
                self.settle_tools(record)
                self.settle_model_output(record)
            self.run_event(record)

    def bind_event_run(self, record):
        if record.type != "run.start":
            return
        if is_subagent(record.run_id, record.source_path, record.data):
            root_id = record.data.get("root_run_id") or record.data.get("parent_run_id")
            self.bind_run(record.run_id, self.run_turns.get(root_id))
        else:
            self.bind_run(record.run_id, self.pending_turn)

    def blocked_tool_event(self, record, child):
        tool = record.data.get("tool_name") or "Tool"
        label = f"Blocked · {tool}"
        if child is None:
            self.add("approval", label, turn=self.run_turns.get(record.run_id))
        else:
            child.entries.append(Message("subagent_blocked", label, child.turn))

    def subagent_output_event(self, card, record):
        if record.type == "commentary.delta":
            key = record.run_id, record.source_path
            if text := message_text(record.data.get("delta")):
                entry = self.commentary.get(key)
                if entry is None:
                    entry = Message("commentary", "", card.turn)
                    self.commentary[key] = entry
                    card.entries.append(entry)
                entry.text = (entry.text + text)[:2000]
        elif record.type == "message.end":
            if text := message_text(record.data.get("content")):
                current = self.commentary.pop((record.run_id, record.source_path), None)
                if current is None or current.text != text[:2000]:
                    card.entries.append(Message("commentary", text[:2000], card.turn))
        elif record.type in _RUN_END:
            self.settle_tools(record)
            self.settle_model_output(record)
            if error := message_text(record.data.get("error")):
                card.entries.append(
                    Message("subagent_blocked", error[:2000], card.turn)
                )

    def model_usage_event(self, record, *, child):
        self.settle_model_output(record)
        self.usage = Usage.from_data(record.data.get("usage"))
        if self.usage is not None:
            if not child and len(record.source_path) <= 1:
                self.context_usage = self.usage
            self.reported_usage = self.reported_usage.add(self.usage)
            if not child:
                self.record_usage(self.usage, self.run_turns.get(record.run_id))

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
        source = (record.run_id, record.source_path)
        message_id = record.data.get("message_id")
        key = (*source, message_id)
        kind = record.type
        turn = self.run_turns.get(record.run_id)
        if kind == "run.start":
            self.active_run_id = record.run_id
            self.run_status = "Running"
            started_at = parse_utc_timestamp(record.timestamp)
            if record.run_id is not None and started_at is not None:
                self._run_starts.setdefault(source, started_at)
        elif kind == "message.delta" and message_id not in self.snapshot_message_ids:
            if text := message_text(record.data.get("delta")):
                _, chunks = self.streaming.setdefault(key, (turn, []))
                chunks.append(text)
        elif kind == "message.end":
            self.end_message(record, key, turn)
        elif kind in _RUN_END:
            self.end_run(record, source, turn)

    def end_message(self, record, key, turn):
        turn, chunks = self.streaming.pop(key, (turn, ()))
        if key[2] not in self.snapshot_message_ids and (
            text := message_text(record.data.get("content")) or "".join(chunks)
        ):
            role = (
                "commentary"
                if record.data.get("phase") == "commentary"
                else "assistant"
            )
            self.add(role, text, turn=turn)

    def end_run(self, record, source, turn):
        for key in tuple(self.streaming):
            if key[:2] == source:
                message_turn, chunks = self.streaming.pop(key)
                if text := "".join(chunks):
                    role = "assistant" if key[2] is None else "streaming"
                    self.add(role, text, turn=message_turn)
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
        started_at = self._run_starts.pop(source, None)
        if (
            record.type == "run.end"
            and record.data.get("outcome", "completed") == "completed"
            and started_at is not None
            and (ended_at := parse_utc_timestamp(record.timestamp)) is not None
            and ended_at >= started_at
        ):
            self.add("run_timing", _run_timing_label(started_at, ended_at), turn=turn)
