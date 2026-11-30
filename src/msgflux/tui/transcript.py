"""Project service snapshots and live events into a terminal transcript."""

from collections import deque
from dataclasses import dataclass

from msgflux.tui.activity import ToolCard, Usage

_RUN_END = {
    "run.end": "",
    "run.error": "Run failed",
    "run.paused": "Run paused",
    "run.interrupted": "Run interrupted",
}


@dataclass(eq=False)
class Message:
    role: str
    text: str
    title: str | None = None


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


class Transcript:
    def __init__(self):
        self.messages = deque(maxlen=300)
        self.streaming = {}
        self.run_status = ""
        self.running_tools = {}
        self.usage = None
        self.reported_usage = Usage(None, None, None)

    def add(self, role, text):
        message = Message(role, text)
        self.messages.append(message)
        return message

    def discard(self, message):
        if message in self.messages:
            self.messages.remove(message)

    def snapshot(self, record):
        self.messages.clear()
        self.streaming.clear()
        self.running_tools.clear()
        calls = {}
        for message in record.messages or ():
            self.history_message(message, calls)
        for state in record.running_tools:
            key = (
                state.get("run_id"),
                tuple(state.get("source_path", ())),
                state.get("tool_call_id") or state.get("tool_name"),
            )
            card = calls.pop(key[2], None)
            self.running_tools[key] = self.tool_card(state, card)
        for run in record.active_runs:
            source = tuple(run.get("source_path", ()))
            if len(source) <= 1 and (text := _text(run.get("streaming_message"))):
                self.streaming[run.get("run_id"), source] = [text]
        for card in calls.values():
            card.status = "Recorded"
        self.run_status = "Running" if record.active_runs else ""

    def history_message(self, message, calls):
        role = message.get("role")
        if role in {"user", "assistant"} and (text := _text(message.get("content"))):
            self.add(role, text)
        if role == "assistant":
            for call in message.get("tool_calls") or ():
                function = call.get("function") or {}
                name = function.get("name")
                card = self.tool_card(
                    {"tool_name": name, "arguments": function.get("arguments")}
                )
                if call_id := call.get("id"):
                    calls[call_id] = card
                else:
                    card.status = "Recorded"
        elif role == "tool":
            card = calls.pop(message.get("tool_call_id"), None)
            if card is None:
                card = self.tool_card({"tool_name": message.get("name")})
            card.finish({"result": message.get("content")})

    def tool_card(self, data, card=None):
        name = data.get("tool_name") or data.get("name")
        display = data.get("display_name")
        if card is None:
            card = ToolCard.from_call(display or name or "Tool", data.get("arguments"))
        elif display:
            card.name = display
        if card not in self.messages:
            self.messages.append(card)
        return card

    def tool_event(self, record):
        data = record.data
        identity = data.get("tool_call_id") or data.get("tool_name") or data.get("name")
        key = (record.run_id, record.source_path, identity)
        card = self.tool_card(data, self.running_tools.get(key))
        if record.type == "tool.end":
            self.running_tools.pop(key, None)
            card.finish(data)
        else:
            self.running_tools[key] = card

    def event(self, record):
        if record.type in {"tool.start", "tool.end"}:
            self.tool_event(record)
        elif record.type == "model.response":
            self.usage = Usage.from_data(record.data.get("usage"))
            if self.usage is not None:
                self.reported_usage = self.reported_usage.add(self.usage)
        else:
            if record.type in _RUN_END:
                self.settle_tools(record)
            self.run_event(record)

    def settle_tools(self, record):
        for key in tuple(self.running_tools):
            run_id, path, _ = key
            if (
                run_id == record.run_id
                and path[: len(record.source_path)] == record.source_path
            ):
                self.running_tools.pop(key).status = "Ended"

    def run_event(self, record):
        if len(record.source_path) > 1:
            return
        key = (record.run_id, record.source_path)
        kind = record.type
        if kind == "run.start":
            self.run_status = "Running"
        elif kind == "message.delta":
            if text := _text(record.data.get("delta")):
                self.streaming.setdefault(key, []).append(text)
        elif kind == "message.end":
            chunks = self.streaming.pop(key, ())
            if text := _text(record.data.get("content")) or "".join(chunks):
                self.add("assistant", text)
        elif kind in _RUN_END:
            if text := "".join(self.streaming.pop(key, ())):
                self.add("assistant", text)
            self.run_status = _RUN_END[kind]
            if error := _text(record.data.get("error")):
                self.add("service", error)
