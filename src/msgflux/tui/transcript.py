"""Project service snapshots and live events into a terminal transcript."""

from collections import deque
from dataclasses import dataclass


@dataclass(eq=False)
class Message:
    role: str
    text: str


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
        for message in record.messages or ():
            role = message.get("role")
            if role in {"user", "assistant"} and (
                text := _text(message.get("content"))
            ):
                self.add(role, text)
        for run in record.active_runs:
            source = tuple(run.get("source_path", ()))
            if len(source) <= 1 and (text := _text(run.get("streaming_message"))):
                self.streaming[run.get("run_id"), source] = [text]
        self.run_status = "Running" if record.active_runs else ""

    def event(self, record):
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
        elif kind in {"run.end", "run.error", "run.paused", "run.interrupted"}:
            if text := "".join(self.streaming.pop(key, ())):
                self.add("assistant", text)
            self.run_status = {
                "run.end": "",
                "run.error": "Run failed",
                "run.paused": "Run paused",
                "run.interrupted": "Run interrupted",
            }[kind]
            if error := _text(record.data.get("error")):
                self.add("service", error)
