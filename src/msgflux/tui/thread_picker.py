"""Search and selection state for the thread picker."""

from msgflux.tui.transcript import message_text


class ThreadPicker:
    def __init__(self, threads, current_thread_id):
        self.threads = threads
        self.matches = threads
        self.query = ""
        self.index = next(
            (
                i
                for i, thread in enumerate(threads)
                if thread.thread_id == current_thread_id
            ),
            0,
        )
        self.previews = {}

    @property
    def selected(self):
        matches = self.matches
        return matches[self.index] if matches else None

    def move(self, amount):
        self.index = max(0, min(self.index + amount, len(self.matches) - 1))

    def filter(self, query):
        self.query = query
        self.index = 0
        needle = query.casefold()
        self.matches = tuple(
            thread
            for thread in self.threads
            if needle
            in f"{thread.agent_id} {thread.thread_id} {thread.cwd or ''}".casefold()
        )

    def preview(self, snapshot):
        first = next(
            (
                " ".join(text.split())
                for message in snapshot.messages or ()
                if message.get("role") == "user"
                and (text := message_text(message.get("content"))).strip()
            ),
            "",
        )
        self.previews[snapshot.thread_id] = (
            (first[:240] + "…") if len(first) > 240 else first
        )
