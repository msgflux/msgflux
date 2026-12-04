"""Search and selection state for browsing threads by working directory."""

from dataclasses import dataclass

from msgflux.runtime.service.records import ServiceThread
from msgflux.tui.transcript import message_text


@dataclass(frozen=True)
class Directory:
    cwd: str | None
    threads: tuple[ServiceThread, ...]

    @property
    def label(self):
        return self.cwd or "No working directory"


class ThreadPicker:
    def __init__(self, threads, current_thread_id, previews=None):
        by_directory = {}
        for thread in threads:
            by_directory.setdefault(thread.cwd, []).append(thread)
        self.directories = tuple(
            Directory(cwd, tuple(entries)) for cwd, entries in by_directory.items()
        )
        self.directory = None
        self.directory_query = ""
        self.previews = {
            thread_id: _excerpt(prompt)
            for thread_id, prompt in (previews or {}).items()
        }
        self.filter("")
        self.index = next(
            (
                index
                for index, directory in enumerate(self.matches)
                if any(
                    thread.thread_id == current_thread_id
                    for thread in directory.threads
                )
            ),
            0,
        )

    @property
    def selected(self):
        return self.matches[self.index] if self.matches else None

    def move(self, amount):
        self.index = max(0, min(self.index + amount, len(self.matches) - 1))

    def enter(self):
        if self.directory is None and self.selected is not None:
            self.directory = self.selected
            self.directory_query = self.query
            self.filter("")

    def back(self):
        directory = self.directory
        self.directory = None
        self.filter(self.directory_query)
        self.index = self.matches.index(directory)

    def filter(self, query):
        self.query = query
        self.index = 0
        needle = query.casefold()

        def matches(thread):
            preview = self.previews.get(thread.thread_id) or ""
            text = (
                f"{thread.agent_id} {thread.thread_id} {thread.title or ''} {preview}"
            )
            return needle in text.casefold()

        if self.directory is None:
            self.matches = tuple(
                directory
                for directory in self.directories
                if needle in directory.label.casefold()
                or any(matches(thread) for thread in directory.threads)
            )
        else:
            self.matches = tuple(
                thread for thread in self.directory.threads if matches(thread)
            )

    def preview(self, snapshot):
        self.previews[snapshot.thread_id] = next(
            (
                _excerpt(text)
                for message in snapshot.messages or ()
                if message.get("role") == "user"
                and (text := message_text(message.get("content"))).strip()
            ),
            "",
        )


def _excerpt(prompt):
    line = " ".join(prompt.split())
    return f"{line[:240]}…" if len(line) > 240 else line
