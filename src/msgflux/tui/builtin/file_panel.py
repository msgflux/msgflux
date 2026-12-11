"""Read-only local file previews opened from the transcript."""

import asyncio
import os
import re
import stat
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit
from weakref import WeakValueDictionary

from termflow.ansi.utils import wrap_ansi
from termflow.syntax import Highlighter

from msgflux.tui.panels import PanelContent, PanelTab
from msgflux.tui.rendering.markdown import markdown_rows, safe
from msgflux.tui.rendering.palette import READ, SEARCH
from msgflux.tui.workspace_activity import SearchExcerpt

_MAX_BYTES = 512 * 1024


def file_target(uri, cwd):
    url = urlsplit(uri)
    if url.scheme not in {"", "file"} or url.netloc.lower() not in {"", "localhost"}:
        raise ValueError("Only local file links can be opened.")
    path = Path(unquote(url.path))
    if not url.path or "\0" in str(path):
        raise ValueError("The file link must contain a path.")
    if not path.is_absolute():
        if cwd is None:
            raise ValueError(
                "The thread has no working directory for this relative link."
            )
        path = Path(cwd) / path
    anchor = re.fullmatch(r"L?([1-9][0-9]{0,8})(?:-L?[1-9][0-9]{0,8})?", url.fragment)
    return path, int(anchor[1]) if anchor else None


def _version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass
class FilePreview:
    path: Path
    lines: tuple[str, ...]
    truncated: bool = False
    version: tuple = ()
    target_line: int | None = None
    unavailable: bool = False
    activity_ranges: tuple[
        tuple[int, int] | tuple[int, int, str] | SearchExcerpt, ...
    ] = ()
    query: str = ""
    match_index: int = 0
    light: bool = False

    @classmethod
    def read(cls, path):
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Only regular files can be opened.")
            data = source.read(_MAX_BYTES + 1)
            if _version(info) != _version(os.fstat(source.fileno())):
                raise BlockingIOError("File changed while reading.")
        if b"\0" in data:
            raise ValueError("This file is not text.")
        truncated = len(data) > _MAX_BYTES
        text = data[:_MAX_BYTES].decode("utf-8", errors="replace")
        return cls(path, tuple(text.splitlines()), truncated, _version(info))

    def reload(self):
        """Keep the last readable revision while a file is being rewritten."""
        try:
            if self.version != _version(self.path.stat()) or self.unavailable:
                return self.read(self.path)
        except BlockingIOError:
            pass
        except (OSError, ValueError):
            if not self.unavailable:
                return FilePreview(
                    self.path,
                    self.lines,
                    self.truncated,
                    self.version,
                    unavailable=True,
                )
        return None

    def update(self, revision):
        self.lines = revision.lines
        self.version = revision.version
        self.truncated = revision.truncated
        self.unavailable = revision.unavailable

    async def refresh(self):
        revision = await asyncio.to_thread(self.reload)
        if revision is None:
            return False
        self.update(revision)
        return True

    def find(self, query):
        self.query = query.casefold()
        self.match_index = 0

    def next_match(self):
        self.match_index += 1

    def render(self, width, accent):
        language = source_language(self.path)
        rows, starts = _file_rows(
            self.lines,
            language,
            width,
            accent,
            source_view=bool(self.target_line or self.activity_ranges or self.query),
            light=self.light,
        )
        target = None
        status = []
        if self.unavailable:
            status.append("File unavailable · last readable version")
        if self.truncated:
            status.append("Preview limited to 512 KiB")
        if self.target_line is not None:
            line = min(self.target_line, len(starts))
            if line:
                target = starts[line - 1]
            status.append(f"Line {line}" if line else "Empty file")
        highlighted = set()
        activity = []
        for first, last, color in _activity_lines(self.lines, self.activity_ranges):
            span = _source_rows(starts, len(rows), first, last)
            if span:
                activity.append((span, color))
        activity.sort(key=lambda item: item[1] != SEARCH)
        if self.query:
            matches = [
                index
                for index, line in enumerate(self.lines, 1)
                if self.query in line.casefold()
            ]
            for line in matches:
                highlighted.update(_source_rows(starts, len(rows), line, line))
            if matches:
                current = self.match_index % len(matches)
                target = starts[matches[current] - 1]
                status.insert(0, f"{current + 1}/{len(matches)} matches")
            else:
                status.insert(0, "No matches")
        return PanelContent(
            rows,
            str(self.path),
            " · ".join(status),
            target,
            highlight_rows=frozenset(highlighted),
            activity_spans=tuple(activity),
        )


def _source_rows(starts, row_count, first, last):
    if first > len(starts):
        return range(0)
    stop = starts[last] if last < len(starts) else row_count
    return range(starts[first - 1], stop)


@lru_cache(maxsize=8)
def _activity_lines(lines, highlights):
    wanted = {span.text for span in highlights if isinstance(span, SearchExcerpt)}
    positions = {}
    if wanted:
        for number, line in enumerate(lines, 1):
            if line in wanted:
                positions[line] = None if line in positions else number
    ranges = []
    for span in highlights:
        if isinstance(span, SearchExcerpt):
            if number := positions.get(span.text):
                ranges.append((number, number, SEARCH))
            continue
        first, last, *kind = span
        if first < 0:
            first, last = max(1, len(lines) + first + 1), len(lines) + last + 1
        if 1 <= first <= last:
            ranges.append((first, last, SEARCH if kind == ["Searched"] else READ))
    return tuple(ranges)


def setup(mfx, *, light=False):
    previews = WeakValueDictionary()

    async def open_file(uri, context, *, highlights=()):
        path, line = file_target(uri, context.thread.cwd)
        preview = previews.get(path)
        if preview is None:
            preview = await asyncio.to_thread(FilePreview.read, path)
            preview.light = light
        else:
            preview = replace(preview)
        previews[path] = preview
        if line is not None:
            preview.target_line = line
        elif ranges := _activity_lines(preview.lines, highlights):
            preview.target_line = ranges[0][0]
        elif preview.activity_ranges:
            preview.target_line = None
        preview.activity_ranges = highlights
        preview.find("")
        return PanelTab(
            path.as_uri(),
            path.name,
            preview.render,
            preview.refresh,
            jump=line is not None or bool(highlights),
            find=preview.find,
            next_match=preview.next_match,
        )

    mfx.register_panel("file", open_file)


@lru_cache(maxsize=4)
def _file_rows(lines, language, width, accent, *, source_view, light=False):
    if language in {"md", "markdown", "mdown"} and not source_view:
        return markdown_rows("\n".join(lines), width, accent), ()
    rows, starts = [], []
    for line in highlight_source_lines(lines, language, light=light):
        starts.append(len(rows))
        rows.extend(wrap_ansi(line, width, break_words=True) or ("",))
    return tuple(rows), tuple(starts)


def source_language(path):
    path = Path(path)
    return (path.suffix.removeprefix(".") or path.name).lower()


def highlight_source_lines(lines, language, *, light=False):
    clean = [safe(line).expandtabs() for line in lines]
    # The highlighter drops its final empty row. Keep real trailing blank lines.
    highlighter = Highlighter(style="default" if light else "monokai")
    return highlighter.highlight_lines([*clean, ""], language)[: len(clean)]
