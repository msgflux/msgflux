"""Read-only local file previews opened from the transcript."""

import asyncio
import os
import re
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit
from weakref import WeakValueDictionary

from termflow.ansi.utils import wrap_ansi
from termflow.syntax import Highlighter

from msgflux.tui.panels import PanelContent, PanelTab
from msgflux.tui.rendering.markdown import markdown_rows, safe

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

    def render(self, width, accent):
        language = (self.path.suffix.removeprefix(".") or self.path.name).lower()
        rows, starts = _file_rows(
            self.lines,
            language,
            width,
            accent,
            source_view=self.target_line is not None,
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
        return PanelContent(rows, str(self.path), " · ".join(status), target)


def setup(mfx):
    previews = WeakValueDictionary()

    async def open_file(uri, context):
        path, line = file_target(uri, context.thread.cwd)
        preview = previews.get(path)
        if preview is None:
            preview = await asyncio.to_thread(FilePreview.read, path)
            previews[path] = preview
        if line is not None:
            preview.target_line = line
        return PanelTab(
            path.as_uri(),
            path.name,
            preview.render,
            preview.refresh,
            jump=line is not None,
        )

    mfx.register_panel("file", open_file)


@lru_cache(maxsize=4)
def _file_rows(lines, language, width, accent, *, source_view):
    if language in {"md", "markdown", "mdown"} and not source_view:
        return markdown_rows("\n".join(lines), width, accent), ()
    clean = [safe(line).expandtabs() for line in lines]
    # The highlighter drops its final empty row. Keep real trailing blank lines.
    highlighted = Highlighter().highlight_lines([*clean, ""], language)[: len(clean)]
    rows, starts = [], []
    for line in highlighted:
        starts.append(len(rows))
        rows.extend(wrap_ansi(line, width, break_words=True) or ("",))
    return tuple(rows), tuple(starts)
