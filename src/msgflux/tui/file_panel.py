"""Read-only local file previews opened from the transcript."""

import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit

from termflow.ansi import visible_length

_OSC_LINK = re.compile(r"\x1b\]8;[^;]*;([^\x1b\x07]*)(?:\x1b\\|\x07)")
_MAX_BYTES = 512 * 1024
_NORMAL_WIDTH = 0.4
_EXPANDED_WIDTH = 0.75


def file_links(line):
    """Yield display columns for file hyperlinks in one rendered row."""
    column, previous, target = 0, 0, ""
    for marker in _OSC_LINK.finditer(line):
        end = column + visible_length(line[previous : marker.start()])
        if target.lower().startswith("file://") and end > column:
            yield column, end, target
        target = marker[1]
        column, previous = end, marker.end()
    if target.lower().startswith("file://"):
        end = column + visible_length(line[previous:])
        if end > column:
            yield column, end, target


def file_target(uri):
    url = urlsplit(uri)
    if url.scheme != "file" or url.netloc.lower() not in {"", "localhost"}:
        raise ValueError("Only local file links can be opened.")
    path = Path(unquote(url.path))
    if not path.is_absolute() or "\0" in str(path):
        raise ValueError("The file link must contain an absolute path.")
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
    scroll: int = 0
    target_line: int | None = None
    jump: bool = False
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


def reload_files(previews):
    return [
        (preview, revision) for preview in previews if (revision := preview.reload())
    ]


@dataclass(frozen=True)
class FileScrollbar:
    x: int
    top: int
    height: int
    thumb: int
    thumb_size: int
    maximum: int

    @classmethod
    def for_view(cls, x, top, height, total, scroll):
        if height < 2 or total <= height:
            return None
        size = min(height - 1, max(1, round(height * height / total)))
        maximum = total - height
        thumb = top + round((height - size) * scroll / maximum)
        return cls(x, top, height, thumb, size, maximum)

    def offset(self, row):
        if self.thumb <= row < self.thumb + self.thumb_size:
            return row - self.thumb
        return self.thumb_size // 2

    def scroll_at(self, row, offset):
        travel = self.height - self.thumb_size
        position = max(0, min(travel, row - self.top - offset))
        return round(position * self.maximum / travel)


class FilePanel:
    def __init__(self):
        self.tabs = []
        self.active = 0
        self.width_ratio = _NORMAL_WIDTH
        self.resizing = False
        self.focused = False
        self.scroll_drag = None

    def __bool__(self):
        return bool(self.tabs)

    @property
    def current(self):
        return self.tabs[self.active]

    def find(self, path):
        return next((i for i, tab in enumerate(self.tabs) if tab.path == path), None)

    def open(self, preview):
        self.active = len(self.tabs)
        self.tabs.append(preview)

    def close(self, index):
        self.tabs.pop(index)
        self.active = max(
            0, min(self.active - (index < self.active), len(self.tabs) - 1)
        )
        if not self.tabs:
            self.focused = False
            self.scroll_drag = None

    def move(self, amount):
        self.active = max(0, min(self.active + amount, len(self.tabs) - 1))

    def toggle_width(self):
        self.width_ratio = _NORMAL_WIDTH if self.expanded else _EXPANDED_WIDTH

    @property
    def expanded(self):
        return self.width_ratio > _NORMAL_WIDTH

    def resize(self, column, width):
        self.width_ratio = min(1.0, max(0.0, (width - column) / width))

    def fitted_width(self, width):
        if width < 40:
            return width
        return min(width - 16, max(24, round(width * self.width_ratio)))
