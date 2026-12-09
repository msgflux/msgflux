"""Time-sliced row rendering with a small cache for terminal resizing."""

from collections import OrderedDict
from time import monotonic

_SLICE_SECONDS = 0.006


class ProgressiveRows:
    def __init__(self, render, *, clock=None):
        self.render = render
        self.clock = clock or monotonic
        self.frames = OrderedDict()

    def rows(self, width):
        if width not in self.frames:
            if len(self.frames) == 2:
                self.frames.popitem(last=False)
            self.frames[width] = ([], iter(self.render(width)))
        self.frames.move_to_end(width)
        rows, pending = self.frames[width]
        if pending is None:
            return rows, False

        deadline = self.clock() + _SLICE_SECONDS
        for row in pending:
            rows.append(row)
            if self.clock() >= deadline:
                return rows, True
        self.frames[width] = rows, None
        return rows, False
