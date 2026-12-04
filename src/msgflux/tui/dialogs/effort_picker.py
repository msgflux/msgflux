"""Selectable reasoning levels and their relative positions on the scale."""

from msgflux.tui.dialogs.choice_picker import ChoicePicker

_EFFORT_SCALE = ("minimal", "low", "medium", "high", "xhigh", "max", "ultra")


class EffortPicker(ChoicePicker):
    def __init__(self, status, options, handler):
        self.current = status.current
        self.pending = status.pending
        self.bar_width = len(_EFFORT_SCALE)
        known_ranks = {level: rank for rank, level in enumerate(_EFFORT_SCALE, start=1)}
        self.ranks = {
            level: known_ranks.get(level, (index + 1) * self.bar_width // len(options))
            for index, level in enumerate(options)
        }
        title = "Reasoning effort"
        if self.current not in options:
            title += f" · {self.current or 'provider default'}"
        if self.pending is not None and self.pending not in options:
            title += f" · {self.pending} pending"
        super().__init__(
            title,
            [(level, level) for level in options],
            handler,
            command="/effort",
        )
        selected = self.pending or self.current
        if selected in options:
            self.index = options.index(selected)
