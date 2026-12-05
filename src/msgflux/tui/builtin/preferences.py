"""Edit terminal display preferences."""

import asyncio

from msgflux.tui.config import save_subagent_display
from msgflux.tui.dialogs.choice_picker import ChoicePicker


def open_config(app, argument, _context):
    if argument:
        return "Usage: /config"
    choices = (
        ("Collapsed · show a summary per subagent", "collapsed"),
        ("Expanded · show subagent activity", "expanded"),
        ("Hidden · hide subagent activity", "hidden"),
    )

    async def select(mode):
        await asyncio.to_thread(save_subagent_display, app.mfx_config, mode)
        app.subagent_display = mode
        app.transcript.subagent_display = mode
        for card in app.transcript.subagents.values():
            card.expanded = None
        return f"Subagent display: {mode}."

    picker = ChoicePicker(
        "Config · Subagent display", choices, select, command="/config"
    )
    picker.index = next(
        index for index, (_, mode) in enumerate(choices) if mode == app.subagent_display
    )
    app.picker = picker
