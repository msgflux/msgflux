"""Edit terminal display preferences."""

import asyncio

from msgflux.tui.config import save_auto_open_live, save_subagent_display
from msgflux.tui.dialogs.choice_picker import ChoicePicker


def open_config(app, argument, _context):
    if argument:
        return "Usage: /config"
    choices = (
        ("Collapsed · show a summary per subagent", "collapsed"),
        ("Expanded · show subagent activity", "expanded"),
        ("Hidden · hide subagent activity", "hidden"),
        (
            "Auto-open Live · On (turn off)"
            if app.auto_open_live
            else "Auto-open Live · Off (turn on)",
            not app.auto_open_live,
        ),
    )

    async def select(mode):
        if isinstance(mode, bool):
            await asyncio.to_thread(save_auto_open_live, app.mfx_config, enabled=mode)
            app.auto_open_live = mode
            app.live_diff.clear_pending()
            return f"Auto-open Live {'enabled' if mode else 'disabled'}."
        await asyncio.to_thread(save_subagent_display, app.mfx_config, mode)
        app.subagent_display = mode
        app.transcript.subagent_display = mode
        for card in app.transcript.subagents.values():
            card.expanded = None
        return f"Subagent display: {mode}."

    picker = ChoicePicker("Config · Display", choices, select, command="/config")
    picker.index = next(
        index for index, (_, mode) in enumerate(choices) if mode == app.subagent_display
    )
    app.picker = picker
