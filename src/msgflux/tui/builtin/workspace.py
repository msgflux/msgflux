"""Live activity and manual workspace navigation for the side panel."""

from dataclasses import replace
from functools import partial

from termflow.ansi.utils import wrap_ansi

from msgflux.tui.builtin.directory import DirectoryView
from msgflux.tui.panels import (
    PanelArea,
    PanelContent,
    PanelOption,
    PanelSection,
    PanelTab,
)
from msgflux.tui.rendering.markdown import one_line

_LIVE = "live"
_WORKSPACE = "workspace"
_FOLLOW = "follow-latest"
_TREE = "toggle-tree"


def setup(mfx, app):
    mfx.register_panel_area(
        PanelArea(_LIVE, "Live", "Live", "No live activity."),
        default_view=lambda _context: _live(app),
    )
    mfx.register_panel_area(
        PanelArea(_WORKSPACE, "Workspace", "Work", "No workspace files."),
        default_view=lambda _context: _workspace(app),
    )


def _directory(app, *, follow):
    return DirectoryView(
        app.session,
        partial(app.open_directory_file, area=_WORKSPACE),
        light=app.directory.light,
        activity=app.directory.activity,
        follow=follow,
    )


def _workspace(app):
    directory = _directory(app, follow=False)
    directory.show_all = directory.root is not None
    directory.tab.key = "workspace-tree"
    directory.tab.title = "Directory"
    directory.tab.area = _WORKSPACE
    return directory.tab


def _live(app):
    def execution(width, _accent):
        cards = app.transcript.running_tools.values()
        rows = tuple(
            row
            for card in cards
            if card.show_pending
            for row in wrap_ansi(
                f"◌ {one_line(card.title[:1024])}", width, break_words=True
            )
        )
        return PanelContent(rows or ("No tools running.",))

    return PanelTab(
        _LIVE,
        "Live",
        lambda _width, _accent: PanelContent(()),
        area=_LIVE,
        sections=(
            PanelSection(
                tab=PanelTab("live-execution", "Execution", execution), preferred=5
            ),
            PanelSection(tab=_exploration(app), minimum=5),
            PanelSection(tab=_changes(app), minimum=5),
        ),
    )


def _exploration(app):
    directory = _directory(app, follow=True)
    activity = directory.activity
    expanded = False
    previous_path = None
    previous_read = None

    def select(key):
        nonlocal expanded
        if key == _TREE:
            expanded = not expanded
            return
        directory.select(key)

    def render(width, accent):
        nonlocal previous_path, previous_read
        if activity.latest != previous_path:
            directory.reveal_activity(previous_path)
            previous_path = activity.latest
        if activity.latest_read is not previous_read:
            previous_read = activity.latest_read
            tab.scroll = 0
        content = directory.render(width, accent) if expanded else PanelContent(())
        count = sum(path != "." for path in activity.paths)
        if activity.latest_read:
            path, lines = activity.latest_read
            rows = tuple(
                row
                for line in (f"Read · {path}", *lines)
                for row in wrap_ansi(one_line(line), width, break_words=True)
            )
        else:
            rows = (
                (f"Latest · {one_line(activity.latest)}",)
                if activity.latest is not None
                else ("No workspace activity this turn.",)
            )
        return replace(
            content,
            rows=rows,
            menu_title="",
            menu_action=PanelOption(
                _TREE, f"{'▾' if expanded else '▸'} {count} explored"
            ),
            fill_options=False,
        )

    tab = directory.tab
    tab.key = "live-exploration"
    tab.title = "Exploration"
    tab.render = render
    tab.select_option = select
    tab.find = None
    return tab


def _changes(app):
    live = app.live_diff
    selected = None
    previous_path = None

    def select(key):
        nonlocal selected
        selected = None if key == _FOLLOW else key
        tab.reveal_option = True

    def render(width, accent):
        nonlocal previous_path
        path = live.latest_path if selected is None else selected
        if path is None:
            if live.review.workspace:
                path = live.review.workspace[0].path
            elif app.transcript.changes:
                path = next(reversed(app.transcript.changes.values())).path
        if path != previous_path:
            previous_path = path
            tab.scroll = 0
            tab.reveal_option = True
        content = live.review.render(width, accent, selected=path or "")
        if selected is not None:
            content = replace(
                content, menu_action=PanelOption(_FOLLOW, "Follow latest")
            )
        return content

    tab = PanelTab("live-changes", "Changes", render, select_option=select)
    live.section = tab
    return tab
