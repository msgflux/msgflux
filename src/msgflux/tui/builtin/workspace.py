"""Live activity and manual workspace navigation for the side panel."""

import asyncio
from dataclasses import replace
from functools import lru_cache, partial
from inspect import isawaitable
from itertools import groupby, zip_longest
from pathlib import Path

from termflow.ansi.utils import wrap_ansi

from msgflux.tui.builtin.directory import DirectoryView
from msgflux.tui.builtin.file_panel import highlight_source_lines, source_language
from msgflux.tui.builtin.review import open_tool_card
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
_WORKSPACE_MODES = ("All files", "Changed", "Explored")


def setup(mfx, app):
    mfx.register_panel_area(
        PanelArea(_LIVE, "Live", "Live", "No live activity."),
        default_view=lambda _context: _live(app),
    )
    mfx.register_panel_area(
        PanelArea(_WORKSPACE, "Workspace", "Work", "No workspace files."),
        default_view=lambda _context: _workspace(app),
    )
    return _LIVE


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
    review = app.live_diff.review
    modes = _WORKSPACE_MODES if directory.root is not None else _WORKSPACE_MODES[1:]
    mode = modes[0] if directory.root is not None else "Explored"
    collapsed = {name: set() for name in modes}
    offsets = dict.fromkeys(modes, 0)
    pane = directory.tab
    directory.show_all = mode == "All files"
    directory.collapsed = collapsed[mode]

    def select(key):
        nonlocal mode
        action, _, path = key.partition(":")
        if action == "mode":
            offsets[mode] = pane.option_scroll
            mode = modes[(modes.index(mode) + 1) % len(modes)]
            directory.show_all = mode == "All files"
            directory.collapsed = collapsed[mode]
            pane.option_scroll = offsets[mode]
        elif action == "file":
            directory.selected_path = path
            _inspect_workspace_file(app, directory, path, diff=mode == "Changed")
        else:
            directory.select(key)

    def render(width, accent):
        content = directory.render(
            width, accent, empty_activity_message="No files explored this turn."
        )
        if mode == "Changed":
            options = tuple(
                option
                for option in directory.path_rows(
                    change.path for change in review.changes()
                )
                if directory.query in option.key.partition(":")[2].casefold()
            )
            content = replace(
                content,
                rows=() if options else ("No changed files to show.",),
                options=options,
                selected_option=f"file:{directory.selected_path}",
            )
        return replace(
            content, menu_title=mode, menu_action=PanelOption("mode:", "Switch view")
        )

    async def refresh():
        if mode == "Changed":
            return await review.refresh()
        return await directory.refresh()

    pane.key = "workspace-tree"
    pane.title = "Directory"
    pane.area = _WORKSPACE
    pane.render = render
    pane.refresh = refresh
    pane.select_option = select
    return pane


def _inspect_workspace_file(app, directory, path, *, diff):
    if app.submission is None:
        inspector = _WorkspaceFile(app, directory, path, diff=diff)
        app.submission = asyncio.create_task(
            app.run_action(app.open_panel, inspector.open, inspector.uri)
        )


class _WorkspaceFile:
    def __init__(self, app, directory, path, *, diff):
        self.app = app
        self.review = app.live_diff.review
        self.activity = directory.activity
        self.path = path
        self.uri = (directory.root / path).as_uri() if directory.root else path
        self.local = directory.root is not None
        self.mode = "Diff" if diff else ("Content" if self.local else "Activity")
        self.preview = None
        self.offsets = dict.fromkeys(("Content", "Diff", "Activity"), 0)
        self.operations = {}
        self.tab = PanelTab(
            f"workspace-file:{path}",
            Path(path).name,
            self.render,
            self.refresh,
            select_option=self.select,
            area=_WORKSPACE,
            reset_scroll_on_option=False,
        )

    def select(self, key):
        if key == "directory":
            self.app.close_panel_find()
            self.app.panel.show_default()
        elif key in self.operations:
            _inspect_operation(self.app, self.operations[key])
        elif key != self.mode:
            self.app.close_panel_find()
            self.offsets[self.mode] = self.tab.scroll
            self.mode = key
            self.set_find()
            self.tab.scroll = self.offsets[key]

    def set_find(self):
        preview = self.preview if self.mode == "Content" else None
        self.tab.find = preview.find if preview else None
        self.tab.next_match = preview.next_match if preview else None

    def render(self, width, accent):
        content = self.render_view(width, accent)
        modes = (
            ("Content", "Diff", "Activity") if self.preview else ("Diff", "Activity")
        )
        return replace(
            content,
            options=tuple(PanelOption(name, name) for name in modes),
            selected_option=self.mode,
            menu_action=PanelOption("directory", "Directory"),
        )

    def render_view(self, width, accent):
        if self.mode == "Diff":
            return self.review.render_file(self.path, width, accent)
        if self.mode == "Content" and self.preview:
            return self.preview.render(width, accent)
        actions = self.activity.paths.get(self.path, {})
        counts = tuple(f"{action} · {count}" for action, count in actions.items())
        operations = tuple(self.activity.operations_for(self.path))
        self.operations = {
            f"operation:{index}": key for index, (key, _) in enumerate(operations)
        }
        rows = (*counts, *(f"\u203a {action}" for _, action in operations))
        return PanelContent(
            rows or ("No activity this turn.",),
            heading=self.path,
            row_actions=(None,) * len(counts) + tuple(self.operations),
        )

    async def refresh(self):
        if self.mode == "Diff":
            return await self.review.refresh()
        if self.mode == "Content" and self.preview and self.preview.refresh:
            return await self.preview.refresh()
        return False

    async def open(self, uri, context):
        if self.local and (opener := self.app.panel_opener(uri)):
            try:
                result = opener(
                    uri,
                    context,
                    highlights=tuple(self.activity.line_ranges.get(self.path, ())),
                )
                self.preview = await result if isawaitable(result) else result
            except (OSError, ValueError):
                if self.mode == "Content":
                    self.mode = "Activity"
        self.set_find()
        if self.mode == "Content" and self.preview:
            self.tab.jump = self.preview.jump
        return self.tab


def _live(app):
    activity = app.directory.activity
    operations = {}

    def execution(_width, _accent):
        entries = []
        for key, card in app.transcript.running_tools.items():
            if card.show_pending and card.tool_name not in {"bash", "bash_tool"}:
                entries.append((key, f"◌ {one_line(card.name)}"))
        activity.expire_shell()
        entries.extend(
            (key, f"◌ {', '.join(names)}")
            for key, names in activity.shell_running.items()
            if names
        )
        entries.extend(
            (key, f"• {', '.join(names)}")
            for _, key, names in reversed(activity.shell_finished)
        )
        operations.clear()
        operations.update((str(i), key) for i, (key, _) in enumerate(entries))
        return PanelContent(
            [label for _, label in entries] or ("No tools running.",),
            row_actions=tuple(operations),
        )

    def inspect(key):
        if operation := operations.get(key):
            _inspect_operation(app, operation)

    async def refresh_execution():
        return activity.expire_shell()

    return PanelTab(
        _LIVE,
        "Live",
        lambda _width, _accent: PanelContent(()),
        area=_LIVE,
        sections=(
            PanelSection(
                tab=PanelTab(
                    "live-execution",
                    "Execution",
                    execution,
                    refresh_execution,
                    select_option=inspect,
                    reset_scroll_on_option=False,
                ),
                preferred=5,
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
    previous_preview = None
    previous_run = activity.root_run
    history_open = False
    pinned = None
    preview_collapsed = False

    def select(key):
        nonlocal expanded, history_open, pinned, preview_collapsed
        if key == _TREE:
            expanded = not expanded
            return
        if key == "previews":
            history_open = not history_open
            return
        if key == "inspect":
            _inspect_operation(
                app, getattr(pinned or activity.preview, "operation", None)
            )
            return
        if key.startswith("preview:"):
            chosen = next(
                (item for item in activity.previews if key == f"preview:{id(item)}"),
                None,
            )
            visible = pinned or activity.preview
            preview_collapsed = chosen is visible and not preview_collapsed
            pinned = None if chosen is activity.preview else chosen
            return
        directory.select(key)

    def render(width, accent):
        nonlocal previous_path, previous_preview, previous_run, pinned
        nonlocal history_open, preview_collapsed
        if previous_run != activity.root_run:
            previous_run = activity.root_run
            history_open = preview_collapsed = False
            pinned = None
        if activity.latest != previous_path:
            directory.reveal_activity(previous_path)
            previous_path = activity.latest
        pinned = pinned if pinned in activity.previews else None
        preview = pinned or activity.preview
        if preview is not previous_preview:
            previous_preview = preview
            tab.scroll = 0
        content = directory.render(width, accent) if expanded else PanelContent(())
        paths = set(activity.paths)
        paths.update(
            path for entries in activity.pending.values() for path, _ in entries
        )
        paths.discard(".")
        shell_status = directory.shell_status(exploration=True)
        rows = _exploration_rows(
            activity, preview, preview_collapsed, shell_status, width, directory.light
        )
        return replace(
            content,
            rows=rows,
            row_actions=_exploration_actions(preview),
            options=(
                *_preview_options(activity.previews, history_open),
                *content.options,
            ),
            status=_exploration_status(preview, activity.latest_mutation, shell_status),
            menu_title="",
            menu_action=PanelOption(
                _TREE, f"{'▾' if expanded else '▸'} {len(paths)} explored"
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


def _inspect_operation(app, key):
    if card := app.transcript.running_tools.get(key) or app.transcript.recent_tools.get(
        key
    ):
        open_tool_card(app, card, key=key)


def _exploration_actions(preview):
    return ("inspect",) if preview and preview.operation else ()


def _exploration_status(preview, mutation, shell_status):
    if not preview:
        return ""
    extra = (f"{mutation[0]} · {mutation[1]}",) if mutation else ()
    return " · ".join((*extra, *shell_status))


def _preview_options(previews, expanded):
    if not previews:
        return
    arrow = "▾" if expanded else "▸"
    yield PanelOption("previews", f"{arrow} Previews · {len(previews)}")
    if expanded:
        for preview in reversed(previews):
            yield PanelOption(
                f"preview:{id(preview)}", f"{preview.action} · {preview.path}"
            )


def _exploration_rows(activity, preview, collapsed, shell_status, width, light):
    if preview:
        heading = wrap_ansi(
            one_line(f"{preview.action} · {preview.path}"), width, break_words=True
        )
        lines = (
            ("Preview collapsed",)
            if collapsed
            else _preview_rows(preview, width, light)
        )
        return (*heading, *lines)
    if activity.latest_mutation:
        action, path = activity.latest_mutation
        lines = (f"{action} · {path}", *shell_status)
    elif activity.latest not in {None, "."}:
        lines = (f"Latest · {activity.latest}", *shell_status)
    elif activity.pending:
        lines = ("Workspace activity in progress…", *shell_status)
    else:
        lines = shell_status or ("No workspace activity this turn.",)
    return tuple(
        row
        for line in lines
        for row in wrap_ansi(one_line(line), width, break_words=True)
    )


@lru_cache(maxsize=32)
def _preview_rows(preview, width, light):
    rows = []
    pairs = zip_longest(preview.lines, preview.code)
    for path, group in groupby(
        pairs, key=lambda pair: pair[1].path if pair[1] else None
    ):
        lines = tuple(group)
        if path is None:
            rendered = (one_line(line) for line, _ in lines)
        else:
            highlighted = highlight_source_lines(
                [line[len(code.prefix) :] for line, code in lines],
                source_language(path),
                light=light,
            )
            rendered = (
                one_line(code.prefix) + styled
                for (_, code), styled in zip(lines, highlighted)
            )
        for line in rendered:
            rows.extend(wrap_ansi(line, width, break_words=True) or ("",))
    return tuple(rows)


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
