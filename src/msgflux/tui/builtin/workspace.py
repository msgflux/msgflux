"""Live activity and manual workspace navigation for the side panel."""

import asyncio
from dataclasses import replace
from functools import lru_cache, partial
from inspect import isawaitable
from itertools import groupby, zip_longest
from pathlib import Path

from termflow.ansi import fg_color
from termflow.ansi.utils import wrap_ansi

from msgflux.tui.builtin.directory import DirectoryView
from msgflux.tui.builtin.file_panel import highlight_source_lines, source_language
from msgflux.tui.builtin.review import DiffNavigation, open_tool_card
from msgflux.tui.panels import (
    PanelArea,
    PanelContent,
    PanelOption,
    PanelSection,
    PanelTab,
)
from msgflux.tui.rendering.markdown import one_line
from msgflux.tui.rendering.palette import (
    ERROR,
    MUTED,
    READ,
    SEARCH,
    SUCCESS,
    semantic_color,
)

_LIVE = "live"
_WORKSPACE = "workspace"
_FOLLOW = "follow-latest"
_TREE = "toggle-tree"
_WORKSPACE_MODES = ("All files", "Changed", "Explored")
_WORKSPACE_MODE_LABELS = dict(
    zip(_WORKSPACE_MODES, ("All", "Chg", "Expl"), strict=True)
)
_EXECUTION_ROWS = 5
_PREVIEW_COLORS = {"Read": READ, "Searched": SEARCH}
_FINISHED_MARKERS = {"Done": ("✓", SUCCESS), "Failed": ("\u00d7", ERROR)}


def _colored(text, color, *, light):
    return f"{fg_color(semantic_color(color, light=light))}{one_line(text)}\x1b[39m"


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
    selections = dict.fromkeys(modes)
    choices = tuple(
        PanelOption(f"mode:{name}", name, short_label=_WORKSPACE_MODE_LABELS[name])
        for name in modes
    )
    pane = directory.tab
    directory.show_all = mode == "All files"
    directory.collapsed = collapsed[mode]

    def select(key):
        nonlocal mode
        action, _, path = key.partition(":")
        if action == "mode" and path in modes and path != mode:
            offsets[mode] = pane.option_scroll
            selections[mode] = directory.selected_path
            mode = path
            directory.show_all = mode == "All files"
            directory.collapsed = collapsed[mode]
            directory.selected_path = selections[mode]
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
            content,
            menu_action=None,
            menu_choices=choices,
            selected_choice=f"mode:{mode}",
        )

    def move_menu(direction):
        select(f"mode:{modes[(modes.index(mode) + direction) % len(modes)]}")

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
    pane.move_menu_selection = move_menu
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
    exploration = _Exploration(app)
    review = app.live_diff.review

    def running_cards():
        return (
            (key, card)
            for key, card in app.transcript.running_tools.items()
            if card.show_pending and card.tool_name not in {"bash", "bash_tool"}
        )

    def execution_height():
        activity.expire_shell()
        count = (
            sum(1 for _ in running_cards())
            + sum(bool(names) for names in activity.shell_running.values())
            + len(activity.shell_finished)
        )
        return min(_EXECUTION_ROWS, max(2, count + 1))

    def execution(_width, accent):
        light = app.directory.light
        running = _colored("◌", accent, light=light)
        entries = []
        for key, card in running_cards():
            entries.append((key, f"{running} {one_line(card.name)}"))
        activity.expire_shell()
        entries.extend(
            (key, f"{running} {', '.join(names)}")
            for key, names in activity.shell_running.items()
            if names
        )
        for _, key, names in reversed(activity.shell_finished):
            card = app.transcript.recent_tools.get(key)
            marker, color = _FINISHED_MARKERS.get(
                card.status if card else None, ("•", MUTED)
            )
            entries.append(
                (key, f"{_colored(marker, color, light=light)} {', '.join(names)}")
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
                preferred_height=execution_height,
            ),
            PanelSection(
                tab=exploration.tab,
                minimum=5,
                preferred_height=exploration.preferred_height,
            ),
            PanelSection(
                tab=_changes(app),
                minimum=5,
                preferred_height=lambda: (
                    None if review.has_changes or review.error else 4
                ),
            ),
        ),
    )


class _Exploration:
    def __init__(self, app):
        self.app = app
        self.directory = _directory(app, follow=True)
        self.activity = self.directory.activity
        self.tab = self.directory.tab
        self.tab.key = "live-exploration"
        self.tab.title = "Exploration"
        self.tab.render = self.render
        self.tab.select_option = self.select
        self.tab.on_scroll = self.pause
        self.tab.find = None
        self.expanded = False
        self.previous_path = None
        self.previous_preview = None
        self.previous_run = self.activity.root_run
        self.history_open = False
        self.pinned = None
        self.preview_collapsed = False

    def preferred_height(self):
        activity = self.activity
        current_selection = self.previous_run == activity.root_run and (
            self.pinned or self.history_open
        )
        if (
            activity.preview
            or current_selection
            or (self.expanded and (activity.paths or activity.pending))
        ):
            return None
        return 3

    def pause(self):
        if self.directory.follow:
            self.directory.follow = False
            self.directory.selected_path = self.previous_path
            self.pinned = self.previous_preview

    def follow(self):
        self.directory.follow = True
        self.directory.selected_path = None
        self.pinned = None
        self.preview_collapsed = False
        self.tab.scroll = self.tab.option_scroll = 0
        self.tab.reveal_option = True

    def select(self, key):
        if key == _TREE:
            self.expanded = not self.expanded
        elif key == "previews":
            self.history_open = not self.history_open
        elif key == "inspect":
            _inspect_operation(
                self.app, getattr(self.previous_preview, "operation", None)
            )
        elif key == "open-read":
            if self.can_open_read(self.previous_preview):
                _inspect_workspace_file(
                    self.app, self.directory, self.previous_preview.path, diff=False
                )
        elif key == _FOLLOW:
            self.follow()
        elif key.startswith("preview:"):
            self.select_preview(key)
        else:
            self.directory.select(key)

    def select_preview(self, key):
        chosen = next(
            (item for item in self.activity.previews if key == f"preview:{id(item)}"),
            None,
        )
        if chosen is None:
            return
        self.pause()
        self.preview_collapsed = chosen is self.pinned and not self.preview_collapsed
        self.pinned = chosen
        self.directory.selected_path = chosen.path
        self.tab.scroll = 0

    def observe_activity(self):
        activity = self.activity
        if self.previous_run != activity.root_run:
            self.previous_run = activity.root_run
            self.history_open = False
            self.follow()
        if self.directory.follow and activity.latest != self.previous_path:
            self.directory.reveal_activity(self.previous_path)
            self.previous_path = activity.latest
        preview = activity.preview if self.directory.follow else self.pinned
        if preview is not self.previous_preview:
            self.previous_preview = preview
            self.tab.scroll = 0
        return preview

    def can_open_read(self, preview):
        return (
            self.directory.root is not None
            and preview is not None
            and preview.action == "Read"
            and preview.path != "."
        )

    def render(self, width, accent):
        activity, directory = self.activity, self.directory
        preview = self.observe_activity()
        content = directory.render(width, accent) if self.expanded else PanelContent(())
        paths = set(activity.paths)
        paths.update(
            path for entries in activity.pending.values() for path, _ in entries
        )
        paths.discard(".")
        shell_status = directory.shell_status(exploration=True)
        rows, actions = _exploration_rows(
            activity,
            preview,
            self.preview_collapsed,
            shell_status,
            width,
            directory.light,
            open_read=self.can_open_read(preview),
        )
        tree = PanelOption(
            _TREE, f"{'▾' if self.expanded else '▸'} {len(paths)} explored"
        )
        menu = tree if directory.follow else PanelOption(_FOLLOW, "Follow latest")
        options = () if directory.follow else (tree,)
        return replace(
            content,
            rows=rows,
            row_actions=actions,
            options=(
                *options,
                *_preview_options(activity.previews, self.history_open),
                *content.options,
            ),
            status=_exploration_status(preview, activity.latest_mutation),
            menu_title="" if directory.follow else "Paused",
            menu_action=menu,
            fill_options=False,
        )


def _inspect_operation(app, key):
    if card := app.transcript.running_tools.get(key) or app.transcript.recent_tools.get(
        key
    ):
        open_tool_card(app, card, key=key)


def _exploration_status(preview, mutation):
    return f"{mutation[0]} · {mutation[1]}" if preview and mutation else ""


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


def _exploration_rows(
    activity, preview, collapsed, shell_status, width, light, *, open_read
):
    if preview:
        action = _colored(
            preview.action, _PREVIEW_COLORS.get(preview.action, MUTED), light=light
        )
        heading = wrap_ansi(
            f"{action} · {one_line(preview.path)}", width, break_words=True
        )
        actions = ("inspect" if preview.operation else None,) * len(heading)
        link = ()
        if open_read:
            link = tuple(wrap_ansi("↗ Open in Workspace", width, break_words=True))
            actions += ("open-read",) * len(link)
        lines = (
            ("Preview collapsed",)
            if collapsed
            else _preview_rows(preview, width, light)
        )
        return (*heading, *link, *lines), actions
    if activity.latest_mutation:
        action, path = activity.latest_mutation
        lines = (f"{action} · {path}", *shell_status)
    elif activity.latest not in {None, "."}:
        lines = (f"Latest · {activity.latest}", *shell_status)
    elif activity.pending:
        lines = ("Workspace activity in progress…", *shell_status)
    else:
        lines = shell_status or ("No workspace activity this turn.",)
    rows = tuple(
        row
        for line in lines
        for row in wrap_ansi(one_line(line), width, break_words=True)
    )
    return rows, ()


@lru_cache(maxsize=32)
def _preview_rows(preview, width, light):
    rows = []
    for lines in _preview_blocks(zip_longest(preview.lines, preview.code)):
        first = lines[0][1]
        if first is None:
            rendered = (one_line(line) for line, _ in lines)
        else:
            if first.number is not None:
                if rows and rows[-1]:
                    rows.append("")
                last = lines[-1][1].number
                location = f"L{first.number}"
                if first.number != last:
                    location += f"-{last}"
                heading = _colored(f"{first.path}  {location}", SEARCH, light=light)
                rows.extend(wrap_ansi(heading, width, break_words=True))
            rendered = highlight_source_lines(
                [line[len(code.prefix) :] for line, code in lines],
                source_language(first.path),
                light=light,
            )
        for line in rendered:
            rows.extend(wrap_ansi(line, width, break_words=True) or ("",))
    if preview.action == "Read" and len(rows) > 6:
        rows[5:] = ["…"]
    return tuple(rows)


def _preview_blocks(pairs):
    for path, group in groupby(
        pairs, key=lambda pair: pair[1].path if pair[1] else None
    ):
        if path is None:
            yield tuple(group)
            continue
        block = []
        previous = None
        for line, code in group:
            if block and previous is not None and code.number != previous + 1:
                yield tuple(block)
                block = []
            block.append((line, code))
            previous = code.number
        yield tuple(block)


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
        return navigation.hint(content)

    def pause():
        nonlocal selected
        if selected is None:
            selected = previous_path

    navigation = DiffNavigation(
        live.review, lambda: previous_path if selected is None else selected
    )
    tab = navigation.bind(
        PanelTab(
            "live-changes", "Changes", render, select_option=select, on_scroll=pause
        )
    )
    live.section = tab
    return tab
