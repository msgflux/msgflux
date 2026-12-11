"""Live activity and manual workspace navigation for the side panel."""

import asyncio
from dataclasses import replace
from functools import lru_cache, partial
from inspect import isawaitable
from itertools import groupby, islice, zip_longest
from pathlib import Path
from time import monotonic

from termflow.ansi import fg_color
from termflow.ansi.utils import truncate_ansi, visible_length, wrap_ansi
from termflow.tui.layout import truncate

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
from msgflux.tui.rendering.markdown import one_line, shorten_path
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
_WORKSPACE_MODES = ("All files", "Changed", "Explored")
_WORKSPACE_MODE_LABELS = dict(
    zip(_WORKSPACE_MODES, ("All", "Chg", "Expl"), strict=True)
)
_FILE_MODE_LABELS = {"Content": "File", "Diff": "Diff", "Activity": "Act"}
_EXECUTION_ROWS = 5
_RECENT_EXECUTIONS = 4
_EXECUTION_HISTORY = "history"
_EXPLORATION_LINGER = 1.0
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
        PanelArea(
            _WORKSPACE,
            "Workspace",
            "Work",
            "No workspace files.",
            directory_header=True,
        ),
        default_view=lambda _context: _workspace(app),
    )
    return _LIVE


def _directory(app):
    return DirectoryView(
        app.session,
        partial(app.open_directory_file, area=_WORKSPACE),
        light=app.directory.light,
        activity=app.directory.activity,
        follow=False,
    )


def _workspace(app):
    directory = _directory(app)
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
            width,
            accent,
            empty_activity_message="No files explored this turn.",
            show_shell_status=mode != "Explored",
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
        self.offsets = dict.fromkeys(_FILE_MODE_LABELS, 0)
        self.operations = {}
        self.tab = PanelTab(
            f"workspace-file:{path}",
            Path(path).name,
            self.render,
            self.refresh,
            select_option=self.select,
            area=_WORKSPACE,
            reset_scroll_on_option=False,
            move_menu_selection=self.move_mode,
        )

    def select(self, key):
        if key in self.operations:
            _inspect_operation(self.app, self.operations[key])
        elif key in self.modes and key != self.mode:
            self.app.close_panel_find()
            self.offsets[self.mode] = self.tab.scroll
            self.mode = key
            self.set_find()
            self.tab.scroll = self.offsets[key]

    @property
    def modes(self):
        modes = tuple(_FILE_MODE_LABELS)
        return modes if self.preview else modes[1:]

    def move_mode(self, amount):
        modes = self.modes
        self.select(modes[(modes.index(self.mode) + amount) % len(modes)])

    def set_find(self):
        preview = self.preview if self.mode == "Content" else None
        self.tab.find = preview.find if preview else None
        self.tab.next_match = preview.next_match if preview else None

    def render(self, width, accent):
        content = self.render_view(width, accent)
        return replace(
            content,
            menu_choices=tuple(
                PanelOption(name, name, short_label=_FILE_MODE_LABELS[name])
                for name in self.modes
            ),
            selected_choice=self.mode,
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


class _Execution:
    def __init__(self, app):
        self.app = app
        self.activity = app.directory.activity
        self.operations = {}
        self.history_open = False
        self.tab = PanelTab(
            "live-execution",
            "Execution",
            self.render,
            select_option=self.inspect,
            reset_scroll_on_option=False,
        )

    def running_cards(self):
        return (
            (key, card)
            for key, card in self.app.transcript.running_tools.items()
            if card.tool_name not in {"bash", "bash_tool"}
        )

    def preferred_height(self):
        count = (
            sum(1 for _ in self.running_cards())
            + sum(bool(names) for names in self.activity.shell_running.values())
            + min(_RECENT_EXECUTIONS, len(self.activity.execution_finished))
        )
        previous = len(self.activity.execution_finished) > _RECENT_EXECUTIONS
        if self.history_open and previous:
            return 9
        return min(_EXECUTION_ROWS, max(2, count + 1)) + int(previous)

    def render(self, width, accent):
        light = self.app.directory.light
        running = _colored("◌", accent, light=light)
        entries = []
        for key, card in self.running_cards():
            entries.append((key, card, f"{running} {one_line(card.name)}"))
        entries.extend(
            (
                key,
                self.app.transcript.running_tools.get(key),
                f"{running} {', '.join(names)}",
            )
            for key, names in self.activity.shell_running.items()
            if names
        )
        completed = reversed(self.activity.execution_finished.items())
        if not self.history_open:
            completed = islice(completed, _RECENT_EXECUTIONS)
        for key, (card, names) in completed:
            marker, color = _FINISHED_MARKERS.get(card.status, ("•", MUTED))
            label = one_line(", ".join(names))
            entries.append(
                (key, card, f"{_colored(marker, color, light=light)} {label}")
            )
        self.operations.clear()
        rows, actions = [], []
        previous = len(self.activity.execution_finished) - _RECENT_EXECUTIONS
        if previous > 0:
            arrow = "▾" if self.history_open else "▸"
            rows.append(
                truncate(
                    _colored(f"  {arrow} History · {previous}", MUTED, light=light),
                    width,
                )
            )
            actions.append(_EXECUTION_HISTORY)
        for index, (key, card, label) in enumerate(entries):
            action = str(index) if card is not None else None
            if action is not None:
                self.operations[action] = (key, card)
            lines = wrap_ansi(label, width, break_words=True)
            if len(lines) > 2:
                lines = (lines[0], truncate_ansi(lines[1], width - 1, suffix="") + "…")
            rows.extend(lines)
            actions.extend([action] * len(lines))
        return PanelContent(
            rows or ("No tools running.",),
            row_actions=tuple(actions),
        )

    def inspect(self, key):
        if key == _EXECUTION_HISTORY:
            self.history_open = not self.history_open
            self.tab.scroll = 0
            return
        if operation := self.operations.get(key):
            tool_key, card = operation
            open_tool_card(self.app, card, key=tool_key)


def _live(app):
    execution = _Execution(app)
    exploration = _Exploration(app)
    review = app.live_diff.review
    return PanelTab(
        _LIVE,
        "Live",
        lambda _width, _accent: PanelContent(()),
        area=_LIVE,
        sections=(
            PanelSection(
                tab=execution.tab,
                preferred_height=execution.preferred_height,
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
        self.directory = app.directory
        self.activity = self.directory.activity
        self.tab = PanelTab(
            "live-exploration",
            "Exploration",
            self.render,
            self.refresh,
            select_option=self.select,
        )
        self.run = self.activity.root_run
        self.visible = ()
        self.rendered = ()
        self.replace_after = 0.0

    def preferred_height(self):
        return None if self.activity.previews else 3

    def update(self):
        changed_run = self.run != self.activity.root_run
        if changed_run:
            self.run = self.activity.root_run
            self.visible = ()
            self.tab.scroll = 0
        previews = tuple(reversed(self.activity.previews))
        if len(previews) == len(self.visible) and all(
            current is previous for current, previous in zip(previews, self.visible)
        ):
            return changed_run
        now = monotonic()
        if (
            self.visible
            and now < self.replace_after
            and all(self.visible[-1] is not preview for preview in previews)
        ):
            return False
        self.visible = previews
        self.replace_after = now + _EXPLORATION_LINGER
        self.tab.scroll = 0
        return True

    async def refresh(self):
        return self.update()

    def select(self, key):
        action, _, index = key.partition(":")
        preview = self.rendered[int(index)]
        if action == "open":
            _inspect_workspace_file(self.app, self.directory, preview.path, diff=False)
        else:
            _inspect_operation(self.app, preview.operation)

    def render(self, width, accent):
        self.update()
        activity, directory = self.activity, self.directory
        self.rendered = self.visible
        if not self.rendered:
            shell = directory.shell_status(exploration=True)
            return PanelContent(_exploration_placeholder(activity, shell, width))
        rows, actions = [], []
        for index, preview in enumerate(self.rendered):
            if rows:
                rows.append("")
                actions.append(None)
            open_read = (
                directory.root is not None
                and preview.action == "Read"
                and preview.path != "."
            )
            heading = _exploration_heading(
                preview, width, directory.light, accent, open_read
            )
            rows.extend(heading)
            key = (
                f"open:{index}"
                if open_read
                else f"inspect:{index}"
                if preview.operation
                else None
            )
            actions.extend([key] * len(heading))
            body = _preview_rows(preview, width, directory.light)
            rows.extend(body)
            actions.extend([None] * len(body))
        mutation = activity.latest_mutation
        return PanelContent(
            tuple(rows),
            row_actions=tuple(actions),
            status=f"{mutation[0]} · {mutation[1]}" if mutation else "",
        )


def _inspect_operation(app, key):
    if card := app.transcript.running_tools.get(key) or app.transcript.recent_tools.get(
        key
    ):
        open_tool_card(app, card, key=key)


def _exploration_heading(preview, width, light, accent, open_read):
    action = _colored(
        preview.action, _PREVIEW_COLORS.get(preview.action, MUTED), light=light
    )
    path_in_block = any(
        code is not None and code.number is not None and code.path == preview.path
        for code in preview.code
    )
    heading = action if path_in_block else f"{action} · {one_line(preview.path)}"
    if open_read:
        label = _colored("↗ Open file", accent, light=light)
        inline = f"{heading}  {label}"
        if visible_length(inline) <= width:
            return (inline,)
        prefix = f"{action} · "
        if width > visible_length(prefix):
            heading = prefix + shorten_path(
                one_line(preview.path), width - visible_length(prefix)
            )
        else:
            heading = truncate(heading, width)
        return (heading, truncate(label, width))
    return wrap_ansi(heading, width, break_words=True)


def _exploration_placeholder(activity, shell_status, width):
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
        live.review,
        lambda: _FOLLOW if selected is None else selected,
        follow_key=_FOLLOW,
    )
    tab = navigation.bind(
        PanelTab(
            "live-changes", "Changes", render, select_option=select, on_scroll=pause
        )
    )
    live.section = tab
    return tab
