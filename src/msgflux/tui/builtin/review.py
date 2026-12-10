"""Side-panel views for Git changes, applied edits, and tool output."""

import asyncio
from dataclasses import replace
from functools import lru_cache, partial
from subprocess import SubprocessError
from time import monotonic

from prompt_toolkit.utils import get_cwidth
from termflow.ansi import fg_color
from termflow.ansi.utils import wrap_ansi

from msgflux.tui.builtin.tool_formatters import full_result_text
from msgflux.tui.builtin.workspace_diff import read_workspace_diff
from msgflux.tui.panels import PanelContent, PanelOption, PanelTab
from msgflux.tui.rendering.approval_diff import approval_diff_rows
from msgflux.tui.rendering.markdown import one_line, safe
from msgflux.tui.rendering.palette import DIFF_ADD, DIFF_REMOVE
from msgflux.tui.rendering.progressive import ProgressiveRows

_REFRESH_SECONDS = 3
_ALL_FILES = "\0all-files"


def _stats(changes):
    added = sum(change.added for change in changes)
    removed = sum(change.removed for change in changes)
    return f"{fg_color(DIFF_ADD)}+{added} {fg_color(DIFF_REMOVE)}-{removed}\x1b[0m"


class DiffReview:
    def __init__(self, transcript, cwd):
        self.transcript = transcript
        self.cwd = cwd
        self.workspace = None
        self.last_check = None
        self.selected = _ALL_FILES
        self.error = False
        self.lock = asyncio.Lock()

    async def refresh(self, *, force=False):
        if self.cwd is None:
            return False
        async with self.lock:
            return await self._refresh(force)

    async def _refresh(self, force):
        now = monotonic()
        if (
            not force
            and self.last_check is not None
            and now - self.last_check < _REFRESH_SECONDS
        ):
            return False
        self.last_check = now
        try:
            workspace = await asyncio.to_thread(read_workspace_diff, self.cwd)
        except (OSError, SubprocessError):
            changed = not self.error
            self.error = True
            return changed
        changed = self.error or workspace != self.workspace
        self.workspace = workspace
        self.error = False
        return changed

    def select(self, key):
        self.selected = key

    def render(self, width, accent, *, selected=None):
        return _review_content(
            self.changes(),
            self.selected if selected is None else selected,
            self.error,
            width,
            accent,
        )

    def changes(self):
        return (
            self.workspace
            if self.workspace is not None
            else tuple(self.transcript.changes.values())
        )

    @property
    def has_changes(self):
        return bool(
            self.workspace if self.workspace is not None else self.transcript.changes
        )

    def render_file(self, path, width, accent):
        changes = tuple(change for change in self.changes() if change.path == path)
        if not changes:
            return PanelContent(("No diff for this file.",), heading=path)
        content = _review_content(changes, path, self.error, width, accent)
        return replace(content, options=(), menu_title="", selected_option=None)


class LiveDiff:
    def __init__(self, session, transcript):
        self.key = f"diff-review:{session.thread.thread_id}:"
        self.review = DiffReview(
            transcript, session.thread.cwd if session.local else None
        )
        self.pending_path = None
        self.latest_path = None
        self.section = None
        self.check_git = False

    def open(self, panel):
        panel.open(_review_tab(self.key, self.review))

    def clear_pending(self):
        self.pending_path = None
        self.check_git = False

    def observe(self, event):
        if event.type in {"run.end", "run.error", "run.paused", "run.interrupted"}:
            self.check_git = True
        if event.type == "tool.end" and (change := event.data.get("workspace_change")):
            if isinstance(change, dict) and isinstance(path := change.get("path"), str):
                self.pending_path = path.lstrip("/")
                self.latest_path = self.pending_path
                self.check_git = True

    async def poll(self, app):
        tab = next((tab for tab in app.panel.tabs if tab.key == self.key), None)
        visible = bool(
            app.panel
            and (
                app.panel.current is tab
                or any(
                    section.tab is self.section
                    for section in app.panel.current.sections
                )
            )
        )
        detect = app.ready and (app.auto_open_live or visible)
        force = detect and self.check_git
        watch = detect and (
            force
            or visible
            or app.transcript.active_run_id
            or self.review.last_check is None
        )
        if watch or (tab is not None and app.panel):
            old = self.review.workspace
            if force:
                self.check_git = False
            changed = await self.review.refresh(force=force)
            if app.live_diff is not self or not app.ready:
                return
            if changed and (visible or tab is not None):
                app.dirty = True
            if watch and old is not None and self.review.workspace:
                previous = {change.path: change for change in old}
                updated = [
                    change.path
                    for change in self.review.workspace
                    if change != previous.get(change.path)
                ]
                if updated and self.pending_path not in updated:
                    self.pending_path = updated[-1]
                    self.latest_path = self.pending_path
        if detect and app.ready and not self.check_git:
            self._show_pending(app)

    def _show_pending(self, app):
        if (
            not self.pending_path
            or app.picker is not None
            or app.login_dialog is not None
        ):
            return
        if app.panel:
            tab = app.panel.current
            if tab.key != self.key:
                return
        else:
            app.maybe_open_live()
            self.pending_path = None
            return
        if self.review.selected != self.pending_path:
            self.review.select(self.pending_path)
            tab.scroll = 0
            tab.reveal_option = True
        self.pending_path = None
        app.dirty = True


class DiffNavigation:
    def __init__(self, review, selection, *, follow_key=None):
        self.review = review
        self.selection = selection
        self.follow_key = follow_key
        self.active = False

    def bind(self, tab):
        self.tab = tab
        tab.handle_key = self.handle_key
        return tab

    def handle_key(self, key):
        if key == "escape" and self.active:
            self.active = False
            return True
        if key != "enter" and (not self.active or key not in {"up", "down"}):
            return False
        paths = tuple(dict.fromkeys(change.path for change in self.review.changes()))
        if not paths:
            return False
        paths = (_ALL_FILES, *paths)
        if self.follow_key is not None:
            paths = (self.follow_key, *paths)
        current = self.selection()
        index = paths.index(current) if current in paths else 0
        if key != "enter" and current in paths:
            index = max(0, min(len(paths) - 1, index + (-1 if key == "up" else 1)))
        self.active = True
        if paths[index] != current:
            self.tab.choose(paths[index])
        self.tab.reveal_option = True
        return True

    def hint(self, content):
        if not self.active:
            return content
        if self.follow_key is not None and content.options:
            follow = PanelOption(self.follow_key, "Follow latest")
            selected = (
                self.follow_key
                if self.selection() == self.follow_key
                else content.selected_option
            )
            content = replace(
                content,
                options=(follow, *content.options),
                selected_option=selected,
                menu_action=None,
            )
        if not content.status:
            return replace(content, status="↑↓ Files · Esc back")
        return content


def _review_tab(key, review):
    navigation = DiffNavigation(review, lambda: review.selected)

    def render(width, accent):
        return navigation.hint(review.render(width, accent))

    return navigation.bind(
        PanelTab(
            key,
            "Changes",
            render,
            review.refresh,
            select_option=review.select,
            area="changes",
        )
    )


@lru_cache(maxsize=2)
def _review_content(changes, selected, error, width, accent):
    groups = {}
    for change in changes:
        groups.setdefault(change.path, []).append(change)
    count = len(groups)
    title = f"{count} {'file' if count == 1 else 'files'}  {_stats(changes)}"
    status = "Git refresh unavailable" if error else ""
    if not groups:
        return PanelContent(("No file changes",), status=status)
    options = (
        PanelOption(_ALL_FILES, "All files"),
        *(
            PanelOption(path, path, _stats(versions), workspace_path=True)
            for path, versions in groups.items()
        ),
    )
    selected = selected if selected in groups else _ALL_FILES
    paths = groups if selected == _ALL_FILES else (selected,)
    rows = []
    for path in paths:
        label = f"{fg_color(accent)}\x1b[1m{one_line(path)}\x1b[0m"
        rows.extend(wrap_ansi(label, width, break_words=True))
        for change in groups[path]:
            rows.extend(approval_diff_rows(change.diff, width, numbered=True))
        rows.append("")
    return PanelContent(
        tuple(rows),
        status=status,
        options=options,
        selected_option=selected,
        menu_title=title,
    )


def _diff_tab(app, path, *, target=None):
    key = f"changes:{app.session.thread.thread_id}:{path}"
    transcript = app.transcript

    def render(width, _accent):
        rows = []
        selected = None
        changes = (
            change for change in transcript.changes.values() if change.path == path
        )
        for change in changes:
            if change is target or (selected is None and change == target):
                selected = len(rows)
            summary = f" · {change.summary}" if change.summary else ""
            label = f"{change.operation.capitalize()}{summary}"
            rows.extend(wrap_ansi(label, width, break_words=True))
            rows.extend(approval_diff_rows(change.diff, width, numbered=True))
            rows.append("")
        return PanelContent(tuple(rows), heading=path, target_row=selected)

    return PanelTab(key, path, render, jump=target is not None, area="changes")


async def open_diff(app, argument, _context):
    if argument not in {"", "session"}:
        return "Usage: /diff [session]"
    session = app.session
    key = f"diff-review:{session.thread.thread_id}:{argument}"
    if app.panel and app.panel.current.key == key:
        app.panel.close_key(key)
        if not argument:
            app.live_diff.clear_pending()
        return None
    for index, tab in enumerate(app.panel.tabs):
        if tab.key == key:
            app.panel.select(index)
            app.panel.focused = True
            return None
    review = DiffReview(app.transcript, None) if argument else app.live_diff.review
    await review.refresh()
    if app.session is not session:
        return None
    app.panel.open(_review_tab(key, review))
    app.panel.focused = True
    app.dirty = True
    return None


def open_tool_card(app, card, *, key=None):
    if card.change is not None and key is None:
        app.close_panel_find()
        app.panel.open(_diff_tab(app, card.change.path, target=card.change))
        app.panel.focused = True
    else:
        app.panel.inspect(_output_inspector(app, card, key))
    app.surface.clear_selection()
    app.dirty = True


def _output_inspector(app, original, key):
    previous = None
    preview = None

    def render(width, _accent):
        nonlocal previous, preview
        transcript = app.transcript
        card = (
            transcript.running_tools.get(key)
            or transcript.recent_tools.get(key)
            or original
        )
        content = card.inspection_arguments, card.output, card.output_error
        if previous is None or any(
            new is not old for new, old in zip(content, previous)
        ):
            previous = content
            sections = _inspector_sections(original.tool_name, *content)
            preview = ProgressiveRows(partial(_inspector_rows, sections))
        rows, tab.rendering = preview.rows(max(1, width))
        return PanelContent(
            rows,
            heading=f"{card.name} · {card.status}",
            status="Rendering output… · Esc back" if tab.rendering else "Esc back",
            menu_action=PanelOption("back", "\u2039 Back"),
        )

    tab = PanelTab(
        f"tool-inspector:{id(original)}",
        original.name,
        render,
        select_option=lambda _key: app.close_panel_inspector(),
        area="outputs",
    )
    return tab


def _inspector_sections(tool_name, arguments, output, error):
    sections = []
    if arguments is not None:
        sections.extend(("Arguments", full_result_text(None, arguments), ""))
    if error is not None:
        sections.extend((f"Error: {error}", ""))
    if output is not None:
        sections.extend(("Output", full_result_text(tool_name, output)))
    return sections


def _inspector_rows(sections, width):
    for section in sections:
        start = 0
        while (end := section.find("\n", start)) != -1:
            yield from _plain_output_line(section[start:end], width)
            start = end + 1
        yield from _plain_output_line(section[start:], width)


def _plain_output_line(line, width):
    line = safe(line).expandtabs()
    if not line:
        yield ""
    elif line.isascii():
        for start in range(0, len(line), width):
            yield line[start : start + width]
    else:
        start = cells = 0
        for index, char in enumerate(line):
            size = get_cwidth(char)
            if cells and cells + size > width:
                yield line[start:index]
                start, cells = index, 0
            cells += size
        yield line[start:]
