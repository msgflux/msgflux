"""Lazy directory and current-turn activity views for the Files panel."""

import asyncio
import os
from collections import defaultdict
from itertools import islice
from pathlib import Path, PurePosixPath
from time import monotonic

from msgflux.tui.panels import PanelContent, PanelOption, PanelTab
from msgflux.tui.workspace_activity import WorkspaceActivity

_ENTRY_LIMIT = 1000
_DIRECTORY_LIMIT = 64
_SHELL_LABELS = {
    "timed_out": "Timeout",
    "signaled": "Signal",
    "not_executed": "Skipped",
    "nonzero": "Nonzero exit",
    "unattributed": "Shell",
}


def _read_directory(root, relative):
    directory = (root / relative).resolve(strict=True)
    if not directory.is_relative_to(root):
        return ()
    with os.scandir(directory) as entries:
        items = [
            (entry.name, entry.is_dir(follow_symlinks=False), entry.is_symlink())
            for entry in islice(entries, _ENTRY_LIMIT + 1)
        ]
    return tuple(sorted(items, key=lambda item: (not item[1], item[0].casefold())))


def _ancestors(path):
    return (str(parent) for parent in PurePosixPath(path).parents)


class DirectoryView:
    def __init__(self, session, open_file):
        cwd = session.thread.cwd
        self.root = Path(cwd).resolve() if cwd and session.local else None
        self.activity = WorkspaceActivity(cwd)
        self.open_file = open_file
        self.show_all = False
        self.collapsed = set()
        self.expanded = {"."}
        self.directories = {}
        self.last_check = None
        self.errors = set()
        self.tab = PanelTab(
            "directory",
            "Directory",
            self.render,
            self.refresh,
            select_option=self.select,
        )

    def observe(self, event):
        previous = self.activity.latest
        self.activity.observe(event)
        latest = self.activity.latest
        if latest != previous:
            if latest:
                self.collapsed.difference_update(_ancestors(latest))
                self.tab.reveal_option = True
            else:
                self.collapsed.clear()
                self.tab.option_scroll = 0

    def select(self, key):
        action, _, relative = key.partition(":")
        if action == "mode":
            self.show_all = not self.show_all
            self.last_check = None
            self.tab.option_scroll = 0
        elif action == "dir":
            if self.show_all:
                self.toggle_directory(relative)
            else:
                self.collapsed.symmetric_difference_update({relative})
        elif action == "file" and self.root is not None:
            self.open_file((self.root / relative).as_uri())

    def toggle_directory(self, path):
        if path in self.expanded:
            prefix = f"{path}/"
            self.expanded.difference_update(
                {
                    item
                    for item in self.expanded
                    if item == path or item.startswith(prefix)
                }
            )
        elif len(self.expanded) < _DIRECTORY_LIMIT:
            self.expanded.add(path)
            self.last_check = None

    async def refresh(self):
        if self.root is None or not self.show_all:
            return False
        now = monotonic()
        if self.last_check is not None and now - self.last_check < 2:
            return False
        self.last_check = now
        targets = tuple(self.expanded)
        results = await asyncio.gather(
            *(asyncio.to_thread(_read_directory, self.root, path) for path in targets),
            return_exceptions=True,
        )
        errors = {
            path
            for path, value in zip(targets, results)
            if isinstance(value, Exception)
        }
        directories = {
            path: data for path, data in zip(targets, results) if path not in errors
        }
        changed = directories != self.directories or errors != self.errors
        self.directories, self.errors = directories, errors
        return changed

    def render(self, _width, _accent):
        options = tuple(
            self.workspace_rows() if self.show_all else self.activity_rows()
        )
        latest = self.activity.latest
        selected = next(
            (
                option.key
                for option in options
                if option.key.partition(":")[2] == latest
            ),
            None,
        )
        shell_status = tuple(
            f"{label} \u00d7{count}"
            for outcome, label in _SHELL_LABELS.items()
            if (count := self.activity.shell_outcomes[outcome])
        )
        messages = (
            ()
            if options
            else (
                "Open a file link to preview it here."
                if not self.show_all
                else (
                    "Directory unavailable."
                    if "." in self.errors
                    else "No files to show."
                ),
            )
        )
        menu = "All files" if self.show_all else "This turn"
        mode = "This turn" if self.show_all else "Show all"
        return PanelContent(
            (shell_status or messages)
            if not options and not self.show_all
            else messages,
            status=" · ".join(shell_status) if options or self.show_all else "",
            options=options,
            selected_option=selected,
            menu_title=menu,
            menu_action=PanelOption("mode:", mode) if self.root is not None else None,
            fill_options=True,
        )

    def _detail(self, path):
        return " · ".join(
            action if count == 1 else f"{action} \u00d7{count}"
            for action, count in self.activity.paths.get(path, {}).items()
        )

    def _row(self, path, name, depth, *, directory=False, expanded=False, link=False):
        mark = ("▾ " if expanded else "▸ ") if directory else ""
        action = "dir" if directory else ("link" if link else "file")
        label = "  " * min(depth, 8) + mark + name
        return PanelOption(f"{action}:{path}", label, self._detail(path))

    def activity_rows(self):
        paths = self.activity.paths
        children = defaultdict(set)
        for path in paths:
            if path == ".":
                continue
            node = PurePosixPath(path)
            while str(node) != ".":
                children[str(node.parent)].add(node.name)
                node = node.parent
        if "." in paths:
            yield PanelOption("root:.", ".", self._detail("."))
        yield from self._activity_children(children, ".", 0)

    def _activity_children(self, children, parent, depth):
        for name in sorted(children.get(parent, ()), key=str.casefold):
            path = str(PurePosixPath(parent) / name)
            directory = path in children
            expanded = directory and path not in self.collapsed
            yield self._row(path, name, depth, directory=directory, expanded=expanded)
            if expanded:
                yield from self._activity_children(children, path, depth + 1)

    def workspace_rows(self, parent=".", depth=0):
        if parent in self.errors:
            yield PanelOption(f"error:{parent}", "  " * min(depth, 8) + "Unavailable")
        entries = self.directories.get(parent, ())
        for name, directory, link in entries[:_ENTRY_LIMIT]:
            path = str(PurePosixPath(parent) / name)
            expanded = directory and path in self.expanded
            yield self._row(
                path, name, depth, directory=directory, expanded=expanded, link=link
            )
            if expanded:
                yield from self.workspace_rows(path, depth + 1)
        if len(entries) > _ENTRY_LIMIT:
            yield PanelOption(f"limit:{parent}", "  " * min(depth, 8) + "More entries")
