"""Run the terminal UI while the service owns execution and conversation state."""

import asyncio
import logging
import sys
from dataclasses import replace
from datetime import datetime
from functools import partial
from inspect import isawaitable
from math import inf
from pathlib import Path
from re import fullmatch
from time import time
from uuid import uuid4

from prompt_toolkit.buffer import Buffer
from prompt_toolkit.input import create_input

from msgflux.accounts import Accounts
from msgflux.accounts.providers import api_key_providers, oauth_providers
from msgflux.coding.config import validate_model_path
from msgflux.runtime.service import ServiceRecoveryRequiredError
from msgflux.runtime.service.http import AgentServiceHTTPError
from msgflux.runtime.service.local import connect_local_service
from msgflux.runtime.service.local.manifest import (
    default_service_config_path,
    load_service_manifest,
)
from msgflux.tui.activity import ToolCard
from msgflux.tui.backend import (
    AdmissionUnconfirmedError,
    SteerUnconfirmedError,
    TerminalSession,
)
from msgflux.tui.builtin.approvals import (
    ApprovalPicker,
    Approvals,
    close_approval_diff,
    continue_latest_run,
    reconcile_approval_diff,
    show_approval_notice,
)
from msgflux.tui.builtin.directory import DirectoryView
from msgflux.tui.builtin.file_panel import setup as setup_file_preview
from msgflux.tui.builtin.permissions import setup as setup_permissions
from msgflux.tui.builtin.progress import setup as setup_progress
from msgflux.tui.builtin.review import LiveDiff, open_tool_card
from msgflux.tui.builtin.workspace import setup as setup_workspace
from msgflux.tui.builtin.worktrees import setup as setup_worktrees
from msgflux.tui.commands import copy_text, register_commands, suggestions
from msgflux.tui.config import load_config
from msgflux.tui.dialogs.choice_picker import ChoicePicker
from msgflux.tui.dialogs.login import LoginDialog
from msgflux.tui.dialogs.thread_picker import ThreadPicker
from msgflux.tui.extensions import Context, ExtensionAPI, load_extensions
from msgflux.tui.panels import Panel, PanelArea, PanelTab
from msgflux.tui.rendering.palette import prefer_light_panel
from msgflux.tui.rendering.surface import Surface
from msgflux.tui.subagents import SubagentCard, is_subagent
from msgflux.tui.terminal.keys import PromptKeys
from msgflux.tui.transcript import Transcript
from msgflux.utils.errors import exception_message
from msgflux.utils.validation import is_valid_account_name

_ANIMATION = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_MAX_FPS = 60
_IDLE_HZ = 30

_EDIT_KEYS = {
    "left": Buffer.cursor_left,
    "right": Buffer.cursor_right,
    "up": Buffer.cursor_up,
    "down": Buffer.cursor_down,
    "backspace": Buffer.delete_before_cursor,
    "delete": Buffer.delete,
    "ctrl-z": Buffer.undo,
    "ctrl-y": Buffer.redo,
}


_latency = logging.getLogger("msgflux.tui.latency")


class App:
    def __init__(
        self,
        session,
        surface,
        *,
        service_config=None,
        service_cwd=None,
        mfx_config=None,
        subagent_display="collapsed",
        auto_open_live=True,
    ):
        self.session = session
        self.surface = surface
        self.registry = ExtensionAPI()
        self.directory = DirectoryView(
            session,
            self.open_directory_file,
            light=bool(getattr(surface, "panel_light", False)),
        )
        self.service_config = service_config
        self.service_cwd = service_cwd
        self.mfx_config = mfx_config
        self.subagent_display = subagent_display
        self.auto_open_live = auto_open_live
        self.draft = Buffer(multiline=True)
        setup_progress(self.registry)
        self.transcript = Transcript(
            self.registry.tool_formatters,
            tool_presenters=self.registry.tool_presenters,
            subagent_display=self.subagent_display,
        )
        self.live_diff = LiveDiff(self.session, self.transcript)
        self.approvals = Approvals()
        self.login_dialog = None
        self.picker = None
        self.preview_task = None
        self.ready = False
        self.thread_missing = False
        self.notice = "Connecting…"
        self.flash_notice = ""
        self.flash_until = inf
        self.pending = None
        self.submission = None
        self.admitting = False
        self.interrupt_after_admission = False
        self.interrupting_run = None
        self.interrupt_task = None
        self.pending_steers = {}
        self.steer_drains = None
        self.closed = asyncio.Event()
        self._redraw = asyncio.Event()
        self._frame_sample = None
        self.update_requested = False
        self.dirty = True
        register_commands(self.registry, self)
        setup_file_preview(self.registry, light=self.directory.light)
        setup_permissions(self.registry, self)
        setup_worktrees(self.registry, self)
        self.primary_panel_area = setup_workspace(self.registry, self)
        self.panel = Panel(
            self.registry.panel_areas, initial_area=self.primary_panel_area
        )
        self.panel.directory = self.directory.tab
        self.session_changed = asyncio.Event()
        self.current_snapshot = None
        self.latest_event = None
        self.matches = ()
        self.selection = 0
        self.dismissed = False
        self.status_values = {}
        self.next_status_refresh = inf

    @property
    def dirty(self):
        return self._redraw.is_set()

    @dirty.setter
    def dirty(self, value):
        if value:
            self._redraw.set()
        else:
            self._redraw.clear()

    def notify(self, text):
        self.notice = text
        self.dirty = True

    def flash(self, text, *, timeout=2.5):
        self.flash_notice = text
        self.flash_until = asyncio.get_running_loop().time() + timeout
        self.dirty = True

    def status(self, now):
        if now >= self.flash_until:
            self.flash_notice = ""
            self.flash_until = inf
        if self.flash_notice:
            return self.flash_notice
        if self.interrupting_run is not None or self.interrupt_after_admission:
            return "Interrupting"
        if self.notice:
            return self.notice
        if any(
            target.status == "pending" for target in self.approvals.requests.values()
        ):
            return "Approval required · /approvals"
        if self.transcript.run_status:
            return self.transcript.run_status
        if self.matches:
            return "↑↓ select  ·  Enter choose  ·  Tab complete  ·  Esc close"
        return "Ready" if self.ready else ""

    @property
    def context(self):
        return Context(
            self.session.thread,
            self.current_snapshot,
            self.latest_event,
            self.notify,
            self.transcript.usage,
        )

    def snapshot(self, record):
        self.current_snapshot = record
        self.latest_event = None
        self.transcript.snapshot(record)
        self.directory.activity.snapshot(record.active_runs, record.running_tools)
        self.approvals.restore(record.approvals)
        reconcile_approval_diff(self)
        for notification_id in self.transcript.inbox_receipts:
            self.pending_steers.pop(notification_id, None)
        if self.interrupting_run != self.transcript.active_run_id:
            self.interrupting_run = None
        self.ready = True
        self.notice = ""
        if self.transcript.active_run_id:
            self.maybe_open_live()
        show_approval_notice(self)
        self.publish_observation()

    def event(self, record):
        if self._frame_sample is None and _latency.isEnabledFor(logging.DEBUG):
            try:
                emitted = datetime.fromisoformat(record.timestamp).timestamp()
            except (ValueError, OverflowError, OSError):
                pass
            else:
                self._frame_sample = (record.type, emitted, time())
        self.latest_event = record
        active = self.transcript.active_run_id
        card = self.transcript.event(record)
        if record.type.endswith(".delta"):
            self.publish_observation()
            return
        self.directory.observe(record, card=card)
        if self.started_root_run(record, active):
            self.panel.allow_auto_open = True
            self.maybe_open_live()
        self.live_diff.observe(record)
        self.approvals.observe(record)
        if record.type == "tool.approval_resolved":
            reconcile_approval_diff(self)
        if (
            active != self.transcript.active_run_id and active == self.interrupting_run
        ) or (
            self.interrupting_run == record.run_id
            and record.type in {"run.end", "run.error", "run.paused", "run.interrupted"}
            and len(record.source_path) <= 1
        ):
            self.interrupting_run = None
        if record.type == "notification.drain":
            self.drain_steers(record.run_id, record.data.get("notification_ids", ()))
        show_approval_notice(self)
        self.publish_observation()

    @staticmethod
    def started_root_run(record, previous_run):
        return (
            record.type in {"run.start", "run.resume"}
            and record.run_id is not None
            and record.run_id != previous_run
            and len(record.source_path) <= 1
            and not is_subagent(record.run_id, record.source_path, record.data)
        )

    def prepend_history(self, initial, page):
        if self.current_snapshot is not initial:
            return
        if isinstance(page, Exception):
            self.flash(f"Older history unavailable: {exception_message(page)}")
            return
        self.transcript.prepend_history(page.messages)
        self.dirty = True

    def drain_steers(self, run_id, notification_ids):
        consumed = set(notification_ids)
        for notification_id in tuple(self.pending_steers):
            if notification_id in consumed:
                _, text = self.pending_steers.pop(notification_id)
                self.transcript.insert_steer(run_id, text)
        if self.steer_drains is not None:
            messages = self.transcript.messages
            boundary = (run_id, messages[-1] if messages else None)
            for notification_id in consumed:
                self.steer_drains.setdefault(notification_id, boundary)

    def publish_observation(self):
        self.dirty = True
        if not self.registry.observers:
            return
        context = self.context
        for callback in self.registry.observers:
            try:
                callback(context)
            except Exception as error:
                self.notify(exception_message(error))

    def disconnected(self):
        self.ready = False
        self.notice = "Disconnected · reconnecting…"
        self.dirty = True

    def thread_unavailable(self):
        self.ready = False
        self.thread_missing = True
        self.approvals.reset()
        reconcile_approval_diff(self)
        self.reset_panel()
        self.live_diff.clear_pending()
        self.transcript.clear()
        self.notify("Session unavailable · use /new or /resume")

    def show_threads(self, threads, previews=None):
        self.picker = ThreadPicker(threads, self.session.thread.thread_id, previews)
        self.refresh_preview()

    def refresh_preview(self):
        if self.preview_task is not None:
            self.preview_task.cancel()
            self.preview_task = None
        picker = self.picker
        if (
            picker is None
            or picker.directory is None
            or (thread := picker.selected) is None
        ):
            return
        if thread.thread_id in picker.previews:
            return
        snapshot = self.current_snapshot
        if snapshot is not None and snapshot.thread_id == thread.thread_id:
            picker.preview(snapshot)
            if picker.previews[thread.thread_id]:
                return
            # The original snapshot can precede the first prompt of this session.
            picker.previews.pop(thread.thread_id)
        self.preview_task = asyncio.create_task(
            self.load_preview(picker, thread, self.session.client)
        )

    async def load_preview(self, picker, thread, client):
        # Let repeated navigation settle before asking the daemon for a snapshot.
        await asyncio.sleep(0.12)
        try:
            snapshot = await client.snapshot(thread.thread_id)
            picker.preview(snapshot)
        except Exception:
            picker.previews[thread.thread_id] = None
        if self.picker is picker:
            self.dirty = True

    def close_picker(self):
        self.picker = None
        self.refresh_preview()

    def resume_selection(self):
        if isinstance(self.picker, ChoicePicker):
            if self.submission is None and (selected := self.picker.selected):
                handler, command = self.picker.handler, self.picker.command
                self.close_picker()
                self.submission = asyncio.create_task(
                    self.run_action(handler, selected[1], label=command)
                )
            return
        if self.picker.directory is None:
            self.picker.enter()
            self.refresh_preview()
        elif self.submission is None and (thread := self.picker.selected):
            self.close_picker()
            self.submission = asyncio.create_task(
                self.run_action(self.open_thread, thread_id=thread.thread_id)
            )

    def picker_key(self, key, data):
        picker = self.picker
        if key in {"escape", "left"} and picker.directory is not None:
            picker.back()
            self.refresh_preview()
        elif key == "escape":
            if isinstance(picker, ApprovalPicker):
                close_approval_diff(self, picker.diff_key)
            self.close_picker()
        elif key == "enter":
            self.resume_selection()
        elif key in {"up", "down", "pageup", "pagedown"}:
            amount = self.surface.page if key.startswith("page") else 1
            picker.move(-amount if key.endswith("up") else amount)
            self.refresh_preview()
        elif key == "backspace":
            picker.filter(picker.query[:-1])
            self.refresh_preview()
        elif key == "paste" or (len(key) == len(data) == 1 and data.isprintable()):
            picker.filter(
                picker.query + (" ".join(data.split()) if key == "paste" else data)
            )
            self.refresh_preview()

    def mouse_key(self, data):
        if not (
            match := fullmatch(
                r"\x1b\[<(0|2|32|64|65);([0-9]{1,6});([0-9]{1,6})([Mm])", data
            )
        ):
            return
        button, column, row = map(int, match.groups()[:3])
        x, y = column - 1, row - 1
        pressed = match[4] == "M"
        on_panel = self.surface.panel_at(x)
        if button == 0 and pressed:
            self.panel.focused = on_panel and bool(self.panel)
        if self.panel_scrollbar_mouse(button, pressed, x, y):
            return
        if self.panel.resizing and button in {0, 32}:
            self.panel.resize(x, self.surface.size[0])
            self.panel.resizing = pressed
        elif button != 2 and on_panel and not self.surface.selecting:
            if pressed and self.panel:
                self.panel_mouse(button, x, y)
        elif pressed and button in {64, 65}:
            self.scroll_mouse(button)
        elif self.picker is not None:
            if button == 0 and pressed:
                self.click(x, y)
        else:
            self.transcript_mouse(button, pressed, x, y)

    def scroll_mouse(self, button):
        if self.picker is not None:
            self.picker_key("up" if button == 64 else "down", "")
        else:
            self.surface.clear_selection()
            delta = 3 if button == 64 else -3
            self.surface.scroll = max(0, self.surface.scroll + delta)

    def panel_scrollbar_mouse(self, button, pressed, x, y):
        if not self.panel:
            self.panel.scroll_drag = None
            return False
        if self.panel.scroll_drag is not None and button in {0, 32}:
            key, offset, previous = self.panel.scroll_drag
            view = self.surface.panel_view_for(key)
            if view is None or view.scrollbar is None:
                self.panel.scroll_drag = None
                return False
            if y != previous:
                view.scroll_to(view.scrollbar.scroll_at(y, offset))
            self.panel.scroll_drag = (key, offset, y) if pressed else None
            return True
        view = self.surface.panel_view_at(y)
        bar = view.scrollbar
        if (
            bar is not None
            and button == 0
            and pressed
            and x == bar.x
            and bar.top <= y < bar.top + bar.height
        ):
            self.surface.clear_selection()
            offset = bar.offset(y)
            if view.section is not None:
                self.panel.focus_section(view.section)
            self.panel.scroll_drag = (view.tab.key, offset, y)
            if not bar.thumb <= y < bar.thumb + bar.thumb_size:
                view.scroll_to(bar.scroll_at(y, offset))
            return True
        return False

    def panel_mouse(self, button, x, y):
        index = self.surface.panel_tabs.get(y)
        view = self.surface.panel_view_at(y)
        option = view.menu_choices.get((x, y)) or view.options.get(y)
        if button in {64, 65}:
            self.scroll_panel(button, y, index, option, view)
        elif 0 < x == self.surface.panel_rect.x:
            self.surface.clear_selection()
            self.panel.resizing = True
        elif y == 0:
            self.panel_header_click(x)
        elif y == self.surface.area_directory_row:
            self.close_panel_find()
            self.panel.toggle_area_directory()
            self.surface.clear_selection()
        elif view.section is not None:
            self.panel_section_mouse(view, option, x, y)
        elif self.surface.panel_find_at(x, y):
            self.begin_panel_find()
        elif self.surface.directory_at(x, y):
            self.close_panel_find()
            self.panel.directory_visible = not self.panel.directory_visible
            self.directory.show_all = (
                self.panel.directory_visible and self.directory.root is not None
            )
            self.directory.last_check = None
            self.directory.tab.option_scroll = 0
            self.surface.clear_selection()
        elif index is not None and index < len(self.panel.tabs):
            self.panel_tab_mouse(index, x)
        elif (
            action := option or view.actions.get(y)
        ) and self.panel.current.select_option:
            self.surface.clear_selection()
            self.panel.current.choose(action)
        else:
            self.surface.begin_selection(x, y)

    def panel_tab_mouse(self, index, x):
        self.close_panel_find()
        self.surface.clear_selection()
        right = self.surface.panel_rect.x + self.surface.panel_rect.width
        if x == right - 2:
            activity = self.directory.activity
            keep_visible = self.panel.display_area == "files" and bool(
                activity.paths or activity.shell_outcomes
            )
            self.panel.close(index, keep_visible=keep_visible)
        elif (
            x == right - 4
            and self.panel.area_directory is not None
            and index == self.panel.active
        ):
            self.panel.toggle_area_directory()
        else:
            self.panel.select(index)

    def panel_section_mouse(self, view, option, x, y):
        section = view.section
        if y not in view.actions:
            self.panel.focus_section(section)
        if y == view.rect.y:
            self.surface.clear_selection()
            section.collapsed = not section.collapsed and view.rect.height > 1
        elif (action := option or view.actions.get(y)) and view.tab.select_option:
            self.surface.clear_selection()
            view.tab.choose(action)
        else:
            self.surface.begin_selection(x, y)

    def scroll_panel(self, button, y, index, option, view):
        self.surface.clear_selection()
        amount = -1 if button == 64 else 1
        preview = view.tab or self.panel.current
        if option is not None:
            view.scroll_to(preview.option_scroll + amount, options=True)
        elif index is not None:
            self.panel.move(amount)
        elif y > 0:
            view.scroll_to(preview.scroll + 3 * amount)

    def panel_header_click(self, x):
        action = self.surface.panel_header.get(x)
        if action == "close":
            if not self.close_panel_inspector():
                self.hide_panel()
        elif action == "resize":
            self.surface.clear_selection()
            self.panel.toggle_width()
        elif isinstance(action, PanelArea):
            self.select_panel_area(action.key)

    def select_panel_area(self, area, *, focus=True):
        if not (
            self.panel.areas[area].contextual and self.panel.reopen_inspector(area)
        ):
            self.close_panel_find()
            self.panel.select_area(area)
            self.prepare_panel_area(area)
        self.panel.focused = self.panel.focused or focus
        if self.surface is not None:
            self.surface.clear_selection()
        self.dirty = True

    def prepare_panel_area(self, area):
        factory = self.registry.panel_views.get(area)
        if factory is not None and area not in self.panel.default_tabs:
            view = factory(self.context)
            if not isinstance(view, PanelTab) or view.area != area:
                raise ValueError(
                    "A panel area's default view must belong to that area."
                )
            self.panel.default_tabs[area] = view
        if area == "changes" and self.panel.active is None:
            self.live_diff.open(self.panel)

    def hide_panel(self):
        self.close_panel_find()
        self.panel.hide()
        self.panel.allow_auto_open = False
        self.live_diff.clear_pending()
        if self.surface is not None:
            self.surface.clear_selection()
        self.dirty = True

    def maybe_open_live(self):
        if (
            self.auto_open_live
            and self.ready
            and not self.panel
            and self.panel.allow_auto_open
            and self.picker is None
            and self.login_dialog is None
        ):
            self.select_panel_area(self.primary_panel_area, focus=False)

    def close_panel_inspector(self):
        if not self.panel.close_inspector():
            return False
        self.surface.clear_selection()
        self.dirty = True
        return True

    def reset_panel(self):
        width = self.panel.width_ratio
        self.panel = Panel(
            self.registry.panel_areas, initial_area=self.primary_panel_area
        )
        self.panel.width_ratio = width
        self.directory = DirectoryView(
            self.session,
            self.open_directory_file,
            light=bool(getattr(self.surface, "panel_light", False)),
        )
        self.panel.directory = self.directory.tab

    def open_directory_file(self, uri, highlights=(), *, area=None):
        if self.submission is None and (opener := self.panel_opener(uri)):
            self.submission = asyncio.create_task(
                self.run_action(
                    self.open_panel,
                    partial(opener, highlights=highlights),
                    uri,
                    area=area,
                )
            )

    def transcript_mouse(self, button, pressed, x, y):
        if button == 0:
            if pressed:
                self.surface.begin_selection(x, y)
            elif self.surface.finish_selection(x, y):
                self.click(x, y)
        elif button == 32 and pressed:
            self.surface.drag_selection(x, y)
        elif button == 2 and pressed and self.submission is None:
            if text := self.surface.selected_text():
                self.submission = asyncio.create_task(
                    self.run_action(copy_text, self, text, "Copied the selection.")
                )

    def click(self, x, y):
        if self.picker is not None:
            index = self.surface.picker_at(x, y)
            if index is not None and index < len(self.picker.matches):
                if index == self.picker.index:
                    self.resume_selection()
                else:
                    self.picker.index = index
                    self.refresh_preview()
        elif (uri := self.surface.panel_link_at(x, y)) and (
            opener := self.panel_opener(uri)
        ):
            if self.submission is None:
                self.submission = asyncio.create_task(
                    self.run_action(self.open_panel, opener, uri)
                )
        elif (target := self.surface.turn_at(x, y)) is not None:
            if isinstance(target, SubagentCard):
                self.transcript.toggle_subagent(target.run_id)
            elif isinstance(target, ToolCard):
                open_tool_card(self, target)
                return
            elif not self.transcript.fold(target):
                return
            self.surface.fold_anchor = (target, y)

    def panel_opener(self, uri):
        scheme, separator, _ = uri.partition(":")
        if separator and fullmatch(r"[a-zA-Z][a-zA-Z0-9+.-]*", scheme):
            return self.registry.panels.get(scheme.lower())
        if not uri.startswith(("#", "//")):
            return self.registry.panels.get("file")
        return None

    async def open_panel(self, opener, uri, *, area=None):
        session = self.session
        try:
            tab = opener(uri, self.context)
            if isawaitable(tab):
                tab = await tab
            if not isinstance(tab, PanelTab):
                raise TypeError("A panel handler must return a PanelTab.")
            if area is not None and area != tab.area:
                tab = replace(tab, key=f"{area}:{tab.key}", area=area)
            if self.session is session:
                self.close_panel_find()
                self.panel.open(tab)
                if self.panel.areas[tab.area].directory_header:
                    self.prepare_panel_area(tab.area)
                self.panel.focused = True
        except OSError as error:
            message = error.strerror or exception_message(error)
            path = error.filename or uri
            self.flash(f"{message}: {path}", timeout=5)
        except Exception as error:
            self.flash(f"{exception_message(error)}: {uri}", timeout=5)

    async def watch_panels(self):
        while not self.closed.is_set():
            await asyncio.sleep(0.5)
            if self.transcript.active_run_id:
                self.maybe_open_live()
            await asyncio.gather(
                self.refresh_panel(lambda: self.live_diff.poll(self)),
                self.refresh_directory(),
                *(
                    self.refresh_panel(tab.refresh)
                    for tab in self.panel.tabs
                    if self.panel and tab.refresh and tab.key != self.live_diff.key
                ),
                *(
                    self.refresh_panel(section.tab.refresh)
                    for section in self.panel.current.sections
                    if self.panel and section.tab.refresh
                ),
                *(
                    self.refresh_panel(tab.refresh)
                    for tab in self.panel.default_tabs.values()
                    if self.panel and tab.refresh and self.panel.current is tab
                ),
            )

    async def refresh_directory(self):
        if self.panel and self.panel.current is self.directory.tab:
            await self.refresh_panel(self.directory.refresh)

    async def refresh_panel(self, refresh):
        try:
            if await refresh():
                self.dirty = True
        except Exception as error:
            self.notify(exception_message(error))

    def key(self, key, data):
        if key == "focus-out":
            self.panel.resizing = False
            self.panel.scroll_drag = None
            return
        self.dirty = True
        if key == "focus-in":
            # The terminal may have resized or changed its viewport in another tab.
            self.surface.invalidate()
        elif self.login_dialog is not None and key != "ctrl-q":
            self.login_key(key, data)
        elif key in {"ctrl-q", "ctrl-c", "ctrl-d"}:
            self.closed.set()
        elif key == "mouse":
            self.mouse_key(data)
        elif self.picker is not None:
            if not self.panel_page_key(key):
                self.picker_key(key, data)
        elif not (
            (key == "escape" and self.close_panel_inspector())
            or self.panel_find_key(key, data)
            or self.panel_navigation_key(key)
            or self.menu_key(key)
        ):
            self.composer_key(key, data)

    def begin_panel_find(self):
        if self.panel.current.find is not None:
            self.panel.find_query = ""
            self.panel.current.find("")
            self.panel.focused = True

    def close_panel_find(self):
        if self.panel.find_query is not None:
            self.panel.find_query = None
            if self.panel.current.find is not None:
                self.panel.current.find("")
                self.panel.current.jump = False

    def panel_find_key(self, key, data):
        if (
            not self.panel
            or self.panel.inspecting
            or (self.panel.current.find is None and self.panel.display_area != "files")
        ):
            return False
        if key == "ctrl-f" and self.panel.current.find is not None:
            self.begin_panel_find()
            return True
        query = self.panel.find_query
        if query is None:
            if key == "escape" and self.panel.focused:
                self.hide_panel()
                return True
            return False
        if key == "escape":
            self.close_panel_find()
        elif key == "enter" and self.panel.current.next_match:
            self.panel.current.next_match()
            self.panel.current.jump = True
        elif key == "backspace":
            self.update_panel_find(query[:-1])
        elif key == "paste" or (len(key) == len(data) == 1 and data.isprintable()):
            self.update_panel_find(
                (query + "".join(c for c in data if c.isprintable()))[:256]
            )
        else:
            return key not in {"pageup", "pagedown", "tab", "backtab"}
        return True

    def update_panel_find(self, query):
        self.panel.find_query = query
        self.panel.current.find(query)
        self.panel.current.jump = bool(query)

    def panel_navigation_key(self, key):
        if self.panel and key in {"tab", "backtab"}:
            if self.panel.focused:
                area = self.panel.cycle_area(1 if key == "tab" else -1)
                self.select_panel_area(area)
                return True
            if not self.matches:
                self.panel.focused = True
                return True
        if not self.panel or not self.panel.focused:
            return False
        section = self.panel.focused_section
        tab = section.tab if section else self.panel.current
        if tab.handle_key is not None and tab.handle_key(key):
            if section and key == "enter":
                section.collapsed = False
            self.surface.clear_selection()
            return True
        if section:
            if key in {"up", "down"}:
                self.panel.move_section(-1 if key == "up" else 1)
                return True
            if key in {"left", "right"}:
                section.collapsed = key == "left"
                self.surface.clear_selection()
                return True
        return self.panel_menu_key(key) or self.panel_page_key(key)

    def panel_menu_key(self, key):
        if not self.panel or not self.panel.focused or key not in {"left", "right"}:
            return False
        move = self.panel.current.move_menu_selection
        if move is None:
            return False
        self.surface.clear_selection()
        move(-1 if key == "left" else 1)
        return True

    def panel_page_key(self, key):
        if (
            key not in {"pageup", "pagedown"}
            or not self.panel
            or not self.panel.focused
        ):
            return False
        section = self.panel.focused_section
        view = (
            self.surface.panel_view_for(section.tab.key)
            if section
            else self.surface.panel_view
        )
        if view is None or not (view.page or view.option_page):
            return False
        self.surface.clear_selection()
        direction = -1 if key == "pageup" else 1
        preview = view.tab or self.panel.current
        if view.option_page:
            view.scroll_to(
                preview.option_scroll + view.option_page * direction, options=True
            )
        else:
            view.scroll_to(preview.scroll + view.page * direction)
        return True

    def composer_key(self, key, data):
        if key == "escape":
            if run_id := self.transcript.active_run_id:
                self.request_interrupt(run_id)
            elif self.admitting:
                self.interrupt_after_admission = True
        elif key in self.registry.shortcuts:
            if self.submission is None:
                self.submission = asyncio.create_task(
                    self.run_action(self.registry.shortcuts[key], self.context)
                )
        elif key == "pageup":
            self.surface.scroll += self.surface.page
        elif key == "pagedown":
            self.surface.scroll = max(0, self.surface.scroll - self.surface.page)
        elif key == "enter":
            self.send_draft()
        else:
            before = self.draft.text
            self.edit(key, data)
            if self.draft.text != before:
                self.panel.focused = False
                self.selection = 0
                self.dismissed = False
                self.update_menu()

    def edit(self, key, data):
        if key in {"home", "ctrl-a", "end", "ctrl-e"}:
            document = self.draft.document
            self.draft.cursor_position += (
                document.get_start_of_line_position()
                if key in {"home", "ctrl-a"}
                else document.get_end_of_line_position()
            )
        elif key in _EDIT_KEYS:
            if key in {"backspace", "delete"}:
                self.draft.save_to_undo_stack()
            _EDIT_KEYS[key](self.draft)
        elif key in {"shift-enter", "ctrl-j", "paste"}:
            self.insert(
                data.replace("\r\n", "\n").replace("\r", "\n")
                if key == "paste"
                else "\n"
            )
        elif len(key) == 1 and len(data) == 1 and data.isprintable():
            self.insert(data)

    def update_menu(self):
        self.matches = (
            ()
            if self.dismissed
            else suggestions(self.draft.text, self.registry, self.context)
        )
        self.selection = min(self.selection, max(0, len(self.matches) - 1))

    def menu_key(self, key):
        if not self.matches:
            return False
        if key == "escape":
            self.dismissed = True
            self.update_menu()
        elif key in {"up", "down"}:
            self.selection = (self.selection + (1 if key == "down" else -1)) % len(
                self.matches
            )
        elif key == "tab" or (key == "enter" and " " not in self.draft.text):
            self.complete_command(execute=key == "enter")
        else:
            return False
        return True

    def complete_command(self, *, execute):
        text = self.matches[self.selection][0]
        self.draft.save_to_undo_stack()
        self.draft.text = text
        self.draft.cursor_position = len(text)
        self.update_menu()
        name = text[1:].partition(" ")[0]
        if execute and not self.registry.commands[name].requires_argument:
            self.send_draft()

    async def run_action(self, handler, *args, label=None, **kwargs):
        try:
            result = handler(*args, **kwargs)
            if isawaitable(result):
                result = await result
            if result:
                self.transcript.add(label or "service", result)
                self.surface.scroll = 0
        except Exception as error:
            self.notify(exception_message(error))
        finally:
            self.submission = None
            self.dirty = True

    def send_draft(self):
        text = self.draft.text
        if self.submission is not None or not text.strip():
            return
        if text.startswith("/") and not text.startswith("//") and "\n" not in text:
            name, _, argument = text[1:].partition(" ")
            if command := self.registry.commands.get(name):
                self.draft.reset()
                self.update_menu()
                self.submission = asyncio.create_task(
                    self.run_action(
                        command.handler,
                        argument.strip(),
                        self.context,
                        label=f"/{name}",
                    )
                )
            else:
                self.notify(f"Unknown command /{name}. Use /help.")
            return
        if not self.ready:
            return
        if (run_id := self.transcript.active_run_id) and (
            self.pending is None or self.pending[0] != text
        ):
            if self.interrupting_run == run_id:
                self.flash("Wait for the interruption to settle before sending.")
                return
            self.surface.scroll = 0
            self.submission = asyncio.create_task(self.steer_draft(text, run_id))
            return
        if self.pending is None or self.pending[0] != text:
            self.pending = (text, uuid4().hex)
        self.surface.scroll = 0
        self.admitting = True
        self.submission = asyncio.create_task(self.submit(*self.pending))

    def insert(self, text):
        self.draft.save_to_undo_stack()
        self.draft.insert_text(text)

    async def submit(self, text, request_id):
        content = text[1:] if text.startswith("//") else text
        message = self.transcript.add("user", content)
        self.transcript.pending_turn = message.turn
        self.notice = "Submitting…"
        self.dirty = True
        try:
            receipt = await self.session.submit(content, request_id)
        except AdmissionUnconfirmedError:
            self.transcript.discard(message)
            self.notice = (
                f"Admission unconfirmed ({request_id}) · Enter to retry the same draft"
            )
        except ServiceRecoveryRequiredError as error:
            self.transcript.discard(message)
            self.transcript.pending_turn = None
            self.pending = None
            await self.recover_draft(text, error)
        except Exception as error:
            self.transcript.discard(message)
            self.pending = None
            self.notice = exception_message(error)
        else:
            self.pending = None
            self.notice = receipt.error or ""
            self.transcript.bind_run(receipt.run_id, message.turn)
            if self.interrupt_after_admission and receipt.status in {
                "accepted",
                "running",
            }:
                self.request_interrupt(receipt.run_id)
            if self.draft.text == text:
                self.draft.reset()
                self.update_menu()
        finally:
            self.admitting = False
            self.interrupt_after_admission = False
            self.transcript.pending_turn = None
            self.submission = None
            self.dirty = True

    async def recover_draft(self, text, error):
        self.notice = exception_message(error)
        if text.strip().casefold() != "continue":
            self.notice += " · Type continue to resume or use /approvals"
            return
        try:
            resumed = await continue_latest_run(self)
        except Exception as recovery_error:
            self.notice = exception_message(recovery_error)
            return
        if resumed:
            self.notice = resumed
            if self.draft.text == text:
                self.draft.reset()
                self.update_menu()

    def request_interrupt(self, run_id):
        if self.interrupt_task is None and self.interrupting_run != run_id:
            self.interrupting_run = run_id
            self.interrupt_task = asyncio.create_task(
                self.interrupt(self.session, run_id)
            )

    async def interrupt(self, session, run_id):
        try:
            if not await session.interrupt(run_id) and self.session is session:
                self.interrupting_run = None
                self.flash("The run is no longer active.")
        except Exception as error:
            if self.session is session:
                self.interrupting_run = None
                self.flash(exception_message(error))
        finally:
            self.interrupt_task = None
            self.dirty = True

    async def steer_draft(self, text, run_id):
        content = text[1:] if text.startswith("//") else text
        self.steer_drains = {}
        try:
            notification_id = await self.session.steer(run_id, content)
        except SteerUnconfirmedError:
            self.flash("Steer delivery unconfirmed. Check the thread before resending.")
        except Exception as error:
            self.flash(exception_message(error))
        else:
            if notification_id not in self.transcript.inbox_receipts:
                if notification_id in self.steer_drains:
                    delivered_run, after = self.steer_drains[notification_id]
                    self.transcript.insert_steer(delivered_run, content, after=after)
                else:
                    self.pending_steers[notification_id] = run_id, content
            if self.draft.text == text:
                self.draft.reset()
                self.update_menu()
        finally:
            self.steer_drains = None
            self.submission = None
            self.dirty = True

    async def open_workspace(self, cwd):
        current = self.session.thread
        options = (
            {"account_name": self.session.account_name}
            if self.session.account_name
            else {}
        )
        await self.open_thread(
            agent_id=current.agent_id, cwd=cwd, model=current.model, **options
        )

    async def open_thread(self, **options):
        current = self.session
        thread = await current.client.open_thread(**options)
        if thread.thread_id == current.thread.thread_id:
            current.thread = thread
            return
        self.session = TerminalSession(
            current.client,
            thread,
            account_name=options.get("account_name"),
            local=current.local,
        )
        self.ready = False
        self.thread_missing = False
        self.pending = None
        self.approvals.reset()
        reconcile_approval_diff(self)
        self.pending_steers.clear()
        self.interrupting_run = None
        self.status_values.clear()
        self.current_snapshot = self.latest_event = None
        self.reset_panel()
        self.transcript = Transcript(
            self.registry.tool_formatters,
            tool_presenters=self.registry.tool_presenters,
            subagent_display=self.subagent_display,
        )
        self.live_diff = LiveDiff(self.session, self.transcript)
        self.surface.scroll = 0
        self.notify("Connecting…")
        self.session_changed.set()

    def open_login(self, argument):
        parts = argument.split()
        if len(parts) > 2:
            return "Usage: /login [PROVIDER [ACCOUNT]]"
        defaults = None
        if self.service_config is not None:
            defaults = load_service_manifest(
                self.service_config, cwd=self.service_cwd
            ).defaults
        account = (
            parts[1]
            if len(parts) == 2
            else self.session.account_name
            or (defaults.account if defaults else "default")
        )
        if not is_valid_account_name(account):
            return "Enter a valid account name."
        provider = (
            parts[0].lower()
            if parts
            else (self.session.thread.model or "").split("/", 1)[0]
        )
        providers = api_key_providers() | oauth_providers()
        if parts and provider not in providers:
            return f"Unsupported account provider: {provider}"
        accounts = Accounts(defaults.accounts_dir if defaults else None)
        self.login_dialog = LoginDialog(accounts, providers, account, provider)

    def login_key(self, key, data):
        dialog = self.login_dialog
        if key in {"escape", "ctrl-c", "ctrl-d"}:
            self.back_from_login(dialog, close=key != "escape")
        elif key == "ctrl-o" and dialog.step == "oauth" and dialog.url:
            self.surface.copy(dialog.url)
        elif self.submission is not None:
            return
        elif key == "enter":
            if dialog.advance():
                task = asyncio.create_task(self.authenticate(dialog, dialog.take_key()))
                self.submission = task
                task.add_done_callback(self.login_finished)
        elif dialog.step in {"account", "provider"} and key in {"up", "down"}:
            dialog.move(-1 if key == "up" else 1)
        elif dialog.step != "oauth":
            dialog.edit(key, data)

    def back_from_login(self, dialog, *, close):
        if dialog.busy:
            if dialog.step == "api_key":
                return
            self.submission.cancel()
            dialog.busy = False
        if close or not dialog.back():
            dialog.take_key()
            self.login_dialog = None

    async def authenticate(self, dialog, secret):
        provider = dialog.provider.provider
        try:
            if dialog.step == "api_key":
                await asyncio.to_thread(
                    dialog.accounts.set_api_key, provider, secret, dialog.account
                )
            else:
                await dialog.accounts.login(
                    provider,
                    account_name=dialog.account,
                    on_message=lambda line: self.login_output(dialog, line),
                )
        except Exception as error:
            dialog.error = exception_message(error)
            dialog.busy = False
        else:
            self.login_dialog = None
            self.transcript.add(
                "/login", f"Configured {provider} in account {dialog.account}"
            )
            self.surface.scroll = 0

    def login_output(self, dialog, line):
        dialog.add_output(line)
        self.dirty = True

    def login_finished(self, task):
        if self.submission is task:
            self.submission = None
        self.dirty = True

    async def observe(self):
        while True:
            session = self.session

            def current(callback, observed=session):
                def receive(*args):
                    if self.session is observed:
                        callback(*args)

                return receive

            watch = asyncio.create_task(
                session.observe(
                    current(self.snapshot),
                    current(self.event),
                    current(self.disconnected),
                    history=current(self.prepend_history),
                )
            )
            changed = asyncio.create_task(self.session_changed.wait())
            try:
                done, _ = await asyncio.wait(
                    (watch, changed), return_when=asyncio.FIRST_COMPLETED
                )
                if watch in done and not self.session_changed.is_set():
                    try:
                        watch.result()
                    except AgentServiceHTTPError as error:
                        if error.status_code != 404:
                            raise
                        self.thread_unavailable()
                        await changed
            finally:
                for task in (watch, changed):
                    task.cancel()
                await asyncio.gather(watch, changed, return_exceptions=True)
            self.session_changed.clear()

    def widget_rows(self, width):
        rows = []
        for run_id, text in self.pending_steers.values():
            label = (
                "Queued steer"
                if self.transcript.active_run_id == run_id
                else "Steer awaiting confirmation"
            )
            rows.append(f"{label} · {text}")
        context = self.context
        for name, render in self.registry.widgets.items():
            try:
                rows.extend(render(context, width))
            except Exception as error:
                rows.append(f"{name}: {exception_message(error)}")
        return rows

    def status_bars(self, now):
        bars = {"top": [], "bottom": []}
        self.next_status_refresh = inf
        context = self.context
        for name, field in self.registry.status_fields.items():
            value, refresh = self.status_values.get(name, ("", now))
            if now >= refresh:
                try:
                    value = field.render(context)
                    if not isinstance(value, str):
                        raise TypeError("status renderers must return a string")
                except Exception as error:
                    value = f"{name}: {exception_message(error)}"
                if field.interval is not None:
                    refresh = now + field.interval
                    self.status_values[name] = value, refresh
            if field.interval is not None:
                self.next_status_refresh = min(self.next_status_refresh, refresh)
            if value:
                bars[field.placement].append(value)
        return " · ".join(bars["top"]), " · ".join(bars["bottom"])

    async def paint(self):
        loop = asyncio.get_running_loop()
        previous_animation = ""
        while not self.closed.is_set():
            show_approval_notice(self)
            size = self.surface.dimensions()
            now = loop.time()
            active = (
                self.transcript.run_status == "Running"
                or self.notice == "Submitting…"
                or (
                    self.panel
                    and self.panel.current is self.directory.tab
                    and self.directory.activity.pending
                )
                or (
                    self.subagent_display != "hidden"
                    and any(
                        card.status == "running"
                        for card in self.transcript.subagents.values()
                    )
                )
            )
            animation = (
                _ANIMATION[int(now * 10) % len(_ANIMATION)]
                if active and self.picker is None
                else ""
            )
            if (
                self.dirty
                or self.surface.history_pending
                or (self.panel and self.panel.current.rendering)
                or (
                    self.panel
                    and any(
                        section.tab.rendering for section in self.panel.current.sections
                    )
                )
                or animation != previous_animation
                or size != self.surface.size
                or now >= min(self.next_status_refresh, self.flash_until)
            ):
                self.surface.paint(
                    self.transcript,
                    self.draft,
                    self.session.thread,
                    self.status(now),
                    size,
                    matches=self.matches,
                    selection=self.selection,
                    widgets=self.widget_rows(size[0]),
                    status_bars=self.status_bars(now),
                    wrap_status=bool(self.flash_notice),
                    picker=self.picker,
                    login=self.login_dialog,
                    panel=self.panel,
                    animation=animation,
                )
                previous_animation = animation
                self.dirty = False
                sample, self._frame_sample = self._frame_sample, None
                await self.surface.drain()
                if sample is not None:
                    kind, emitted, received = sample
                    drained = time()
                    _latency.debug(
                        "%s delivery_ms=%.2f tui_ms=%.2f total_ms=%.2f",
                        kind,
                        (received - emitted) * 1000,
                        (drained - received) * 1000,
                        (drained - emitted) * 1000,
                    )
                # Include drawing time in the frame budget.
                remaining = now + 1 / _MAX_FPS - loop.time()
                if remaining > 0:
                    await asyncio.sleep(remaining)
            try:
                async with asyncio.timeout_at(now + 1 / _IDLE_HZ):
                    await self._redraw.wait()
            except TimeoutError:
                pass

    async def run(self, source):
        keys = PromptKeys(source=source, feed=self.key, eof=self.closed.set)
        async with self.surface.opened():
            tasks = []
            try:
                keys.start()
                tasks = [
                    asyncio.create_task(self.paint()),
                    asyncio.create_task(self.observe()),
                    asyncio.create_task(self.watch_panels()),
                ]
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            finally:
                keys.stop()
                if self.submission is not None:
                    tasks.append(self.submission)
                if self.preview_task is not None:
                    tasks.append(self.preview_task)
                if self.interrupt_task is not None:
                    tasks.append(self.interrupt_task)
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)


async def run(options):
    if options.model is not None:
        if options.thread is not None:
            raise ValueError("--model selects a model for a new thread; omit --resume")
        validate_model_path(options.model)
    cwd = options.cwd.expanduser().resolve() if options.cwd else None
    preferences = load_config(options.mfx_config)
    client = await connect_local_service(
        config=options.config, runtime_dir=options.runtime_dir, cwd=cwd
    )
    try:
        thread = await client.open_thread(
            options.agent,
            thread_id=options.thread,
            cwd=cwd if options.thread else cwd or Path.cwd(),
            model=options.model,
            account_name=options.account_name if not options.thread else None,
            require_configured_model=options.model is not None,
        )
        session = TerminalSession(
            client, thread, account_name=options.account_name, local=True
        )
        app = App(
            session,
            Surface(
                sys.stdout,
                preferences.accent,
                panel_light=await asyncio.to_thread(prefer_light_panel),
            ),
            service_config=options.config or default_service_config_path(),
            service_cwd=cwd or Path.cwd(),
            mfx_config=options.mfx_config,
            subagent_display=preferences.subagents,
            auto_open_live=preferences.auto_open_live,
        )
        await load_extensions(app.registry, preferences.extensions)
        source = create_input()
        try:
            await app.run(source)
        finally:
            source.close()
        thread_id = None if app.thread_missing else app.session.thread.thread_id
        return thread_id, app.update_requested, app.session.account_name
    finally:
        await client.aclose()
