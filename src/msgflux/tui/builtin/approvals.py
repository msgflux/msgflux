"""Review the service's pending tool approvals and submit explicit decisions."""

import asyncio
from dataclasses import dataclass, replace

from msgflux.runtime.approvals.records import MAX_APPROVAL_FEEDBACK_LENGTH
from msgflux.runtime.service import ServiceBusyError, ServiceRecoveryRequiredError
from msgflux.runtime.service.http import AgentServiceHTTPError
from msgflux.tui.dialogs.choice_picker import ChoicePicker
from msgflux.tui.panels import PanelContent, PanelTab
from msgflux.tui.rendering.approval_diff import ProgressiveDiff
from msgflux.tui.rendering.markdown import one_line
from msgflux.tui.subagents import agent_path, is_subagent
from msgflux.utils.errors import exception_message


@dataclass(frozen=True)
class ApprovalTarget:
    run_id: str
    request_id: str
    agent: str
    tool: str
    status: str = "pending"
    nested: bool = False

    @property
    def label(self):
        return f"{self.agent} · {self.tool}"


class ApprovalPicker(ChoicePicker):
    def __init__(
        self, title, choices, handler, *, typed_choice=None, hint=None, diff_key=None
    ):
        self.diff_key = diff_key
        super().__init__(
            title,
            choices,
            handler,
            command="/approvals",
            typed_choice=typed_choice,
            hint=hint,
        )


class Approvals:
    def __init__(self):
        self.requests: dict[str, ApprovalTarget] = {}
        self.presented: set[str] = set()
        self.continuation_presented: set[str] = set()

    def reset(self):
        self.requests.clear()
        self.presented.clear()
        self.continuation_presented.clear()

    def next_notice(self):
        return next(
            (
                target
                for target in self.requests.values()
                if target.status == "pending"
                and target.request_id not in self.presented
            ),
            None,
        )

    def resumable(self):
        waiting = {
            item.run_id for item in self.requests.values() if item.status == "pending"
        }
        return {
            item.run_id: item.agent
            for item in self.requests.values()
            if item.run_id not in waiting and item.status in {"approved", "denied"}
        }

    def remove_run(self, run_id):
        self.requests = {
            key: target
            for key, target in self.requests.items()
            if target.run_id != run_id
        }

    def restore(self, records):
        self.requests.clear()
        for item in records:
            binding = item.get("binding", {})
            request_id, run_id = item.get("request_id"), binding.get("run_id")
            if request_id and run_id:
                self.requests[request_id] = ApprovalTarget(
                    run_id,
                    request_id,
                    binding.get("namespace") or "Agent",
                    binding.get("tool_name") or "Tool",
                    item.get("status", "pending"),
                )

    def observe(self, event):
        request_id = event.data.get("request_id")
        if event.type == "tool.approval_required" and request_id and event.run_id:
            sources = agent_path(event.source_path)
            agent = sources[-1] if sources else event.data.get("namespace") or "Agent"
            target = ApprovalTarget(
                event.run_id,
                request_id,
                agent,
                event.data.get("tool_name") or "Tool",
                nested=is_subagent(event.run_id, event.source_path, event.data),
            )
            self.requests.setdefault(request_id, target)
        elif event.type == "tool.approval_resolved" and request_id in self.requests:
            self.record_decision(request_id, event.data.get("status", "resolved"))
        elif (
            event.type in {"run.start", "run.resume"}
            and event.run_id in self.resumable()
        ):
            self.remove_run(event.run_id)

    def record_decision(self, request_id, status):
        if target := self.requests.get(request_id):
            self.requests[request_id] = replace(target, status=status)


def reconcile_approval_diff(app):
    """Dismiss previews whose request is no longer pending on this attachment."""
    for tab in tuple(app.panel.tabs):
        prefix, _, request_id = tab.key.partition(":")
        if prefix != "approval":
            continue
        target = app.approvals.requests.get(request_id)
        if target is None or target.status != "pending":
            picker = app.picker
            if isinstance(picker, ApprovalPicker) and picker.diff_key == tab.key:
                app.close_picker()
            close_approval_diff(app, tab.key)


def show_approval_notice(app):
    if (
        app.picker is not None
        or app.login_dialog is not None
        or app.submission is not None
    ):
        return
    target = app.approvals.next_notice()
    if target is not None:
        app.approvals.presented.add(target.request_id)
        _open_live_review(app, target)
        return
    for run_id, agent in app.approvals.resumable().items():
        if run_id not in app.approvals.continuation_presented:
            service = app.session
            app.approvals.continuation_presented.add(run_id)
            app.submission = asyncio.create_task(
                app.run_action(_resume_reviewed, app, service, run_id, agent)
            )
            return


def _open_live_review(app, target):
    service = app.session
    loading = ApprovalPicker(
        f"Approval required · {target.label}",
        (),
        lambda _value: None,
        hint="Loading review · Esc defer",
    )
    app.picker = loading
    app.dirty = True

    async def load():
        try:
            return await _review(app, service, target, loading=loading)
        finally:
            if app.picker is loading:
                app.close_picker()

    app.submission = asyncio.create_task(app.run_action(load, label="/approvals"))


async def open_approvals(app, _argument, _context):
    service = app.session
    targets = tuple(app.approvals.requests.values())
    pending = [item for item in targets if item.status == "pending"]
    choices = [
        (f"Review {item.label} · {item.request_id[:8]}", item) for item in pending
    ]
    resumable = app.approvals.resumable()
    choices.extend((f"Continue {agent}", run_id) for run_id, agent in resumable.items())
    if not choices:
        if any(item.status == "expired" for item in targets):
            return (
                "The approval expired. Use /new to request the change in a new thread."
            )
        return await _offer_recovery(app, service)

    async def select(value):
        if isinstance(value, str):
            return await _continue_run(app, service, value)
        return await _review(app, service, value)

    app.picker = ApprovalPicker("Tool approvals", choices, select)


async def _offer_recovery(app, service):
    if latest := await _latest_recoverable_run(service):
        _show_continue(app, service, latest.run_id, f"Latest run · {latest.status}")
        return
    return "No approvals awaiting review or continuation."


async def continue_latest_run(app):
    service = app.session
    latest = await _latest_recoverable_run(service)
    if latest is None:
        return None
    if any(item.status == "pending" for item in app.approvals.requests.values()):
        raise ServiceRecoveryRequiredError("Review pending approvals with /approvals.")
    return await _continue_run(app, service, latest.run_id)


async def _latest_recoverable_run(service):
    try:
        latest = await service.client.thread_result(service.thread.thread_id)
    except AgentServiceHTTPError as error:
        if error.status_code != 404:
            raise
    else:
        if latest.status in {"paused", "failed"}:
            return latest
    return None


async def _resume_reviewed(app, service, run_id, agent):
    """Resume a decided batch and offer recovery if admission cannot finish."""
    app.approvals.continuation_presented.add(run_id)
    try:
        for attempt in range(8):
            try:
                await _continue_run(app, service, run_id)
                return
            except ServiceBusyError:
                if attempt == 7:
                    raise
                await asyncio.sleep(0.125)
    except Exception as error:
        app.notify(f"Could not resume: {exception_message(error)}")
        _show_continue(app, service, run_id, agent)


async def _continue_run(app, service, run_id):
    await service.client.resume_checkpoint(service.thread.thread_id, run_id)
    app.approvals.remove_run(run_id)
    return "Continuation requested."


def _show_continue(app, service, run_id, agent):
    app.approvals.continuation_presented.add(run_id)

    async def select(continue_run):
        if continue_run:
            return await _continue_run(app, service, run_id)

    app.picker = ApprovalPicker(
        f"Resume · {agent}",
        (("Continue run", True), ("Later", False)),
        select,
        hint="Enter select · Esc defer · /approvals to reopen",
    )


async def _review(app, service, target, *, loading=None):
    thread_id = service.thread.thread_id
    try:
        reviews = await service.client.approval_reviews(thread_id, target.run_id)
    except AgentServiceHTTPError as error:
        if not target.nested or error.status_code != 404:
            raise
        return (
            "The Agent Service cannot review this child run from the current session."
        )
    if loading is not None and app.picker is not loading:
        return
    for item in reviews:
        app.approvals.requests[item.request_id] = replace(
            target, request_id=item.request_id, tool=item.tool_name, status=item.status
        )
    review = next(
        (item for item in reviews if item.request_id == target.request_id), None
    )
    if review is None:
        await _refresh(app, service)
        return "Approval is no longer reviewable for this run."
    if review.status != "pending":
        if target.run_id in app.approvals.resumable():
            await _resume_reviewed(app, service, target.run_id, target.agent)
            return
        return f"Approval is already {review.status}."

    _show_review(app, service, target, review)


def _show_review(app, service, target, review):
    thread_id = service.thread.thread_id
    diff_key = _show_diff(app, target, review.diff) if review.diff else None

    async def decide(approved, feedback=None):
        close_approval_diff(app, diff_key)
        result = await service.client.decide_approval(
            thread_id,
            target.run_id,
            review.request_id,
            approved=approved,
            expected_revision=review.revision,
            feedback=feedback,
        )
        app.approvals.record_decision(review.request_id, result.status)
        if target.run_id in app.approvals.resumable():
            await _resume_reviewed(app, service, target.run_id, target.agent)
        else:
            pending = next(
                (
                    item
                    for item in app.approvals.requests.values()
                    if item.run_id == target.run_id and item.status == "pending"
                ),
                None,
            )
            if pending is not None:
                app.approvals.presented.add(pending.request_id)
                return await _review(app, service, pending)

    async def select(choice):
        if choice is None:
            close_approval_diff(app, diff_key)
            return
        approved, with_feedback = choice
        if not with_feedback:
            return await decide(approved)

        async def submit(feedback):
            return await decide(approved, feedback)

        def typed(text):
            if text.strip() and len(text) <= MAX_APPROVAL_FEEDBACK_LENGTH:
                return "Submit decision with feedback", text

        app.picker = ApprovalPicker(
            f"{'Approve' if approved else 'Deny'} · {target.label}",
            (),
            submit,
            typed_choice=typed,
            hint="Type feedback · Enter submit · Esc defer",
            diff_key=diff_key,
        )

    choices = [
        ("Approve", (True, False)),
        ("Approve with feedback", (True, True)),
        ("Deny", (False, False)),
        ("Deny with feedback", (False, True)),
        ("Later", None),
    ]
    app.picker = ApprovalPicker(target.label, choices, select, diff_key=diff_key)


async def _refresh(app, service):
    snapshot = await service.client.snapshot(service.thread.thread_id)
    app.approvals.restore(snapshot.approvals)


def close_approval_diff(app, key):
    if key is not None and app.panel.close_key(key):
        if app.surface is not None:
            app.surface.invalidate()
        app.dirty = True


def _show_diff(app, target, diff):
    key = f"approval:{target.request_id}"
    preview = ProgressiveDiff(diff)

    def render(width, _accent):
        rows, tab.rendering = preview.rows(max(1, width))
        return PanelContent(
            rows,
            heading=one_line(target.label),
            status="Rendering diff…" if tab.rendering else "",
        )

    tab = PanelTab(key, "Approval diff", render, area="changes")
    app.panel.preview(tab)
    return key
