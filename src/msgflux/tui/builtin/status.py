"""Summarize the current MFX thread using the Agent Service's live metadata."""

import asyncio

from msgflux.coding.config import coding_permission_set, workspace_coding_permissions
from msgflux.runtime.service.http import AgentServiceHTTPError
from msgflux.runtime.service.records import AgentInspection, ThreadStatus
from msgflux.runtime.workspace.policy import WorkspacePolicy
from msgflux.version import __version__


async def _optional(call, argument):
    try:
        return await call(argument)
    except AgentServiceHTTPError as error:
        if error.status_code != 404:
            raise
        return None


async def _thread_status(client, thread):
    status = await _optional(client.thread_status, thread.thread_id)
    if isinstance(status, ThreadStatus):
        return status

    inspection, policy = await asyncio.gather(
        _optional(client.inspect_agent, thread.agent_id),
        _optional(client.workspace_policy, thread.thread_id),
    )
    if not isinstance(inspection, AgentInspection):
        inspection = None
    configuration = inspection.configuration if inspection is not None else None
    path = thread.model or (configuration.model if configuration is not None else None)
    provider, _, model_id = (path or "").partition("/")
    return ThreadStatus(
        thread.thread_id,
        inspection.account_name if inspection is not None else "Unavailable",
        provider=provider or None,
        model_id=model_id or None,
        policy=policy if isinstance(policy, WorkspacePolicy) else None,
    )


def _permissions(policy):
    if policy is None:
        return "Unavailable"
    capabilities = workspace_coding_permissions(policy.permission_set())
    standard_grants = coding_permission_set(capabilities).grants
    grants = ", ".join(
        (
            *capabilities,
            *(grant for grant in policy.permissions if grant not in standard_grants),
        )
    )
    if policy.resources:
        count = len(policy.resources)
        extra = f"{count} resource grant{'s' if count != 1 else ''}"
        grants = f"{grants}, {extra}" if grants else extra
    return f"{grants or 'None'} · approvals {policy.approval_policy}"


def _context_window(usage, capacity):
    if usage is None or usage.input_tokens is None:
        return f"Usage unavailable / {capacity:,} tokens" if capacity else "Unavailable"
    used = usage.input_tokens + (usage.output_tokens or 0)
    limit = f" / {capacity:,}" if capacity else ""
    label = "input tokens" if usage.output_tokens is None else "tokens"
    return f"{used:,}{limit} {label} · last model call"


async def show_status(app, _argument, context):
    session = app.session
    thread = context.thread
    status = await _thread_status(session.client, thread)
    model = status.model_id or "Unavailable"
    effort = status.reasoning_effort or "unavailable"
    location = "Local" if session.local else "Remote"
    account = status.active_account or session.account_name or status.default_account
    fields = (
        ("Server", location),
        ("Model", f"{model} · reasoning {effort}"),
        ("Provider", status.provider or "Unavailable"),
        ("Account", account),
        ("Permissions", _permissions(status.policy)),
        ("Thread ID", thread.thread_id),
        (
            "Context window",
            _context_window(app.transcript.context_usage, status.context_capacity),
        ),
        ("Agent", thread.agent_id),
        ("Workspace", thread.cwd or "Unavailable"),
    )
    width = max(len(label) for label, _ in fields)
    return "\n".join(
        (
            f"MFX (v{__version__})",
            *(f"{label:<{width}}  {value}" for label, value in fields),
        )
    )
