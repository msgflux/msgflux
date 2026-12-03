"""Inspect and change the current thread's workspace permissions."""

from msgflux.coding.config import workspace_coding_permissions
from msgflux.runtime.service import ServiceConflictError
from msgflux.tui.dialogs.choice_picker import ChoicePicker

_PRESETS = ("read-only", "full-access")


def _describe_policy(policy):
    grants = ", ".join(policy.permissions) or "none"
    lines = [
        f"Effective permissions · revision {policy.revision}",
        grants,
        *(f"{grant.action} · {grant.resource}" for grant in policy.resources),
        f"Approval policy: {policy.approval_policy}",
    ]
    return "\n".join(lines)


def setup(mfx, app):
    async def permissions(argument, context):
        if argument and argument not in _PRESETS:
            return "Usage: /permissions [read-only | full-access]"

        client = app.session.client
        thread_id = context.thread.thread_id
        policy = await client.workspace_policy(thread_id)

        async def select(preset):
            if preset is None:
                return _describe_policy(policy)
            try:
                updated = await client.update_workspace_policy(
                    thread_id, permissions=preset, expected_revision=policy.revision
                )
            except ServiceConflictError:
                return "Workspace policy changed. Reopen /permissions to review it."
            return _describe_policy(updated)

        if argument:
            return await select(argument)

        capabilities = workspace_coding_permissions(policy.permission_set())
        summary = ", ".join(capabilities) or "no standard grants"
        app.picker = ChoicePicker(
            f"Workspace permissions · {summary}",
            (
                ("Show effective permissions", None),
                ("read-only · read and list files", "read-only"),
                (
                    "full-access · use all permissions allowed by the host",
                    "full-access",
                ),
            ),
            select,
            command="/permissions",
        )
        return None

    mfx.register_command(
        "permissions",
        permissions,
        description="Show or change workspace permissions for this thread",
        complete=lambda _argument, _context: _PRESETS,
    )
