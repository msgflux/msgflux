"""Browse native Git worktrees and start MFX threads in them."""

from shlex import split

from msgflux.runtime.service.git_worktrees import worktree_directory_name
from msgflux.runtime.service.http import AgentServiceHTTPError
from msgflux.tui.dialogs.choice_picker import ChoicePicker

_USAGE = "Usage: /worktree new BRANCH [DIRECTORY] [--from REF]"


def _creation_parameters(argument):
    action, *parameters = split(argument)
    if action != "new" or not parameters or parameters[0].startswith("-"):
        return None
    branch, *optional = parameters
    directory = None
    if optional and not optional[0].startswith("--"):
        directory, *optional = optional
    if not optional:
        return branch, directory, "HEAD"
    if len(optional) == 2 and optional[0] == "--from" and optional[1]:
        return branch, directory, optional[1]
    return None


async def _request(client, operation, thread_id, *args, **kwargs):
    try:
        return await operation(thread_id, *args, **kwargs)
    except AgentServiceHTTPError as error:
        if error.status_code != 404:
            raise
        if any(thread.thread_id == thread_id for thread in await client.threads()):
            raise ValueError(
                "This Agent Service does not support /worktree. "
                "Restart it from the current msgFlux checkout, then reopen MFX."
            ) from error
        raise


def setup(mfx, app):
    async def open_selection(path):
        if path is None:
            app.draft.text = "/worktree new "
            app.draft.cursor_position = len(app.draft.text)
            app.update_menu()
        else:
            await app.open_workspace(path)

    async def worktree(argument, context):
        client = app.session.client
        thread_id = context.thread.thread_id
        if not argument:
            choices = [("+ Create worktree", None)]
            inventory = await _request(client, client.list_worktrees, thread_id)
            for entry in inventory:
                if not entry.prunable:
                    branch = entry.branch or "Detached HEAD"
                    choices.append((f"{branch} · {entry.path}", entry.path))
            app.picker = ChoicePicker(
                "Git worktrees", choices, open_selection, command="/worktree"
            )
            return None

        parameters = _creation_parameters(argument)
        if parameters is None:
            return _USAGE
        branch, directory, base = parameters
        created = await _request(
            client,
            client.create_worktree,
            thread_id,
            branch,
            base=base,
            directory=worktree_directory_name(branch, directory),
        )
        await app.open_workspace(created.path)
        return None

    mfx.register_command(
        "worktree", worktree, description="Browse or create a Git worktree"
    )
