"""Check for a release before handing off to the CLI updater."""

import asyncio

from packaging.version import Version

from msgflux._private.updates import latest_version, selected_index, tool_installation
from msgflux.version import __version__


def _check_update():
    installed = Version(__version__)
    target = latest_version(
        prereleases=installed.is_prerelease, index_url=selected_index(None)
    )
    if Version(target) <= installed:
        return f"msgflux {installed} is up to date (latest: {target})."
    tool_installation()
    return None


async def request_update(app, argument, _context):
    if argument:
        return "Usage: /update"

    checking = "Checking for updates…"
    app.notify(checking)
    try:
        if message := await asyncio.to_thread(_check_update):
            return message
        active = await app.session.client.active_runs()
        if active:
            return (
                f"AgentService has {len(active)} active run(s). "
                "Wait for them to finish, then retry /update."
            )
    finally:
        if app.notice == checking:
            app.notify("")

    app.update_requested = True
    app.closed.set()
    return None
