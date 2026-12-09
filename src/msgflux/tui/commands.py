"""Built-in commands registered through the same API as extensions."""

from functools import partial
from pathlib import Path

from msgflux.runtime.service.http import AgentServiceHTTPError
from msgflux.tui.builtin.approvals import open_approvals
from msgflux.tui.builtin.models import open_effort_picker, open_model_picker
from msgflux.tui.builtin.preferences import open_config
from msgflux.tui.builtin.review import open_diff
from msgflux.tui.builtin.status import show_status
from msgflux.tui.builtin.update import request_update
from msgflux.tui.dialogs.choice_picker import ChoicePicker
from msgflux.tui.panels import PANEL_AREAS
from msgflux.tui.terminal.clipboard import copy_to_system
from msgflux.utils.errors import exception_message


def register_commands(registry, app):
    def help_command(_argument, _context):
        return "\n".join(
            f"/{item.name}  {item.description}" for item in registry.commands.values()
        )

    def usage(_argument, _context):
        latest = _usage_text(app.transcript.usage)
        tokens = app.transcript.reported_usage.summary()
        total = f"\nReported while attached: {tokens}" if tokens else ""
        return latest + total

    def clear(_argument, _context):
        app.transcript.clear(preserve_changes=True)
        app.surface.scroll = 0

    def quit_command(_argument, _context):
        app.closed.set()

    async def extensions(_argument, context):
        return await _extensions_text(app.session.client, context.thread)

    def login(argument, _context):
        return app.open_login(argument)

    fold = _fold_command(app)

    async def copy_answer(_argument, _context):
        await _copy_answer(app)

    registry.register_shortcut("ctrl-o", lambda context: copy_answer("", context))
    registry.register_shortcut("ctrl-t", lambda context: fold("", context))
    registry.register_shortcut(
        "ctrl-p", lambda context: _panel_command(app, "", context)
    )
    for name, handler, description in (
        ("help", help_command, "List commands"),
        ("status", partial(show_status, app), "Show model, access and context usage"),
        ("clear", clear, "Clear the visible transcript"),
        ("fold", fold, "Collapse or expand a turn, optionally by number"),
        ("copy", copy_answer, "Copy the latest assistant response"),
        ("panel", partial(_panel_command, app), "Open or close the side panel"),
        (
            "diff",
            partial(open_diff, app),
            "Review workspace or session changes in the side panel",
        ),
        ("usage", usage, "Show tokens and cache for the latest model call"),
        ("extensions", extensions, "Show enabled extensions for this thread"),
        *_service_commands(app),
        ("config", partial(open_config, app), "Set terminal display preferences"),
        ("approvals", partial(open_approvals, app), "Review pending tool approvals"),
        ("login", login, "Authenticate a provider in a local account"),
        ("update", partial(request_update, app), "Check for and apply updates"),
        ("title", partial(_set_title, app), "Show or change the terminal title"),
        ("delete", partial(_delete_thread, app), "Delete the current session"),
        ("exit", quit_command, "Detach from the service (quit)"),
        ("quit", quit_command, "Alias for /exit"),
    ):
        registry.register_command(name, handler, description=description)
    resume = registry.commands["resume"].handler
    registry.register_shortcut("ctrl-r", lambda context: resume("", context))


def _panel_command(app, argument, _context):
    area = argument.casefold()
    if area and area not in PANEL_AREAS:
        return "Usage: /panel [files|changes|outputs]"
    if app.panel and not area:
        app.hide_panel()
    else:
        app.select_panel_area(area or app.panel.area)


async def _set_title(app, argument, context):
    thread = context.thread
    if not argument:
        return thread.title or "No title set. Use /title TEXT to set one."
    title = None if argument == "--clear" else argument
    session = app.session
    try:
        session.thread = await session.client.set_thread_title(thread.thread_id, title)
    except AgentServiceHTTPError as error:
        if error.status_code != 404:
            raise
        return (
            "Thread title unavailable. Restart the Agent Service with this MFX version."
        )
    return session.thread.title or "Thread title cleared."


def _delete_thread(app, argument, context):
    if argument:
        return "Usage: /delete"
    thread = context.thread

    async def select(confirmed):
        if not confirmed:
            return None
        await app.session.client.delete_thread(thread.thread_id)
        app.thread_unavailable()
        await app.open_workspace(thread.cwd)
        return "Session deleted. A new session is open."

    app.picker = ChoicePicker(
        f"Delete session · {thread.title or thread.thread_id}",
        (("Cancel", False), ("Delete session", True)),
        select,
        command="/delete",
    )
    return None


async def _copy_answer(app):
    answer = app.transcript.latest_answer()
    if not answer:
        app.flash("No answer to copy.")
    else:
        await copy_text(app, answer, "Copied the latest answer.")


async def copy_text(app, text, confirmation):
    if await copy_to_system(text):
        app.flash(confirmation)
    else:
        app.surface.copy(text)
        app.flash("Clipboard request sent to the terminal.")


def _fold_command(app):
    def fold(argument, _context):
        try:
            number = int(argument) - app.transcript.earlier_turns if argument else None
        except ValueError:
            return "Usage: /fold [TURN_NUMBER]"
        if not app.transcript.fold(number):
            return "No matching turn in the transcript."
        return None

    return fold


def _usage_text(usage):
    if usage is None:
        return "Token usage is unavailable for this thread."
    summary = usage.summary()
    if usage.cached_tokens is not None:
        summary += f" · Cached input {usage.cached_tokens:,}"
    else:
        summary += " · Cache unavailable"
    return f"Latest reported model usage\n{summary}"


async def _extensions_text(client, thread):
    try:
        extensions = await client.thread_extensions(thread.thread_id)
    except AgentServiceHTTPError as error:
        if error.status_code != 404:
            raise
    else:
        names = "\n".join(extensions)
        return f"Enabled extensions for {thread.agent_id}\n{names or 'None'}"

    agent = await client.inspect_agent(thread.agent_id)
    configuration = agent.configuration
    if configuration is None or configuration.extensions is None:
        return f"{agent.agent_id}: extension configuration is unavailable."
    names = "\n".join(configuration.extensions)
    return f"Extensions configured for {agent.agent_id}\n{names or 'None'}"


def _service_commands(app):
    async def agents(_argument, _context):
        return "\n".join(await app.session.client.agents())

    async def resume(argument, _context):
        if not argument:
            listing = await app.session.client.thread_previews()
            if not listing.threads:
                return "No threads"
            app.show_threads(listing.threads, listing.previews)
            return None
        available = await app.session.client.threads()
        if not any(item.thread_id == argument for item in available):
            return f"Unknown thread {argument}"
        await app.open_thread(thread_id=argument)
        return None

    async def new(argument, context):
        current = context.thread
        cwd = current.cwd
        if argument:
            cwd = _new_thread_directory(argument, current.cwd or app.service_cwd)
        await app.open_workspace(cwd)

    async def model(argument, _context):
        return await open_model_picker(app, argument)

    return (
        ("resume", resume, "Browse or reopen a thread"),
        ("agents", agents, "List configured agents"),
        ("new", new, "Start a new thread, optionally in another directory"),
        ("model", model, "Choose an account and model for a new thread"),
        (
            "effort",
            partial(open_effort_picker, app),
            "Change reasoning effort for this thread",
        ),
    )


def _new_thread_directory(argument, base):
    if len(argument) >= 2 and argument[0] in {"'", '"'} and argument[-1] == argument[0]:
        argument = argument[1:-1]
        if not argument:
            raise ValueError("Specify a directory after /new.")
    target = Path(argument).expanduser()
    if not target.is_absolute():
        target = (Path(base) if base else Path.cwd()) / target
    try:
        directory = target.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Cannot open directory {target}: {error}") from error
    if not directory.is_dir():
        raise ValueError(f"Not a directory: {directory}")
    return directory


def suggestions(text, registry, context):
    if not text.startswith("/") or text.startswith("//") or "\n" in text:
        return ()
    name, separator, argument = text[1:].partition(" ")
    if not separator:
        return tuple(
            (f"/{command.name} ", command.description)
            for command in sorted(
                registry.commands.values(), key=lambda item: item.name != name
            )
            if command.name.startswith(name)
        )
    command = registry.commands.get(name)
    if command is None or command.complete is None:
        return ()
    try:
        return tuple(
            (f"/{name} {value}", "")
            for value in command.complete(argument, context)
            if value.startswith(argument)
        )
    except Exception as error:
        context.notify(exception_message(error))
        return ()
