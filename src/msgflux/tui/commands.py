"""Built-in commands registered through the same API as extensions."""

from msgflux.utils.errors import exception_message


def register_commands(registry, app):
    def help_command(_argument, _context):
        return "\n".join(
            f"/{item.name}  {item.description}" for item in registry.commands.values()
        )

    def status(_argument, context):
        thread = context.thread
        model = thread.model or "default model"
        return f"{thread.agent_id} · {model}\n{thread.thread_id}\n{thread.cwd or ''}"

    def clear(_argument, _context):
        app.transcript.messages.clear()
        app.surface.scroll = 0

    def quit_command(_argument, _context):
        app.closed.set()

    for name, handler, description in (
        ("help", help_command, "List commands"),
        ("status", status, "Show thread, model and workspace"),
        ("clear", clear, "Clear the visible transcript"),
        *_service_commands(app),
        ("quit", quit_command, "Detach from the service"),
    ):
        registry.register_command(
            name, handler, description=description, requires_argument=name == "thread"
        )


def _service_commands(app):
    async def threads(_argument, _context):
        return (
            "\n".join(
                f"{thread.thread_id}  {thread.agent_id}  {thread.cwd or ''}"
                for thread in await app.session.client.threads()
            )
            or "No threads"
        )

    async def agents(_argument, _context):
        return "\n".join(await app.session.client.agents())

    async def thread(argument, _context):
        if not argument:
            return "Usage: /thread THREAD_ID"
        client = app.session.client
        available = await client.threads()
        if not any(item.thread_id == argument for item in available):
            return f"Unknown thread {argument}"
        await app.open_thread(thread_id=argument)

    async def new(argument, context):
        current = context.thread
        await app.open_thread(
            agent_id=argument or current.agent_id,
            cwd=current.cwd,
            model=current.model if not argument else None,
        )

    async def model(argument, context):
        if not argument:
            return context.thread.model or "Default model"
        current = context.thread
        await app.open_thread(
            agent_id=current.agent_id, cwd=current.cwd, model=argument
        )

    return (
        ("threads", threads, "List service threads"),
        ("thread", thread, "Attach to a thread by ID"),
        ("agents", agents, "List configured agents"),
        ("new", new, "Start a new thread, optionally with an agent"),
        ("model", model, "Show the model or start a thread with another model"),
    )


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
