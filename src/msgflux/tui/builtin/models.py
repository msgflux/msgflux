"""Account and model selection backed by Agent Service discovery."""

from msgflux.runtime.service.http import AgentServiceHTTPError
from msgflux.tui.dialogs.choice_picker import ChoicePicker
from msgflux.tui.dialogs.effort_picker import EffortPicker
from msgflux.tui.dialogs.model_picker import AccountPicker, ModelPicker
from msgflux.utils.validation import validate_model_path


async def open_model_picker(app, argument):
    if argument:
        await _select_model(app, argument, app.session.account_name)
        return

    try:
        catalog = await app.session.client.model_accounts()
    except AgentServiceHTTPError as error:
        if error.status_code != 404:
            raise
        return (
            "Model selection requires restarting the Agent Service "
            "with this MFX version."
        )
    active = app.session.account_name or catalog.default

    async def choose_account(account):
        return await _pick_account_models(app, account)

    app.picker = AccountPicker(catalog, active, choose_account)


async def _pick_account_models(app, account):
    catalog = await app.session.client.account_model_catalog(account)
    if not catalog.providers:
        return f"No chat providers configured in {account}. Use /login to add one."

    async def pick_model(model):
        if model is None:
            _pick_manual_provider(app, account, catalog.providers)
        else:
            await _select_model(app, model, account)

    app.picker = ModelPicker(catalog, pick_model)


def _pick_manual_provider(app, account, providers):
    def pick_provider(provider):
        async def use_id(model):
            await _select_model(app, model, account)

        def typed_model(query):
            model = f"{provider}/{query}"
            try:
                validate_model_path(model)
            except ValueError:
                return None
            return f"Use {model}", model

        app.picker = ChoicePicker(
            f"{provider} · Enter model ID",
            (),
            use_id,
            command="/model",
            typed_choice=typed_model,
            hint="Type the provider's model ID · Enter select · Esc close",
        )

    app.picker = ChoicePicker(
        f"{account} · Select provider for manual entry",
        [(provider.id, provider.id) for provider in providers],
        pick_provider,
        command="/model",
    )


async def _select_model(app, model, account):
    validate_model_path(model)
    current = app.session.thread
    await app.open_thread(
        agent_id=current.agent_id,
        cwd=current.cwd,
        model=model,
        account_name=account,
        require_configured_model=True,
    )


async def open_effort_picker(app, argument, context):
    thread_id = context.thread.thread_id
    client = app.session.client

    async def choose(effort):
        status = await client.set_thread_reasoning_effort(thread_id, effort)
        current = status.current or "provider default"
        if status.pending is None:
            return f"Reasoning effort is {current}."
        update = (
            " · changing effort may affect cache reuse"
            if not status.native_update
            else ""
        )
        return f"Reasoning effort {status.pending} queued for the next prompt{update}."

    if argument:
        if argument.casefold() == "none":
            return "Choose a reasoning level with /effort."
        return await choose(argument)
    status = await client.thread_reasoning_effort(thread_id)
    current = status.current or "provider default"
    options = tuple(level for level in status.options if level.casefold() != "none")
    if not options:
        return (
            f"Reasoning effort: {current}. No levels are available for this model/API."
        )
    app.picker = EffortPicker(status, options, choose)
