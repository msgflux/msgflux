"""Local coding-agent session factory used by the trusted service manifest."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from hashlib import sha256
from pathlib import Path
from typing import Any

import msgspec

from msgflux.coding.checkpoints import CodingCheckpointExtension
from msgflux.coding.config import (
    CodingAgentCatalog,
    CodingAgentOptions,
    CodingPermission,
    _resolve_coding_agent_dir,
    coding_permission_set,
    coding_tool_allowed,
    resolve_coding_agent_options,
    validate_coding_catalog,
    workspace_coding_permissions,
)
from msgflux.coding.model_selection import CodingModelSelection
from msgflux.coding.presets import get_coding_preset
from msgflux.coding.prompts import system_prompt
from msgflux.models.gateway import ModelGateway
from msgflux.nn.extensions.discovery import AgentExtensionCatalog
from msgflux.nn.extensions.installation import AgentExtensionInstallation
from msgflux.nn.modules.agent import Agent
from msgflux.runtime.isolation import SandboxRequirements
from msgflux.runtime.service import AgentSession, ServiceThread
from msgflux.runtime.workspace.api import AgentWorkspace
from msgflux.runtime.workspace.local import LocalWorkspaceBackend
from msgflux.runtime.workspace.registry import SQLiteWorkspaceRegistry
from msgflux.tools.builtin import (
    AgentTool,
    ApplyPatchTool,
    BashTool,
    DeleteTool,
    EditTool,
    ReadFileTool,
    SendParentMessageTool,
    SendUserMessageTool,
    WebFetchTool,
    WebSearchTool,
    WriteTool,
)
from msgflux.tools.builtin.workspace_query import GlobTool, GrepTool, LsTool
from msgflux.tools.handles import ToolLibraryHandle

_TOOL_FACTORIES: dict[str, Callable[[], Any]] = {
    "bash": BashTool,
    "read": ReadFileTool,
    "write": WriteTool,
    "edit": EditTool,
    "delete": DeleteTool,
    "apply_patch": ApplyPatchTool,
    "ls": LsTool,
    "glob": GlobTool,
    "grep": GrepTool,
    "web_fetch": WebFetchTool,
    "web_search": WebSearchTool,
}


def _tool_instances(
    active: tuple[str, ...],
    deferred: tuple[str, ...],
    *,
    owned_resources: list[Any],
    supports_vision: bool,
) -> list[Any]:
    tools: list[Any] = []
    for name, is_deferred in (
        *((name, False) for name in active),
        *((name, True) for name in deferred),
    ):
        instance = (
            ReadFileTool(supports_vision=supports_vision)
            if name == "read"
            else _TOOL_FACTORIES[name]()
        )
        if callable(getattr(instance, "aclose", None)) or callable(
            getattr(instance, "close", None)
        ):
            owned_resources.append(instance)
        else:
            owned_resources.extend(
                resource
                for resource in (
                    getattr(instance, "model", None),
                    getattr(instance, "retriever", None),
                )
                if resource is not None
            )
        config = dict(
            getattr(instance, "tool_config", getattr(type(instance), "tool_config", {}))
        )
        config["defer_loading"] = is_deferred
        if name == "bash":
            config["allow_background"] = True
        instance.tool_config = config
        tools.append(instance)
    return tools


def _load_prompt(
    options: CodingAgentOptions,
    *,
    working_directory: Path,
    config_path: Path,
    interactive: bool,
    permissions: tuple[CodingPermission, ...],
) -> str:
    custom_instructions = options.instructions
    if options.prompt_file is not None:
        try:
            custom_instructions = options.prompt_file.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(
                f"Unable to read prompt_file for agent {options.agent_id!r} "
                f"from {config_path}: {exc}"
            ) from exc
    return system_prompt(
        str(working_directory),
        agent_name=options.agent_id,
        interactive=interactive,
        permissions=permissions,
        custom_instructions=custom_instructions,
    )


async def _close_resources(
    resources: tuple[Any, ...], workspace: AgentWorkspace
) -> None:
    seen: set[int] = set()
    errors = []
    for resource in (*reversed(resources), workspace):
        if resource is None or id(resource) in seen:
            continue
        seen.add(id(resource))
        close = getattr(resource, "aclose", None)
        if callable(close):
            try:
                result = close()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                errors.append(exc)
            continue
        close = getattr(resource, "close", None)
        if callable(close):
            try:
                result = close()
                if inspect.isawaitable(result):
                    await result
            except Exception as exc:
                errors.append(exc)
    if errors:
        raise ExceptionGroup("Coding-agent resource cleanup failed", errors)


def create_coding_session_factory(
    *,
    options: CodingAgentOptions,
    catalog: CodingAgentCatalog,
    config_path: Path,
    runtime_dir: Path,
    agent_dir: Path | None = None,
    accounts=None,
    extension_catalog: AgentExtensionCatalog | None = None,
) -> Callable[[ServiceThread], Awaitable[AgentSession]]:
    """Create a lazy, per-thread AgentSession factory for a coding entry."""
    if not isinstance(options, CodingAgentOptions):
        raise TypeError("options must be CodingAgentOptions")
    if not isinstance(catalog, CodingAgentCatalog):
        raise TypeError("catalog must be CodingAgentCatalog")
    if options.agent_id not in catalog.agents:
        raise ValueError(f"Coding catalog lacks entry {options.agent_id!r}")
    validate_coding_catalog(catalog)
    config_path = Path(config_path).expanduser().resolve()
    runtime_dir = Path(runtime_dir).expanduser().resolve()
    agent_dir = _resolve_coding_agent_dir(runtime_dir, agent_dir)
    builder = _CodingSessionBuilder(
        options=options,
        catalog=catalog,
        config_path=config_path,
        runtime_dir=runtime_dir,
        agent_dir=agent_dir,
        accounts=accounts,
        extension_catalog=extension_catalog,
    )
    return builder.create_session


class _CodingSessionBuilder:
    def __init__(
        self,
        *,
        options: CodingAgentOptions,
        catalog: CodingAgentCatalog,
        config_path: Path,
        runtime_dir: Path,
        agent_dir: Path,
        accounts=None,
        extension_catalog: AgentExtensionCatalog | None = None,
    ) -> None:
        self.options = options
        self.catalog = catalog
        self.config_path = config_path
        self.runtime_dir = runtime_dir
        self.agent_dir = agent_dir
        self.accounts = accounts
        self.extension_catalog = extension_catalog or AgentExtensionCatalog()
        for entry in catalog.agents.values():
            for name in entry.extensions:
                self.extension_catalog.resolve(name)

    async def create_session(self, thread: ServiceThread) -> AgentSession:
        if not isinstance(thread, ServiceThread):
            raise TypeError("thread must be ServiceThread")
        working_directory = Path(thread.cwd or Path.cwd()).expanduser().resolve()
        registry = SQLiteWorkspaceRegistry(self.runtime_dir / "workspaces.sqlite3")
        try:
            workspace = await AgentWorkspace.open(
                LocalWorkspaceBackend(
                    working_directory, registry=registry, allow_processes=True
                ),
                f"coding-{sha256(thread.thread_id.encode()).hexdigest()}",
                permissions=coding_permission_set(self.options.permissions),
                requirements=SandboxRequirements(),
                write_guarantee="cooperative_compare",
            )
        except BaseException:
            registry.close()
            raise
        models: list[Any] = []
        tool_resources: list[Any] = []
        try:
            agent = self._build_agent(
                resolve_coding_agent_options(
                    msgspec.structs.replace(
                        self.options,
                        model=thread.model,
                        models=(),
                        model_fallback=False,
                        tools_active=self.options.tools_active_selectors
                        if self.options.tools_active_selectors is not None
                        else self.options.tools_active,
                        tools_deferred=self.options.tools_deferred_selectors
                        if self.options.tools_deferred_selectors is not None
                        else self.options.tools_deferred,
                        tools_active_selectors=None,
                        tools_deferred_selectors=None,
                    )
                )
                if thread.model is not None
                and (self.options.models or thread.model != self.options.model)
                else self.options,
                name=self.options.agent_id,
                workspace=workspace,
                working_directory=working_directory,
                models=models,
                tool_resources=tool_resources,
                interactive=thread.interactive,
            )
            return AgentSession(
                agent,
                on_close=lambda: _close_resources(
                    (*models, *tool_resources, registry), workspace
                ),
            )
        except BaseException as error:
            try:
                await _close_resources((*models, *tool_resources, registry), workspace)
            except Exception as cleanup_error:
                error.add_note(f"Resource cleanup failed: {cleanup_error}")
            raise

    def _build_agent(
        self,
        selected: CodingAgentOptions,
        *,
        name: str,
        workspace: AgentWorkspace,
        working_directory: Path,
        models: list[Any],
        tool_resources: list[Any],
        ancestors: frozenset[str] = frozenset(),
        parent: ToolLibraryHandle | None = None,
        interactive: bool = False,
    ) -> Agent:
        if selected.agent_id in ancestors:
            raise ValueError(f"Subagent cycle detected at {selected.agent_id!r}")
        workspace = workspace.with_permissions(
            coding_permission_set(selected.permissions)
        )
        permissions = workspace_coding_permissions(workspace.permissions)
        active = tuple(
            name
            for name in selected.tools_active
            if coding_tool_allowed(name, permissions)
        )
        deferred = tuple(
            name
            for name in selected.tools_deferred
            if coding_tool_allowed(name, permissions)
        )
        model, selection = self._build_model(selected, models)
        tools = _tool_instances(
            active,
            deferred,
            owned_resources=tool_resources,
            supports_vision=_model_supports_vision(model),
        )
        if selection is not None:
            tools = selection.adapt_tools(tools)
        if parent is not None:
            tools.append(SendParentMessageTool(parent))
        if interactive and not _model_has_native_commentary(model):
            tools.append(SendUserMessageTool())
        if selected.subagents:
            dispatcher = AgentTool()
            dispatcher.tool_config = {
                **dispatcher.tool_config,
                "allow_background": True,
            }
            tools = [dispatcher, *tools]
        agent = Agent(
            name=name,
            description=selected.description,
            model=model,
            system_prompt=_load_prompt(
                selected,
                working_directory=working_directory,
                config_path=self.config_path,
                interactive=interactive,
                permissions=permissions,
            ),
            # Children return through AgentTool as checkpointed tool results, so
            # they must settle to a plain value before the parent records them.
            config={
                "stream": selected.agent_id == self.options.agent_id,
                "truncated_response_retries": 2,
            },
            tools=tools,
            workspace=workspace,
            agent_dir=self.agent_dir
            if selected.agent_id == self.options.agent_id
            else None,
        )
        for child in self._build_children(
            selected,
            workspace=workspace,
            working_directory=working_directory,
            models=models,
            tool_resources=tool_resources,
            ancestors=ancestors | {selected.agent_id},
            parent=agent.tool_library.get_handle(),
        ):
            agent.tool_library.add(child)
        self._install_extensions(agent, selected, selection, tool_resources)
        agent.tool_library.extensions["background_tasks"].enable_grouping()
        agent.tool_library.apply_default_usage_guidance()
        if selected.preset is not None:
            guidance = get_coding_preset(selected.preset).usage_guidance
            if guidance:
                tool_config = dict(getattr(agent, "tool_config", None) or {})
                # An explicit value, including "", still suppresses the preset.
                tool_config.setdefault("usage_guidance", guidance)
                agent.tool_config = tool_config
        return agent

    def _install_extensions(self, agent, selected, selection, tool_resources):
        if selection is not None:
            agent.register_extension("coding_models", selection)
        agent.register_extension("coding_checkpoints", CodingCheckpointExtension())
        if selected.extensions:
            installation = AgentExtensionInstallation(self.extension_catalog, agent)
            tool_resources.append(installation)
            installation.install(selected.extensions)

    def _build_model(self, selected: CodingAgentOptions, models: list[Any]):
        selection = None
        if selected.models:
            deployments = []
            for deployment in selected.models:
                options = msgspec.structs.replace(
                    selected,
                    model=deployment.model,
                    reasoning_effort=deployment.reasoning_effort
                    or selected.reasoning_effort,
                    models=(),
                    model_fallback=False,
                )
                instance = _create_model(
                    options,
                    accounts=self.accounts,
                    account_name=deployment.account_name,
                )
                models.append(instance)
                deployments.append(
                    {
                        "model_name": deployment.model_name,
                        "model": instance,
                        "description": deployment.description,
                    }
                )
            model = ModelGateway(deployments, fallback=selected.model_fallback)
            selection = CodingModelSelection(
                selected,
                model.models,
                accounts_root=str(self.accounts.root)
                if self.accounts is not None and hasattr(self.accounts, "root")
                else None,
            )
        else:
            model = (
                _create_model(selected, accounts=self.accounts)
                if self.accounts is not None
                else _create_model(selected)
            )
            models.append(model)
        return model, selection

    def _build_children(
        self,
        selected: CodingAgentOptions,
        *,
        workspace: AgentWorkspace,
        working_directory: Path,
        models: list[Any],
        tool_resources: list[Any],
        ancestors: frozenset[str],
        parent: ToolLibraryHandle,
    ) -> list[Agent]:
        children = []
        for child_id in selected.subagents:
            try:
                child_options = self.catalog.agents[child_id]
            except KeyError as exc:
                raise ValueError(
                    f"Unknown subagent {child_id!r} referenced by {selected.agent_id!r}"
                ) from exc
            children.append(
                self._build_agent(
                    child_options,
                    name=child_options.agent_id,
                    workspace=workspace,
                    working_directory=working_directory,
                    models=models,
                    tool_resources=tool_resources,
                    ancestors=ancestors,
                    parent=parent,
                )
            )
        return children


def _model_supports_vision(model: Any) -> bool:
    profile = getattr(model, "profile", None)
    modalities = getattr(profile, "modalities", None)
    input_modalities = getattr(modalities, "input", ())
    return "image" in input_modalities


def _model_has_native_commentary(model: Any) -> bool:
    if isinstance(model, ModelGateway):
        return all(_model_has_native_commentary(item) for item in model.models)
    capabilities = getattr(model, "api_mode_capabilities", None)
    if getattr(capabilities, "assistant_commentary", False):
        return True
    supports_unphased = getattr(model, "supports_unphased_tool_commentary", None)
    return bool(callable(supports_unphased) and supports_unphased())


def _create_model(options: CodingAgentOptions, *, accounts=None, account_name=None):
    from msgflux.models.model import Model  # noqa: PLC0415

    kwargs = {"reasoning_effort": options.reasoning_effort}
    if accounts is not None:
        provider = options.model.split("/", 1)[0]
        kwargs["credential_resolver"] = (
            accounts.resolver(
                provider, account_name=account_name, allow_account_override=True
            )
            if account_name is not None
            else accounts.resolver(provider)
        )
    elif account_name is not None:
        raise ValueError("A deployment account_name requires managed Accounts")
    return Model.chat_completion(options.model, **kwargs)


__all__ = [
    "CodingAgentCatalog",
    "CodingAgentOptions",
    "create_coding_session_factory",
]
