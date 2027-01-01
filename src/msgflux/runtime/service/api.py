"""Embedded Agent execution ownership, independent of observing frontends."""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import math
from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack, aclosing, asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import time
from typing import Any
from uuid import uuid4

import msgspec
from opentelemetry.trace import SpanContext

from msgflux._private.checkpoint_handoff import HistoryHandoff, current_handoff
from msgflux.accounts.store import AccountError, Accounts
from msgflux.data.stores import SQLiteCheckpointStore
from msgflux.data.stores.history import _projection_options, _supports_chatml
from msgflux.exceptions import (
    AbortRequestedError,
    TaskInterruptRequestedError,
    TaskPauseRequestedError,
)
from msgflux.logger import logger
from msgflux.models.profiles.catalog import discover_profiles
from msgflux.models.registry import model_registry
from msgflux.runtime.abort import AbortSignal
from msgflux.runtime.agent_inbox.base import AgentInboxClosedError
from msgflux.runtime.approvals.records import normalize_feedback
from msgflux.runtime.compaction import CompactionResult
from msgflux.runtime.context import ExecutionScope, execution_context, new_thread_id
from msgflux.runtime.events import EventType, _hub_event_sink
from msgflux.runtime.mcp_refs import (
    bind_managed_mcp_servers,
    mcp_registry_context,
    wrap_session_mcp_cleanup,
)
from msgflux.runtime.service.activity import (
    RunActivityTracker,
    _ActivitySettings,
)
from msgflux.runtime.service.approvals import project, review_record
from msgflux.runtime.service.cache_policy import SessionCachePolicy
from msgflux.runtime.service.coalescing import CoalescePolicy
from msgflux.runtime.service.delivery import (
    DEFAULT_DELIVERY_POLICY,
    AgentDeliveryStatus,
    DeliveryDispatcher,
    DeliveryInfo,
    DeliveryPolicy,
    ThreadDelivery,
    _DeliveryCapacityError,
    parse_schedule,
)
from msgflux.runtime.service.event_sources import EventSourceRegistry, EventSourceStatus
from msgflux.runtime.service.inspection import (
    admission_evidence,
    approval_evidence,
    checkpoint_reasons,
    thread_model_status,
)
from msgflux.runtime.service.mcp_registry import MCPRegistry
from msgflux.runtime.service.policies import (
    approval_review_context,
    clipped_policy,
    initial_policy,
    ready_approval_resume,
    requested_permissions,
)
from msgflux.runtime.service.reasoning import (
    apply_admitted_effort,
    reasoning_effort_status,
)
from msgflux.runtime.service.records import (
    AccountModelCatalog,
    AdmissionReceipt,
    AdmissionRecord,
    AdmissionStatus,
    AgentConfiguration,
    AgentInspection,
    ApprovalReview,
    CatalogModel,
    CatalogProvider,
    ModelAccounts,
    RunActivity,
    RunInspection,
    RunResult,
    RunSummary,
    RunToolCalls,
    ServiceBusyError,
    ServiceConflictError,
    ServiceRecoveryRequiredError,
    ServiceThread,
    ThreadReasoningEffort,
    ThreadStatus,
    ThreadSteerResult,
)
from msgflux.runtime.service.session_cache import (
    SessionLease,
    _SessionCache,
    _SessionLoadCleanupError,
)
from msgflux.runtime.service.store import (
    DeletedThreadError,
    SQLiteServiceStore,
    validate_identifier,
)
from msgflux.runtime.service.subscriptions import (
    AgentSubscription,
    EventSource,
    SubscriptionManager,
    ThreadSubscription,
)
from msgflux.runtime.workspace.errors import WorkspaceIdentityError
from msgflux.runtime.workspace.policy import WorkspacePolicy, WorkspacePolicyState
from msgflux.telemetry.service import (
    execution_span,
    execution_trigger,
    finish_execution_span,
)
from msgflux.utils.errors import exception_message
from msgflux.utils.validation import is_valid_account_name, validate_model_path

_DEFAULT_CACHE_POLICY = SessionCachePolicy()


class AgentSession:
    """Live dependencies supplied by a trusted, per-thread host factory.

    AgentService resolves this dependency binding for one thread. CodingSession
    provides the application-facing conversation API over that service.
    The service borrows stores and Agent dependencies. ``on_close`` releases
    resources owned by the factory, including any delegated work it created.
    No network framework or user-writable configuration chooses these grants.
    """

    def __init__(
        self,
        agent,
        *,
        checkpoint_store=None,
        task_store=None,
        agent_inbox=None,
        scope_factory: Callable[[ExecutionScope], ExecutionScope] | None = None,
        approval_reviewer: str | None = None,
        on_close: Callable[[], Any] | None = None,
    ) -> None:
        managed = getattr(agent, "agent_dir", None) is not None
        if managed and any(
            item is not None for item in (checkpoint_store, task_store, agent_inbox)
        ):
            raise ValueError(
                "agent_dir cannot be combined with explicit session stores"
            )
        self._managed = managed
        self._thread_id = None
        self._binding: ServiceThread  # Installed by AgentService before publication.
        self._host_on_close = on_close
        agent_store = getattr(agent, "checkpoint_store", None)
        if (
            checkpoint_store is not None
            and agent_store is not None
            and checkpoint_store is not agent_store
        ):
            raise ValueError(
                "checkpoint_store conflicts with the Agent's configured store"
            )
        self.agent = agent
        self.checkpoint_store = (
            checkpoint_store
            if checkpoint_store is not None
            else getattr(agent, "checkpoint_store", None)
        )
        self.task_store = task_store
        self.agent_inbox = agent_inbox
        self.scope_factory = scope_factory
        if approval_reviewer is not None and (
            not isinstance(approval_reviewer, str) or not approval_reviewer.strip()
        ):
            raise ValueError("approval_reviewer must be a non-empty string")
        self.approval_reviewer = approval_reviewer or ("user" if managed else None)
        self.workspace_policy_state = None
        self.on_close = self._close if managed else on_close
        self.namespace = agent.get_module_name()
        validate_identifier(self.namespace, "namespace")

    def bind_resources(self, thread_id: str, *, create: bool = False) -> None:
        """Bind managed per-thread stores; observation never creates a new thread."""
        if not self._managed:
            return
        if self._thread_id is not None and self._thread_id != thread_id:
            raise ValueError("AgentSession must retain its bound thread identity")
        self._thread_id = thread_id
        if self.checkpoint_store is None and (
            create or self.agent._resources.has_thread(thread_id)
        ):
            resources = self.agent._bind_resources(thread_id)
            self.checkpoint_store = resources.checkpoint_store
            self.task_store = resources.task_store
            self.agent_inbox = resources.agent_inbox

    async def _close(self) -> None:
        if self._thread_id is not None:
            await self.agent._close_thread_resources(
                self._thread_id, before_close=self._host_on_close
            )
        elif self._host_on_close is not None:
            result = self._host_on_close()
            if inspect.isawaitable(result):
                await result

    def scope(
        self,
        thread_id: str,
        *,
        run_id: str | None = None,
        signal: AbortSignal | None = None,
        account_name: str | None = None,
    ) -> ExecutionScope:
        scope = ExecutionScope(
            thread_id=thread_id,
            namespace=self.namespace,
            workspace=getattr(self.agent, "workspace", None),
        )
        if self.scope_factory is not None:
            scope = self.scope_factory(scope)
            if not isinstance(scope, ExecutionScope):
                raise TypeError("scope_factory must return ExecutionScope")
            if scope.thread_id != thread_id:
                raise ValueError("scope_factory must preserve thread_id")
        if scope.run_id is not None or scope.abort_signal is not None:
            raise ValueError("scope_factory must preserve service-owned run identity")
        self.bind_resources(thread_id)
        resolved_scope = scope.with_overrides(
            namespace=self.namespace,
            run_id=run_id,
            abort_signal=signal,
            principal=scope.principal or self.approval_reviewer,
        )
        return replace(resolved_scope, account_name=account_name)

    def context(self, scope: ExecutionScope):
        self.bind_resources(scope.thread_id, create=scope.run_id is not None)
        return execution_context(
            scope=scope,
            checkpoint_store=self.checkpoint_store,
            task_store=self.task_store,
            agent_inbox=self.agent_inbox,
            workspace_policy=self.workspace_policy_state,
        )


class _Worker(msgspec.Struct):
    receipt: AdmissionReceipt
    session: AgentSession
    scope: ExecutionScope
    task: asyncio.Task | None = None
    trace_trigger: SpanContext | None = None
    activity: RunActivityTracker = msgspec.field(default_factory=RunActivityTracker)
    history: HistoryHandoff | None = None


class AgentService:
    """Own foreground executions while any number of clients observe them.

    ``prompt`` commits admission before scheduling work. The service consumes
    Agent.stream_events internally; clients use watch(), which owns no worker.
    Closing or cancelling a wait does not cancel execution. The trusted host
    supplies a fresh AgentSession per thread and explicitly owns persistent
    stores. One service belongs to one async event loop.
    """

    def __init__(
        self,
        *,
        store: SQLiteServiceStore,
        default_agent: str | None = None,
        default_account: str = "default",
        accounts: Accounts | None = None,
        cache_policy: SessionCachePolicy | None = _DEFAULT_CACHE_POLICY,
        delivery_policy: DeliveryPolicy = DEFAULT_DELIVERY_POLICY,
    ) -> None:
        if cache_policy is not None and not isinstance(
            cache_policy, SessionCachePolicy
        ):
            raise TypeError("cache_policy must be SessionCachePolicy or None")
        if default_agent is not None:
            validate_identifier(default_agent, "default_agent")
        self._activity_settings = _ActivitySettings.from_environment()
        self.default_account = self._validate_account_name(default_account)
        self.store = store
        self.mcp_registry = MCPRegistry(store=store)
        self._accounts = accounts if accounts is not None else Accounts()
        self.default_agent = default_agent
        self._owner_id = uuid4().hex
        self._owner_lease = None
        self._factories: dict[str, Callable] = {}
        self._configurations: dict[str, AgentConfiguration] = {}
        self._cache = _SessionCache(
            self._load_session,
            self._release_reason,
            policy=cache_policy,
            busy_reason=lambda thread_id, session: self._release_reason(
                thread_id, session, mark_closing=False
            ),
            validate=self._validate_session_identity,
        )
        self._producer_tasks: dict[asyncio.Task, _Worker] = {}
        self._pending_history: HistoryHandoff | None = None
        self._workers: dict[tuple[str, str], _Worker] = {}
        self._maintenance_tasks: dict[str, asyncio.Task] = {}
        self._watchers = set()
        self._observation_reads: set[asyncio.Event] = set()
        self._lock = asyncio.Lock()
        self._closed = False
        self._shutdown_task: asyncio.Task | None = None
        self._before_write = None
        if not isinstance(delivery_policy, DeliveryPolicy):
            raise TypeError("delivery_policy must be a DeliveryPolicy")
        self.delivery_policy = delivery_policy
        self._deliveries = DeliveryDispatcher(self)
        self.event_sources = EventSourceRegistry()
        self._subscriptions = SubscriptionManager(self)

    def _notify_before_write(self) -> None:
        """Let a facade persist its journal before the service changes it."""
        if self._before_write is not None:
            self._before_write()

    @staticmethod
    def _validate_account_name(account_name: str | None) -> str:
        if not is_valid_account_name(account_name):
            raise ValueError(
                "account_name must be 1-64 characters, start with a letter or digit, "
                "and contain only letters, digits, '.', '_' or '-'; "
                "'.' and '..' are invalid"
            )
        return account_name

    def register(
        self,
        agent_id: str,
        factory: Callable,
        *,
        configuration: AgentConfiguration | None = None,
    ) -> None:
        """Register a lazy host factory and optional safe inspection metadata."""
        self._require_open()
        validate_identifier(agent_id, "agent_id")
        if not callable(factory):
            raise TypeError("factory must be callable")
        if agent_id in self._factories:
            raise ServiceConflictError(f"Agent {agent_id!r} is already registered")
        if configuration is not None:
            if not isinstance(configuration, AgentConfiguration):
                raise TypeError("configuration must be AgentConfiguration")
            configuration = msgspec.convert(
                msgspec.to_builtins(configuration), type=AgentConfiguration, strict=True
            )
        self._factories[agent_id] = factory
        if configuration is not None:
            self._configurations[agent_id] = configuration

    def inspect_agent(self, agent_id: str) -> AgentInspection:
        """Inspect loaded defaults without invoking the registered factory."""
        self._require_open()
        if agent_id not in self._factories:
            raise KeyError(agent_id)
        return AgentInspection(
            agent_id=agent_id,
            is_default=agent_id == self.default_agent,
            account_name=self.default_account,
            configuration=self._configurations.get(agent_id),
        )

    def agents(self) -> tuple[str, ...]:
        return tuple(self._factories)

    async def model_accounts(self) -> ModelAccounts:
        """List accounts and configured chat providers without loading model data."""
        self._require_open()
        return await asyncio.to_thread(self._model_accounts)

    def _model_accounts(self) -> ModelAccounts:
        accounts = tuple(
            dict.fromkeys(
                (
                    self.default_account,
                    *filter(is_valid_account_name, self._accounts.list()),
                )
            )
        )
        return ModelAccounts(
            self.default_account,
            accounts,
            {name: self._configured_chat_providers(name) for name in accounts},
        )

    def _configured_chat_providers(self, account_name: str) -> tuple[str, ...]:
        configured = self._accounts.info(self._validate_account_name(account_name))
        chat = model_registry.get("chat_completion", {})
        available = []
        for provider in configured.keys() & chat.keys():
            try:
                self._accounts.get(provider, account_name)
            except AccountError:
                continue
            available.append(provider)
        return tuple(sorted(available))

    async def account_model_catalog(self, account_name: str) -> AccountModelCatalog:
        """Discover catalog models for this account's configured chat providers."""
        self._require_open()
        providers = await asyncio.to_thread(
            self._configured_chat_providers, account_name
        )
        profiles = await asyncio.to_thread(discover_profiles, providers)
        entries = []
        for provider in providers:
            profile = profiles.get(provider)
            models = (
                ()
                if profile is None
                else tuple(
                    CatalogModel(model.id, model.name)
                    for model in sorted(
                        profile.models.values(), key=lambda item: item.id
                    )
                    if model.model_type == "chat" and "text" in model.modalities.output
                )
            )
            entries.append(CatalogProvider(provider, models))
        return AccountModelCatalog(account_name, tuple(entries))

    def _validate_configured_model(self, model: str, account_name: str) -> None:
        provider = model.partition("/")[0]
        if provider not in self._configured_chat_providers(account_name):
            raise ValueError(
                f"Chat provider {provider!r} is not configured "
                f"in account {account_name!r}."
            )

    def threads(self) -> tuple[ServiceThread, ...]:
        self._require_open()
        return self.store.threads()

    def _select_thread_agent(
        self, agent_id: str | None, thread_id: str | None
    ) -> tuple[str, ServiceThread | None]:
        existing = None
        if thread_id is not None:
            try:
                existing = self.store.thread(thread_id)
            except DeletedThreadError:
                raise
            except KeyError:
                pass
        if existing is not None:
            # The persisted binding is authoritative when reopening a
            # thread. An explicit different agent is rejected by bind_thread.
            return (
                agent_id if agent_id is not None else existing.agent_id,
                existing,
            )

        selected_agent = agent_id if agent_id is not None else self.default_agent
        if selected_agent is None:
            raise ValueError(
                "agent_id is required to create a thread when no "
                "default_agent is configured"
            )
        if selected_agent not in self._factories:
            raise KeyError(selected_agent)
        return selected_agent, None

    async def open_thread(  # noqa: C901
        self,
        agent_id: str | None = None,
        *,
        thread_id: str | None = None,
        cwd: str | Path | None = None,
        interactive: bool | None = None,
        model: str | None = None,
        account_name: str | None = None,
        require_configured_model: bool = False,
    ) -> ServiceThread:
        """Bind a conversation and optional absolute workspace root lazily.

        New threads use the explicit agent or ``default_agent``. Reopening an
        existing thread preserves its stored agent when omitted. Omitting cwd
        preserves an existing binding. No factory runs or process cwd changes.
        """
        if account_name is not None:
            account_name = self._validate_account_name(account_name)
        if require_configured_model:
            if model is None:
                raise ValueError("An explicit model is required")
            validate_model_path(model)
            account_name = account_name or self.default_account
            await asyncio.to_thread(
                self._validate_configured_model, model, account_name
            )
        async with self._lock:
            self._require_open()
            if agent_id is not None:
                validate_identifier(agent_id, "agent_id")
            if thread_id is not None:
                validate_identifier(thread_id, "thread_id")
            interactive = msgspec.convert(interactive, type=bool | None, strict=True)
            selected_agent, existing = self._select_thread_agent(agent_id, thread_id)
            selected_model = self._thread_model(selected_agent, existing, model)
            if account_name is None and existing is not None:
                account_name = existing.account_name
            selected_interactive = (
                interactive
                if interactive is not None
                else existing.interactive
                if existing is not None
                else True
            )
            canonical_cwd = None
            if cwd is not None:
                if not isinstance(cwd, (str, Path)):
                    raise ValueError("`cwd` must be an absolute existing directory")
                requested_path = Path(cwd)
                if not requested_path.is_absolute():
                    raise ValueError("`cwd` must be an absolute existing directory")
                try:
                    canonical_path = requested_path.resolve(strict=True)
                except (OSError, RuntimeError) as error:
                    raise ValueError(
                        "`cwd` must be an absolute existing directory"
                    ) from error
                if not canonical_path.is_dir():
                    raise ValueError("`cwd` must be an absolute existing directory")
                canonical_cwd = str(canonical_path)
            resolved_thread_id = thread_id if thread_id is not None else new_thread_id()
            if canonical_cwd is None:
                if existing is not None:
                    canonical_cwd = existing.cwd
            return self.store.bind_thread(
                ServiceThread(
                    resolved_thread_id,
                    selected_agent,
                    canonical_cwd,
                    selected_interactive,
                    selected_model,
                    account_name=account_name,
                )
            )

    async def delete_thread(self, thread_id: str) -> None:
        """Remove an idle thread from the service without reusing its ID."""
        async with self._lock:
            self._require_open()
            self._require_no_maintenance(thread_id)
            if any(
                worker.receipt.thread_id == thread_id
                for worker in self._producer_tasks.values()
            ):
                raise ServiceBusyError("The thread still has an active run")
            self._notify_before_write()
            subscriptions = [
                row["subscription_id"] for row in self.store._subscriptions(thread_id)
            ]
            self.store.delete_thread(thread_id)
            watchers = tuple(w for w in self._watchers if w.thread_id == thread_id)
        await self._subscriptions.stop(subscriptions)
        for watcher in watchers:
            await watcher.aclose()

    def _thread_model(self, agent_id, existing, model):
        if model is not None:
            validate_model_path(model)
        if existing is not None:
            if model is not None and model != existing.model:
                raise ServiceConflictError(
                    "The model conflicts with the stored thread binding"
                )
            return existing.model
        configuration = self._configurations.get(agent_id)
        supported = configuration is not None and configuration.supports_model_override
        if model is not None and not supported:
            raise ValueError("The registered factory does not support model overrides")
        return (
            model if model is not None else configuration.model if supported else None
        )

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("AgentService is closing or closed")

    async def _load_session(self, thread_id: str) -> AgentSession:
        try:
            return await self._create_session(thread_id)
        except WorkspaceIdentityError as error:
            raise ServiceRecoveryRequiredError(
                f"Cannot load workspace for thread {thread_id!r}: {error}"
            ) from error

    def _agent_is_loaded(self, session: AgentSession) -> bool:
        return any(item.agent is session.agent for item in self._sessions.values())

    def _validate_session_identity(self, session: AgentSession) -> None:
        """Reject a duplicate Agent atomically with cache publication."""
        if self._agent_is_loaded(session):
            raise ServiceConflictError("Factories must isolate Agents by thread")

    async def _create_session(self, thread_id: str) -> AgentSession:
        self._require_open()
        thread = await self._run_read(self.store.thread, thread_id)
        factory = self._factories[thread.agent_id]
        registry = self.mcp_registry
        with mcp_registry_context(registry, thread_id=thread_id) as mcp_context:
            session = factory(thread)
            if inspect.isawaitable(session):
                session = await session
            if not isinstance(session, AgentSession):
                raise TypeError("factory must return AgentSession")
            if self._agent_is_loaded(session):
                raise ServiceConflictError("Factories must isolate Agents by thread")
            try:
                scope = session.scope(thread_id)
                stored = await self._run_read(self.store.workspace_policy, thread_id)
                selected = stored or initial_policy(thread_id, scope.workspace)
                session.workspace_policy_state = (
                    WorkspacePolicyState(
                        scope.workspace, clipped_policy(selected, scope.workspace)
                    )
                    if scope.workspace is not None
                    else None
                )
                wrap_session_mcp_cleanup(session)
                workspace = getattr(session.agent, "workspace", None)
                await bind_managed_mcp_servers(
                    session.agent,
                    mcp_context,
                    workspace_id=getattr(workspace, "workspace_id", None) or thread.cwd,
                )
            except BaseException as initialization_error:
                if session.on_close is not None:
                    try:
                        closed = session.on_close()
                        if inspect.isawaitable(closed):
                            await closed
                    except BaseException as cleanup_error:
                        failure = BaseExceptionGroup(
                            "Session initialization and cleanup failed",
                            [initialization_error, cleanup_error],
                        )
                        raise _SessionLoadCleanupError(session, failure) from failure
                raise
            session._binding = thread
            return session

    @property
    def _sessions(self):
        return self._cache.sessions

    async def acquire_session(self, thread_id: str) -> SessionLease:
        """Pin trusted live dependencies until the returned lease is closed."""
        self._require_open()
        # Reject unknown IDs before a cache miss can evict another session.
        # On hits the policy lookup also checks that the thread is live.
        ready = self._cache.has_ready_session(thread_id)
        if not ready:
            await self._run_read(self.store.thread, thread_id)
        lease = await self._cache.acquire(thread_id)
        try:
            session = lease.session
            state = session.workspace_policy_state
            if state is None:
                if ready:
                    # Keep the warm-session liveness check synchronous so callers
                    # that order recovery before waiter callbacks do not yield.
                    self.store.thread(thread_id)
                return lease
            # Keep warm-session policy refresh synchronous so resume reaches
            # worker replacement before waiter callbacks read the journal.
            self._refresh_workspace_policy(thread_id, state)
        except BaseException:
            await lease.aclose()
            raise
        return lease

    def _refresh_workspace_policy(
        self, thread_id: str, state: WorkspacePolicyState
    ) -> None:
        revision = state.current.revision
        saved = (
            self.store._workspace_policy_after(thread_id, revision)
            if revision and type(self.store) is SQLiteServiceStore
            else self.store.workspace_policy(thread_id)
        )
        if saved is not None and saved.revision > state.current.revision:
            state.current = clipped_policy(saved, state.workspace)

    @asynccontextmanager
    async def _use_session(self, thread_id: str):
        lease = await self.acquire_session(thread_id)
        try:
            yield lease.session
        finally:
            await lease.aclose()

    def _release_reason(
        self, thread_id: str, session: AgentSession, *, mark_closing: bool = True
    ) -> str | None:
        if thread_id in self._maintenance_tasks:
            return "The thread is being compacted"
        if getattr(session, "_retained_by_facade", False):
            return "The embedded CodingSession retains this Agent"
        if any(
            worker.receipt.thread_id == thread_id
            for worker in self._producer_tasks.values()
        ):
            return "A foreground execution or its finalizer is still active"
        if not session._managed:
            reason = session.agent._active_background_future_reason(
                (session.agent.tool_library,)
            )
            if reason is not None:
                return reason
            if session.task_store is not None:
                reason = session.agent._unfinished_task_reason(
                    thread_id, session.task_store
                )
                if reason is not None:
                    return reason
        with session.context(session.scope(thread_id)):
            if mark_closing:
                return session.agent._mark_thread_idle_closing(thread_id)
            return session.agent._thread_release_reason(thread_id)

    async def release_session(self, thread_id: str) -> bool:
        """Release idle owned resources; keep the logical thread and saved state."""
        self._require_open()
        await self._run_read(self.store.thread, thread_id)
        return await self._cache.release(thread_id)

    async def thread_status(self, thread_id: str) -> ThreadStatus:
        """Report trusted display metadata without admitting a run."""
        async with self._use_session(thread_id) as session:
            async with self._lock:
                worker = self._active_worker_for_thread(thread_id)
                account = worker.scope.account_name if worker is not None else None
                state = session.workspace_policy_state
                policy = state.current if state is not None else None
            thread = await self._run_read(self.store.thread, thread_id)
            scope = session.scope(
                thread_id,
                account_name=account or thread.account_name or self.default_account,
            )

            def read_model_status():
                with session.context(scope):
                    return thread_model_status(session.agent, scope)

            model, provider, effort, capacity = await self._run_read(read_model_status)
            return ThreadStatus(
                thread_id,
                thread.account_name or self.default_account,
                account,
                model,
                provider,
                effort,
                capacity,
                policy,
            )

    async def thread_reasoning_effort(self, thread_id: str) -> ThreadReasoningEffort:
        """Report current effort, queued effort and supported selections."""
        async with self._use_session(thread_id) as session:
            return await reasoning_effort_status(
                self.store, thread_id, session, run_read=self._run_read
            )

    async def set_thread_reasoning_effort(
        self, thread_id: str, effort: str
    ) -> ThreadReasoningEffort:
        """Save a supported effort for newly admitted prompts in this thread."""
        async with self._use_session(thread_id) as session:
            status = await reasoning_effort_status(
                self.store, thread_id, session, run_read=self._run_read
            )
            if effort not in status.options:
                raise ValueError("This model/API does not list that reasoning effort")
            async with self._lock:
                self._require_open()
                self._require_no_maintenance(thread_id)
                self._notify_before_write()
                _, cancelled = await self._run_journal(
                    self.store.set_thread_effort, thread_id, effort
                )
                result = msgspec.structs.replace(
                    status, pending=None if effort == status.current else effort
                )
                if cancelled is not None:
                    raise cancelled
                return result

    async def workspace_policy(self, thread_id: str) -> WorkspacePolicy:
        """Read this thread's effective policy without creating default rows."""
        async with self._use_session(thread_id) as session:
            async with self._lock:
                state = session.workspace_policy_state
                return (
                    state.current
                    if state is not None
                    else initial_policy(thread_id, None)
                )

    async def update_workspace_policy(
        self,
        thread_id: str,
        *,
        permissions=None,
        approval_policy=None,
        expected_revision: int | None = None,
    ) -> WorkspacePolicy:
        """Persist a host-authorized override before publishing it to live calls.

        Permission presets are bounded by the trusted workspace ceiling.
        Changing approval mode does not itself bypass pending batch validation.
        """
        async with self._use_session(thread_id) as session:
            async with self._lock:
                self._require_no_maintenance(thread_id)
                self._require_open()
                self._notify_before_write()
                state = session.workspace_policy_state
                workspace = state.workspace if state is not None else None
                if workspace is None:
                    raise ValueError("This session has no workspace policy to update")
                current = state.current
                selected = (
                    requested_permissions(permissions, workspace)
                    if permissions is not None
                    else current.permission_set()
                )
                proposed = msgspec.structs.replace(
                    current,
                    permissions=tuple(sorted(selected.grants)),
                    resources=tuple(
                        sorted(selected.resources, key=lambda r: (r.resource, r.action))
                    ),
                    approval_policy=approval_policy
                    if approval_policy is not None
                    else current.approval_policy,
                )
                proposed = clipped_policy(proposed, workspace)
                saved, cancelled = await self._run_journal(
                    self.store.update_workspace_policy,
                    proposed,
                    expected_revision=expected_revision,
                )
                state.current = saved
                record, error = self._resume_policy_batch(session, thread_id)
                self._publish_policy_update(session, saved, record, error)
                if cancelled is not None:
                    raise cancelled
                return saved

    def _resume_policy_batch(self, session, thread_id):
        if thread_id in self._maintenance_tasks:
            return None, None
        state = session.workspace_policy_state
        if self._closed or state is None or state.current.approval_policy != "never":
            return None, None
        record, error = ready_approval_resume(self, session, thread_id)
        if record is not None:
            record = self.store.prepare_resume(record)
            self._schedule(record, session)
        return record, error

    @staticmethod
    def _publish_policy_update(session, policy, record, error):
        _hub_event_sink().emit(
            EventType.WORKSPACE_POLICY_UPDATED,
            {
                "policy": msgspec.to_builtins(policy),
                "resumed_run_id": record.receipt.run_id if record is not None else None,
                "resume_error": msgspec.to_builtins(error)
                if error is not None
                else None,
            },
            scope=session.scope(policy.thread_id),
        )

    async def runs(self, thread_id: str) -> tuple[RunSummary, ...]:
        """Return saved run metadata for a thread, newest first.

        The checkpoint store remains authoritative; this projection never
        exposes saved state or host configuration.
        """
        async with self._use_session(thread_id) as session:
            store = session.checkpoint_store
            list_runs = getattr(store, "list_runs", None)
            if not callable(list_runs):
                return ()

            def read_summaries():
                summaries = []
                for item in list_runs(session.namespace, thread_id):
                    # msgspec's strict conversion intentionally rejects integer to
                    # float coercion, so normalize the one permitted provider form.
                    record = dict(item)
                    updated_at = record.get("updated_at")
                    if isinstance(updated_at, int) and not isinstance(updated_at, bool):
                        record["updated_at"] = float(updated_at)
                    summaries.append(
                        msgspec.convert(record, type=RunSummary, strict=True)
                    )
                return tuple(summaries)

            return await self._run_read(read_summaries)

    async def thread_result(self, thread_id: str) -> RunResult:
        """Select the latest admission once and return its current run result."""
        self._require_open()
        admission = await self._run_read(self.store.latest_admission, thread_id)
        if admission is None:
            raise KeyError(f"Thread {thread_id} has no admitted runs")
        return await self.run_result(thread_id, admission.receipt.run_id)

    async def _aload_checkpoint_state(self, store, namespace, thread_id, run_id):
        if type(store) is SQLiteCheckpointStore and store._can_transfer_history():
            return await store._aload_checkpoint(namespace, thread_id, run_id)
        if hasattr(store, "aload_state"):
            return await self._run_async_read(
                store.aload_state(namespace, thread_id, run_id)
            )
        return await self._run_read(store.load_state, namespace, thread_id, run_id)

    async def run_result(self, thread_id: str, run_id: str) -> RunResult:
        """Return the answer recorded for this run; unfinished runs have no output."""
        from msgflux.runtime.service.serialization import (  # noqa: PLC0415
            checkpoint_answer,
        )

        receipt = await self._run_read(self.receipt_for_run, thread_id, run_id)
        if receipt.status != "completed":
            return RunResult(thread_id, run_id, receipt.status, error=receipt.error)
        async with self._use_session(thread_id) as session:
            admission = await self._run_read(self.store.get_for_run, thread_id, run_id)
            store = session.checkpoint_store
            checkpoint = (
                await self._aload_checkpoint_state(
                    store, admission.namespace, thread_id, run_id
                )
                if store is not None
                else None
            )
            if checkpoint is None or checkpoint.get("status") != "completed":
                raise ServiceRecoveryRequiredError(
                    "Completed run has no final checkpoint"
                )
            answer = await self._run_read(checkpoint_answer, checkpoint)
            return RunResult(thread_id, run_id, "completed", output=answer)

    async def inspect_run(self, thread_id: str, run_id: str) -> RunInspection:
        """Read recorded evidence without changing state or promising safe replay."""
        validate_identifier(thread_id, "thread_id")
        validate_identifier(run_id, "run_id")
        async with self._use_session(thread_id) as session:
            admission = await self._run_read(self.store.get_for_run, thread_id, run_id)
            store = session.checkpoint_store
            namespace_matches = (
                admission is None or admission.namespace == session.namespace
            )
            checkpoint = (
                await self._aload_checkpoint_state(
                    store, session.namespace, thread_id, run_id
                )
                if store is not None and namespace_matches
                else None
            )
            if admission is None and checkpoint is None:
                raise KeyError(run_id)
            receipt = admission.receipt if admission is not None else None
            checkpoint_status = None
            checkpoint_revision = None
            approval_phase = None
            approval_request_count = 0
            checkpoint_reasons_extra = []
            scope = None
            if checkpoint is not None:
                checkpoint_status = checkpoint.get("status")
                if not isinstance(checkpoint_status, str):
                    checkpoint_status = None
                    checkpoint_reasons_extra.append(
                        "The saved checkpoint status is malformed."
                    )
                if receipt is not None and receipt.status != checkpoint_status:
                    checkpoint_reasons_extra.append(
                        "Admission and checkpoint statuses differ."
                    )
                revision = checkpoint.get("_checkpoint", {}).get("revision")
                checkpoint_revision = revision if type(revision) is int else None
                approval_phase, approval_request_count, approval_reasons = (
                    approval_evidence(checkpoint)
                )
                checkpoint_reasons_extra.extend(approval_reasons)
                if checkpoint_status is not None:
                    scope = session.scope(thread_id, run_id=run_id)

            def read_evidence():
                evidence_reasons = (
                    list(
                        checkpoint_reasons(
                            session,
                            checkpoint,
                            thread_id,
                            run_id,
                            scope=scope,
                        )
                    )
                    if checkpoint is not None and checkpoint_status is not None
                    else []
                )
                background_tasks = (
                    tuple(
                        session.task_store.list_summaries(
                            thread_id=thread_id, run_id=run_id
                        )
                    )
                    if session.task_store is not None and namespace_matches
                    else ()
                )
                return evidence_reasons, background_tasks

            evidence_reasons, background_tasks = await self._run_read(read_evidence)
            checkpoint_reasons_extra.extend(evidence_reasons)
            async with self._lock:
                self._require_open()
                local_worker = self._worker_for_run(thread_id, run_id) is not None
            requires_quiescence, admission_reasons = admission_evidence(
                admission, session.namespace, self._owner_id, local_worker
            )
            reasons = list(admission_reasons)
            if checkpoint is None:
                if (
                    namespace_matches
                    and receipt is not None
                    and receipt.status in {"running", "paused", "failed"}
                    and not local_worker
                ):
                    reasons.append("A started run has no checkpoint.")
            else:
                reasons.extend(checkpoint_reasons_extra)
            return RunInspection(
                run_id=run_id,
                receipt=receipt,
                checkpoint_status=checkpoint_status,
                checkpoint_revision=checkpoint_revision,
                local_worker=local_worker,
                requires_quiescence=requires_quiescence,
                approval_phase=approval_phase,
                approval_request_count=approval_request_count,
                background_tasks=background_tasks,
                reasons=tuple(dict.fromkeys(reasons)),
            )

    async def approval_reviews(
        self, thread_id: str, run_id: str
    ) -> tuple[ApprovalReview, ...]:
        """Review checkpoint-bound approvals without returning invocation args."""
        async with self._use_session(thread_id) as session:
            async with self._lock:
                if session.approval_reviewer is None:
                    raise PermissionError(
                        "This session has no configured approval reviewer"
                    )
                with approval_review_context(session, thread_id, run_id) as policy:
                    if policy is None:
                        return ()
                    state = session.agent.inspect_approval_batch(thread_id, run_id)
                    request_ids = (
                        state.get("runtime", {})
                        .get("extensions", {})
                        .get("pending_approvals", {})
                        .get("requests", {})
                        .values()
                    )
                    reviews = [
                        review_record(session, thread_id, run_id, request_id)
                        for request_id in request_ids
                    ]
                    return tuple(reviews)

    async def decide_approval(
        self,
        thread_id: str,
        run_id: str,
        request_id: str,
        *,
        approved: bool,
        expected_revision: int,
        feedback: str | None = None,
    ) -> ApprovalReview:
        """Record one host review; execution still requires explicit resume."""
        if type(expected_revision) is not int or expected_revision <= 0:
            raise ValueError("expected_revision must be a positive integer")
        feedback = normalize_feedback(feedback)
        async with self._use_session(thread_id) as session:
            async with self._lock:
                reviewer = session.approval_reviewer
                if reviewer is None:
                    raise PermissionError(
                        "This session has no configured approval reviewer"
                    )
                with session.context(session.scope(thread_id, run_id=run_id)):
                    # Validate the checkpoint binding before changing the journal.
                    initial_review = review_record(
                        session, thread_id, run_id, request_id
                    )
                    result = session.agent.decide_approval(
                        request_id,
                        approved=approved,
                        decided_by=reviewer,
                        expected_revision=expected_revision,
                        feedback=feedback,
                    )
                    return project(result, diff=initial_review.diff)

    @staticmethod
    def _validate_command_receipts(session: AgentSession, state) -> None:
        try:
            session.agent._validate_checkpoint_command_receipts(state)
        except TaskPauseRequestedError as exc:
            raise ServiceRecoveryRequiredError(str(exc)) from exc

    @staticmethod
    def _load_admission_checkpoint(
        session: AgentSession,
        thread_id: str,
        capture: HistoryHandoff | None = None,
        *,
        proof=None,
    ):
        store = session.checkpoint_store
        if store is None:
            return None
        if type(store) is not SQLiteCheckpointStore:
            return store.load_latest_run(session.namespace, thread_id)

        from msgflux.nn.modules.agent.conversation import (  # noqa: PLC0415
            AgentConversationMixin,
            _checkpoint_command_receipts,
        )

        # A custom validator can inspect messages even without receipts.
        validator = getattr(
            session.agent, "_validate_checkpoint_command_receipts", None
        )
        if (
            validator
            is not AgentConversationMixin._validate_checkpoint_command_receipts
        ):
            return store.load_latest_run(session.namespace, thread_id)
        return store._load_latest_for_validation(
            session.namespace,
            thread_id,
            needs_messages=lambda run: bool(_checkpoint_command_receipts(run)),
            capture=capture,
            proof=proof,
        )

    @staticmethod
    async def _checkpoint_run_exists(
        session: AgentSession,
        thread_id: str,
        run_id: str,
    ) -> bool:
        store = session.checkpoint_store
        if store is None:
            return False
        if hasattr(store, "ahas_run"):
            return await store.ahas_run(session.namespace, thread_id, run_id)
        if hasattr(store, "has_run"):
            return await asyncio.to_thread(
                store.has_run, session.namespace, thread_id, run_id
            )
        if hasattr(store, "aload_state"):
            return (
                await store.aload_state(session.namespace, thread_id, run_id)
                is not None
            )
        return (
            await asyncio.to_thread(
                store.load_state, session.namespace, thread_id, run_id
            )
            is not None
        )

    @staticmethod
    def _validate_new_input(
        session: AgentSession,
        thread_id: str,
        capture: HistoryHandoff | None = None,
        *,
        proof=None,
    ) -> None:
        state = AgentService._load_admission_checkpoint(
            session, thread_id, capture, proof=proof
        )
        if state is None:
            return
        AgentService._validate_command_receipts(session, state)
        if state.get("status") not in {"completed", "interrupted"}:
            raise ServiceRecoveryRequiredError(
                "The latest run requires explicit recovery"
            )

    async def _prevalidate_history(self, session, thread_id, request_id=None):
        """Walk large archives before admission rechecks them under the lock."""
        store = session.checkpoint_store
        if (
            type(store) is not SQLiteCheckpointStore
            or not store._can_transfer_history()
            or thread_id in self._maintenance_tasks
            or (
                request_id is not None
                and self.store._has_admission(thread_id, request_id)
            )
        ):
            return None
        from msgflux.nn.modules.agent.conversation import (  # noqa: PLC0415
            _checkpoint_command_receipts,
        )

        return await store._aload_checkpoint(
            session.namespace, thread_id, prevalidate=_checkpoint_command_receipts
        )

    async def prompt(
        self,
        thread_id: str,
        prompt: str,
        *,
        request_id: str,
        run_id: str | None = None,
        account_name: str | None = None,
    ) -> AdmissionReceipt:
        """Admit one input; duplicate identity returns the same run, never another.

        ``run_id`` optionally selects the durable run identity before execution
        starts. Omitting it generates a fresh identity. Reusing a ``request_id``
        with a different explicit ``run_id`` conflicts.
        """
        if account_name is not None:
            account_name = self._validate_account_name(account_name)
        if run_id is not None:
            validate_identifier(run_id, "run_id")
        async with self._use_session(thread_id) as session:
            proof = await self._prevalidate_history(session, thread_id, request_id)
            async with self._lock:
                return await self._admit_prompt_locked(
                    session,
                    thread_id,
                    prompt,
                    request_id,
                    run_id=run_id,
                    account_name=account_name,
                    proof=proof,
                )

    def _reserve_history(self, session: AgentSession) -> HistoryHandoff | None:
        # Admission is serialized by the service lock. A busy slot simply
        # means another worker will perform its usual checkpoint read.
        if self._pending_history is not None and self._pending_history.rows:
            return None
        store = session.checkpoint_store
        if type(store) is SQLiteCheckpointStore and store._can_transfer_history():
            return HistoryHandoff()
        return None

    async def _admit_prompt_locked(
        self,
        session: AgentSession,
        thread_id: str,
        prompt: str,
        request_id: str,
        *,
        run_id: str | None = None,
        proof=None,
        account_name: str | None = None,
    ) -> AdmissionReceipt:
        """Admit and schedule one prompt while the caller holds ``self._lock``.

        Callers must not await another admission from inside this helper; the
        lock is not re-entrant and the whole decision must stay atomic.
        """
        self._require_no_maintenance(thread_id)
        self._require_open()
        self._notify_before_write()
        existing = self.store._has_admission(thread_id, request_id)
        history = None
        state = None
        try:
            if not existing:
                history = self._reserve_history(session)
                self._validate_new_input(session, thread_id, history, proof=proof)
                session.bind_resources(thread_id, create=True)
                if run_id is not None and await self._checkpoint_run_exists(
                    session, thread_id, run_id
                ):
                    raise ServiceConflictError(
                        "run_id identifies an existing checkpoint"
                    )
                state = session.workspace_policy_state
                if state is not None:
                    # History validation may have yielded since session acquisition.
                    self._refresh_workspace_policy(thread_id, state)
            record, cancelled = await self._persist_admission(
                thread_id,
                request_id,
                prompt,
                session,
                account_name,
                state,
                run_id=run_id,
            )
            if record.receipt.status == "accepted":
                self._schedule(record, session, history=history)
            if cancelled is not None:
                raise cancelled
            return record.receipt
        finally:
            if history is not None and self._pending_history is not history:
                history.clear()

    async def _persist_admission(
        self,
        thread_id: str,
        request_id: str,
        prompt: str,
        session: AgentSession,
        account_name: str | None,
        state: WorkspacePolicyState | None,
        *,
        run_id: str | None = None,
    ) -> tuple[AdmissionRecord, asyncio.CancelledError | None]:
        args = (thread_id, request_id, prompt, session.namespace)
        account = account_name or session._binding.account_name or self.default_account
        check_account = account_name is not None
        admission_options = {
            "account_name": account,
            "check_account": check_account,
        }
        if run_id is not None:
            admission_options["run_id"] = run_id
        cancelled = None
        if state is not None and state.current.revision == 0:
            # The first policy and admission must both commit before publication.
            if type(self.store) is SQLiteServiceStore:
                (record, saved), cancelled = await self._run_journal(
                    self.store._admit,
                    *args,
                    initial_policy=state.current,
                    **admission_options,
                )
                if saved is not None and saved.revision > state.current.revision:
                    state.current = saved
                return record, cancelled
            # Preserve custom stores' public write hooks.
            saved, cancelled = await self._run_journal(
                self.store.update_workspace_policy,
                state.current,
                expected_revision=0,
            )
            state.current = saved
        record, journal_cancel = await self._run_journal(
            self.store.admit,
            *args,
            **admission_options,
        )
        return record, journal_cancel or cancelled

    def _require_no_maintenance(self, thread_id):
        if thread_id in self._maintenance_tasks:
            raise ServiceBusyError("The thread is being compacted")

    async def compact(
        self, thread_id: str, *, run_id: str | None = None
    ) -> CompactionResult:
        """Compact a paused/failed thread without admitting or resuming a run."""
        from msgflux.runtime.service.compaction import compact  # noqa: PLC0415

        return await compact(self, thread_id, run_id)

    def _schedule(
        self,
        record: AdmissionRecord,
        session: AgentSession,
        *,
        history: HistoryHandoff | None = None,
    ) -> None:
        self._require_no_maintenance(record.receipt.thread_id)
        key = (record.receipt.thread_id, record.receipt.request_id)
        if key in self._workers:
            return
        signal = AbortSignal()
        scope = session.scope(
            record.receipt.thread_id,
            run_id=record.receipt.run_id,
            signal=signal,
            account_name=record.account_name,
        )
        worker = _Worker(
            record.receipt,
            session,
            scope,
            trace_trigger=execution_trigger(),
            activity=RunActivityTracker(self._activity_settings),
        )
        self._workers[key] = worker
        self._deliveries.workers_changed()
        # Clients may be observing another thread or a nested Agent. Never adopt
        # their ContextVars, event sink, task handle, or execution lineage.
        context = contextvars.Context()
        if history is not None and history.rows:
            worker.history = history
            context.run(current_handoff.set, history)
        coroutine = self._produce(record, worker)
        try:
            worker.task = asyncio.create_task(coroutine, context=context)
        except BaseException as error:
            if self._workers.get(key) is worker:
                self._workers.pop(key, None)
            try:
                coroutine.close()
            except BaseException as cleanup_error:
                error.add_note(
                    f"Could not close unsubmitted AgentService worker coroutine: "
                    f"{cleanup_error}"
                )
            raise
        if worker.history is not None:
            self._pending_history = worker.history
        self._producer_tasks[worker.task] = worker
        worker.task.add_done_callback(self._producer_finished)

    def _producer_finished(self, task: asyncio.Task) -> None:
        worker = self._producer_tasks.pop(task, None)
        if worker is not None:
            if worker.history is not None:
                worker.history.clear()
                if self._pending_history is worker.history:
                    self._pending_history = None
            self._cache.activity_finished(worker.receipt.thread_id)
        self._observe_worker_failure(task)

    @staticmethod
    def _observe_worker_failure(task: asyncio.Task) -> None:
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                logger.error(
                    "AgentService worker failed to settle its journal", exc_info=error
                )

    async def _run_journal(self, func, *args, **kwargs):
        """Run one journal write without blocking the service event loop.

        The operation is joined even if the caller is cancelled: an in-flight
        SQLite commit must settle before its result is applied or reported.
        """
        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(
            None,
            contextvars.copy_context().run,
            partial(func, *args, **kwargs),
        )
        cancelled = None
        while not work.done():
            try:
                await asyncio.wait((work,))
            except asyncio.CancelledError as exc:
                cancelled = exc
        return work.result(), cancelled

    async def _run_read(self, func, *args, **kwargs):
        """Join one offloaded read before releasing its session or service lock."""
        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(
            None,
            contextvars.copy_context().run,
            partial(func, *args, **kwargs),
        )
        cancelled = None
        while not work.done():
            try:
                await asyncio.wait((work,))
            except asyncio.CancelledError as exc:
                cancelled = exc
        if cancelled is not None:
            if not work.cancelled():
                work.exception()
            raise cancelled
        return work.result()

    async def _run_async_read(self, awaitable):
        """Join a custom async read so cancellation cannot race resource release."""
        task = asyncio.ensure_future(awaitable)
        cancelled = None
        while not task.done():
            try:
                await asyncio.wait((task,))
            except asyncio.CancelledError as exc:
                cancelled = exc
        if cancelled is not None:
            if not task.cancelled():
                task.exception()
            raise cancelled
        return task.result()

    async def _produce(  # noqa: C901 - keep ownership and terminal cleanup together
        self, record: AdmissionRecord, worker: _Worker
    ) -> None:
        with ExitStack() as spans:
            receipt = record.receipt
            key = (receipt.thread_id, receipt.request_id)
            status: AdmissionStatus = "completed"
            error = None
            claimed = False
            span = None
            error_type = None
            execution_error: BaseException | None = None
            try:
                claimed_result, cancelled = await self._run_journal(
                    self.store._claim_receipt, record, self._owner_id
                )
                claimed = claimed_result is not None
                if claimed_result is not None:
                    # A successful claim advanced the revision. Cancellation
                    # still needs that revision to settle the worker in finally.
                    receipt = claimed_result
                    worker.receipt = receipt
                if cancelled is not None:
                    raise cancelled
                if not claimed:
                    return
                span = spans.enter_context(
                    execution_span(
                        receipt,
                        worker.session._binding.agent_id,
                        worker.trace_trigger,
                    )
                )
                status = await self._execute(record, worker)
            except TaskPauseRequestedError as exc:
                execution_error = exc
                error_type = type(exc).__name__
                status, error = "paused", exception_message(exc)
            except (AbortRequestedError, TaskInterruptRequestedError) as exc:
                execution_error = exc
                error_type = type(exc).__name__
                status, error = "interrupted", exception_message(exc)
            except asyncio.CancelledError as exc:
                execution_error = exc
                error_type = "CancelledError"
                status, error = "interrupted", "Service worker cancelled"
                raise
            except Exception as exc:
                execution_error = exc
                if not claimed:
                    raise
                error_type = type(exc).__name__
                status, error = "failed", exception_message(exc)
                logger.exception(
                    "AgentService run failed: thread_id=%s run_id=%s "
                    "request_id=%s admission_revision=%s error_type=%s",
                    receipt.thread_id,
                    receipt.run_id,
                    receipt.request_id,
                    receipt.revision,
                    error_type,
                )
            except BaseException as exc:
                execution_error = exc
                error_type = type(exc).__name__
                status, error = "failed", exception_message(exc)
                raise
            finally:
                try:
                    if claimed:
                        await self._finish_worker_run(
                            receipt, status, error, execution_error
                        )
                    if span is not None:
                        finish_execution_span(span, status, error_type)
                finally:
                    self._workers.pop(key, None)
                    self._deliveries.workers_changed()
                # A policy can change while the model/approval preparation is still
                # running. Reevaluate only after that worker has finished its Agent
                # context and durably paused; never overlap the two executions.
                if status == "paused":
                    await self._resume_quiescent_policy(worker, key)

    async def _finish_worker_run(
        self,
        receipt: AdmissionReceipt,
        status: AdmissionStatus,
        error: str | None,
        execution_error: BaseException | None,
    ) -> None:
        try:
            _result, cancelled = await self._run_journal(
                self.store.finish, receipt, self._owner_id, status, error
            )
        except BaseException as settlement_error:
            if isinstance(execution_error, asyncio.CancelledError):
                logger.error(
                    "AgentService worker cancellation could not be settled "
                    "in the journal",
                    exc_info=settlement_error,
                )
                raise execution_error from settlement_error
            if execution_error is not None:
                raise BaseExceptionGroup(
                    "Run execution and journal settlement failed",
                    [execution_error, settlement_error],
                ) from None
            raise
        if cancelled is not None and execution_error is None:
            raise cancelled

    async def _resume_quiescent_policy(self, worker, key):
        if self._closed:
            return
        async with self._lock:
            if key in self._workers:
                return
            resumed, blocked = self._resume_policy_batch(
                worker.session, worker.receipt.thread_id
            )
            if resumed is not None or blocked is not None:
                self._publish_policy_update(
                    worker.session,
                    worker.session.workspace_policy_state.current,
                    resumed,
                    blocked,
                )

    @staticmethod
    async def _execute(record: AdmissionRecord, worker: _Worker) -> AdmissionStatus:
        status: AdmissionStatus = "completed"
        with worker.session.context(worker.scope):
            apply_admitted_effort(record, worker)
            async with aclosing(
                worker.session.agent.stream_events(record.prompt, scope=worker.scope)
            ) as events:
                async for event in events:
                    worker.activity.observe(event)
                    if (
                        event.run_id == worker.receipt.run_id
                        and len(event.source_path) == 1
                        and event.type == EventType.RUN_END
                    ):
                        outcome = event.data.get("outcome")
                        if outcome in {"completed", "interrupted", "failed"}:
                            status = outcome
        return status

    def receipt(self, thread_id: str, request_id: str) -> AdmissionReceipt:
        receipt = self.store._get_receipt(thread_id, request_id)
        if receipt is None:
            raise KeyError(request_id)
        return receipt

    def receipt_for_run(self, thread_id: str, run_id: str) -> AdmissionReceipt:
        """Look up an admission by its durable execution identity."""
        receipt = self.store._get_receipt(thread_id, run_id, by_run=True)
        if receipt is None:
            raise KeyError(run_id)
        return receipt

    async def run_activity(self, thread_id: str, run_id: str) -> RunActivity:
        """Read bounded local activity without loading a session or checkpoint.

        Event ages describe what this service last observed, not the worker's
        current stack or a determination that it is stuck. Live labels disappear
        when their worker settles; admission status remains durable.
        """
        receipt, worker = await self._activity_worker(thread_id, run_id)
        if worker is None:
            return RunActivity(
                thread_id=thread_id, run_id=run_id, status=receipt.status
            )
        return worker.activity.snapshot(
            receipt, interrupted=worker.scope.abort_signal.aborted
        )

    async def _activity_worker(self, thread_id, run_id):
        """Read the receipt off-loop, then resolve local ownership briefly."""
        self._require_open()
        receipt = None
        for _ in range(2):
            receipt = await self._run_read(self.receipt_for_run, thread_id, run_id)
            async with self._lock:
                self._require_open()
                worker = self._workers.get((thread_id, receipt.request_id))
                if (
                    worker is None
                    or worker.receipt.run_id != run_id
                    or worker.task is None
                    or worker.task.done()
                ):
                    worker = None
                if worker is not None or receipt.status not in {"accepted", "running"}:
                    return receipt, worker
        return receipt, None

    async def run_tool_calls(
        self,
        thread_id: str,
        run_id: str,
        *,
        limit: int | None = None,
    ) -> RunToolCalls:
        """Read bounded call previews without loading history or live sessions."""
        limit = self._activity_settings.limit(limit)
        receipt, worker = await self._activity_worker(thread_id, run_id)
        return RunToolCalls(
            thread_id=thread_id,
            run_id=run_id,
            status=receipt.status,
            local_worker=worker is not None,
            tool_calls=worker.activity.tool_calls(limit) if worker else (),
        )

    async def _aread_receipt(
        self, thread_id: str, request_id: str, *, require_waitable: bool
    ) -> AdmissionReceipt:
        """Keep journal lock waits off the loop and worker ownership on it."""
        key = (thread_id, request_id)
        while True:
            worker = self._workers.get(key)
            receipt = await asyncio.to_thread(self.receipt, thread_id, request_id)
            if not require_waitable:
                return receipt
            # A worker can finish or be replaced between the SELECT and
            # delivery to the loop. Re-read before reporting lost ownership.
            if worker is self._workers.get(key):
                return self._check_waitable(receipt)

    def _wait_receipt(self, thread_id: str, request_id: str) -> AdmissionReceipt:
        """Read a receipt only when this service can wait for its live attempt."""
        return self._check_waitable(self.receipt(thread_id, request_id))

    def _check_waitable(self, receipt: AdmissionReceipt) -> AdmissionReceipt:
        if (
            receipt.status in {"accepted", "running"}
            and (receipt.thread_id, receipt.request_id) not in self._workers
        ):
            raise ServiceRecoveryRequiredError("This service does not own that attempt")
        return receipt

    async def wait(self, thread_id: str, request_id: str) -> AdmissionReceipt:
        """Wait for this attempt; cancelling the waiter leaves work running."""
        key = (thread_id, request_id)
        while True:
            worker = self._workers.get(key)
            if worker is not None:
                # Completion of a cancelled worker is not cancellation of its observer.
                await asyncio.wait((worker.task,))
                if worker.task.cancelled():
                    receipt = await self._aread_receipt(
                        thread_id, request_id, require_waitable=False
                    )
                    if receipt.status not in {"accepted", "running"}:
                        return receipt
                # Preserve execution/settlement errors without a terminal receipt.
                worker.task.result()
                replacement = self._workers.get(key)
                if replacement is not None and replacement is not worker:
                    continue
            receipt = await self._aread_receipt(
                thread_id, request_id, require_waitable=True
            )
            if receipt.status not in {"accepted", "running"}:
                return receipt
            replacement = self._workers.get(key)
            if (
                replacement is not None
                and replacement.task is not None
                and not replacement.task.done()
            ):
                continue
            raise ServiceRecoveryRequiredError("This service does not own that attempt")

    @_supports_chatml
    @asynccontextmanager
    async def watch(
        self,
        thread_id: str,
        *,
        event_buffer_limit: int | None = None,
        limit: int | None = None,
        _chatml=False,
    ):
        """Attach to existing Agent watch; observer disposal has no execution effect."""
        watcher = await self._attach_watcher(
            thread_id, event_buffer_limit, limit, chatml=_chatml
        )
        try:
            yield watcher
        finally:
            self._watchers.discard(watcher)
            await watcher.aclose()

    @staticmethod
    def _observation_policy(session):
        if not session._managed:
            return session.agent._get_effective_approvals()
        if session.checkpoint_store is not None:
            return session.agent._get_workspace_approvals(force=True)
        return None

    @asynccontextmanager
    async def _observation_session(self, thread_id):
        """Keep the read's session alive through cancellation and shutdown."""
        self._require_open()
        finished = asyncio.Event()
        self._observation_reads.add(finished)
        try:
            async with self._use_session(thread_id) as session:
                self._require_open()
                yield session
        finally:
            self._observation_reads.discard(finished)
            finished.set()

    async def _attach_watcher(
        self, thread_id, event_buffer_limit, limit=None, *, chatml=False
    ):
        """Pin dependencies only while subscribing and reading the snapshot."""
        watcher = None
        try:
            async with self._observation_session(thread_id) as session:
                with session.context(session.scope(thread_id)):
                    options = {"limit": limit} if limit is not None else {}
                    options.update(_projection_options(session.agent.watch, chatml))
                    watcher = session.agent.watch(
                        thread_id,
                        approvals=self._observation_policy(session),
                        event_buffer_limit=event_buffer_limit,
                        **options,
                    )
                    await watcher.__aenter__()
                self._require_open()
                self.store.thread(thread_id)
                self._watchers.add(watcher)
                return watcher
        except BaseException:
            if watcher is not None:
                self._watchers.discard(watcher)
                await watcher.aclose()
            raise

    @_supports_chatml
    async def snapshot(
        self,
        thread_id: str,
        *,
        limit: int | None = None,
        at_item_id: str | None = None,
        _chatml=False,
    ):
        """Read the thread's current projection without attaching a watcher."""
        async with self._observation_session(thread_id) as session:
            with session.context(session.scope(thread_id)):
                snapshot = await session.agent.observation_snapshot(
                    thread_id,
                    approvals=self._observation_policy(session),
                    limit=limit,
                    at_item_id=at_item_id,
                    **_projection_options(session.agent.observation_snapshot, _chatml),
                )
            self._require_open()
            self.store.thread(thread_id)
            return snapshot

    async def active_runs(self) -> tuple[AdmissionReceipt, ...]:
        """Snapshot root runs executing in this service, without loading sessions.

        Includes scheduled workers and workers draining an interruption request.
        Saved checkpoints and background tasks do not establish live ownership.
        """
        async with self._lock:
            self._require_open()
            return tuple(
                worker.receipt
                for worker in self._workers.values()
                if worker.task is not None and not worker.task.done()
            )

    async def interrupt(self, thread_id: str, run_id: str) -> bool:
        """Explicitly signal only the selected locally owned run."""
        async with self._lock:
            self._require_open()
            worker = self._worker_for_run(thread_id, run_id)
            if worker is None:
                return False
            worker.activity.request_interrupt()
            worker.scope.abort_signal.abort("Service run interrupted")
            return True

    def _worker_for_run(self, thread_id: str, run_id: str) -> _Worker | None:
        return next(
            (
                worker
                for worker in self._workers.values()
                if worker.receipt.thread_id == thread_id
                and worker.receipt.run_id == run_id
            ),
            None,
        )

    def _active_worker_for_thread(self, thread_id: str) -> _Worker | None:
        """Return the thread's single live root worker, or refuse ambiguity.

        At most one worker per thread is expected. Choosing silently between
        two would steer the wrong run, so ambiguity is a retryable busy state.
        """
        workers = [
            worker
            for worker in self._workers.values()
            if worker.receipt.thread_id == thread_id
            and worker.task is not None
            and not worker.task.done()
        ]
        if len(workers) > 1:
            raise ServiceBusyError(
                "The thread has more than one active run; retry after they settle"
            )
        return workers[0] if workers else None

    def _publish_user_message_locked(
        self,
        worker: _Worker,
        content: str,
        *,
        aborted_message: str,
        closed_message: str,
        delivery: ThreadDelivery | None = None,
    ):
        """Publish user content through the worker's existing AgentInbox.

        Callers hold ``self._lock``. The run keeps its own inbox gate and
        interruption state; this helper never reopens a sealed run, never
        admits another run, and never redirects content to a different one.
        """
        receipt = worker.receipt
        if worker.scope.abort_signal.aborted:
            raise ServiceBusyError(aborted_message)
        inbox = worker.session.agent_inbox or worker.session.agent.agent_inbox
        try:
            target = inbox.fork(
                namespace=worker.session.namespace,
                thread_id=receipt.thread_id,
                run_id=receipt.run_id,
            )
            if delivery:
                return target.publish(
                    {
                        "notification_id": delivery.delivery_id,
                        "dedupe_key": delivery.delivery_id,
                        "source": "incoming_message",
                        "ref": delivery.delivery_id,
                        "metadata": {
                            "origin": delivery.source,
                            "description": "Thread delivery",
                            "content": content,
                        },
                    }
                )
            return target.user_message(content)
        except AgentInboxClosedError as error:
            raise ServiceBusyError(closed_message) from error

    async def start(self) -> None:
        """Resume persisted deliveries after registering the service factories."""
        self._require_open()
        await self.mcp_registry.start()
        self._deliveries.start()
        self.start_subscriptions()

    async def list_deliveries(
        self, *, failed: bool = False, limit: int = 50
    ) -> tuple[DeliveryInfo, ...]:
        """Inspect recent deliveries without materializing event bodies or sessions."""
        self._require_open()
        return self.store.list_deliveries(failed=failed, limit=limit)

    async def inspect_delivery(self, delivery_id: str) -> DeliveryInfo:
        self._require_open()
        return self.store.inspect_delivery(delivery_id)

    async def retry_delivery(self, delivery_id: str) -> DeliveryInfo:
        """Requeue a dead letter once, preserving its original delivery ID."""
        self._require_open()
        self._notify_before_write()
        item = self.store.retry_delivery(delivery_id)
        self._deliveries.start()
        return item

    async def agent_activity(
        self, agent_id: str, *, limit: int = 50
    ) -> tuple[DeliveryInfo, ...]:
        """List recent deliveries for this registration across its threads."""
        self._require_open()
        if agent_id not in self._factories:
            raise KeyError(agent_id)
        return self.store.list_deliveries(agent_id=agent_id, limit=limit)

    async def agents_status(self) -> tuple[AgentDeliveryStatus, ...]:
        """Read listener, delivery and worker counts without creating agents."""
        running = Counter(
            self.store.thread(receipt.thread_id).agent_id
            for receipt in await self.active_runs()
        )
        subscriptions = self.store._listener_counts(self._subscriptions.retrying)
        counts = self.store._delivery_counts()
        return tuple(
            AgentDeliveryStatus(
                name,
                running[name],
                *subscriptions.get(name, (0, 0)),
                *counts.get(name, (0, 0, None)),
            )
            for name in self._factories
        )

    async def schedule_thread(
        self, thread_id: str, content: str, schedule: str
    ) -> ThreadDelivery:
        """Schedule a one-shot steer using a duration or an offset-aware ISO time."""
        return await self.enqueue_delivery(
            thread_id,
            content,
            source="schedule",
            deduplication_key=uuid4().hex,
            available_at=parse_schedule(schedule),
        )

    async def list_schedules(self, thread_id: str) -> tuple[ThreadDelivery, ...]:
        """Return outstanding schedules in chronological order."""
        self._require_open()
        return self.store.list_schedules(thread_id)

    async def cancel_schedule(self, thread_id: str, delivery_id: str) -> ThreadDelivery:
        """Cancel a pending schedule before the dispatcher claims it."""
        self._require_open()
        self._notify_before_write()
        return self.store.cancel_schedule(thread_id, delivery_id)

    async def enqueue_delivery(
        self,
        thread_id: str,
        content: str,
        *,
        source: str,
        deduplication_key: str,
        _coalesce: CoalescePolicy | None = None,
        payload: dict | None = None,
        available_at: float | None = None,
        expires_at: float | None = None,
    ) -> ThreadDelivery:
        """Persist a one-shot input, deduplicated within its thread and source."""
        item = self._prepare_delivery(
            thread_id,
            content,
            source=source,
            deduplication_key=deduplication_key,
            payload=payload,
            available_at=available_at,
            expires_at=expires_at,
        )
        return await self._deliveries.enqueue(item, deduplication_key, _coalesce)

    async def _append_event(
        self, thread_id, content, *, _coalesce, deduplication_key, **options
    ):
        """Listeners need only an acknowledgement, never the growing payload."""
        item = self._prepare_delivery(
            thread_id, content, deduplication_key=deduplication_key, **options
        )
        await self._deliveries.enqueue(
            item, deduplication_key, _coalesce, receipt_only=True
        )

    def _prepare_delivery(
        self,
        thread_id,
        content,
        *,
        source,
        deduplication_key,
        payload=None,
        available_at=None,
        expires_at=None,
    ):
        self._require_open()
        validate_identifier(thread_id, "thread_id")
        validate_identifier(content, "content")
        validate_identifier(source, "source")
        validate_identifier(deduplication_key, "deduplication_key")
        if payload is not None and not isinstance(payload, dict):
            raise TypeError("payload must be a dictionary")
        for stamp in (available_at, expires_at):
            if stamp is not None and (
                type(stamp) not in (float, int) or not math.isfinite(stamp)
            ):
                raise ValueError("Delivery timestamps must be finite Unix seconds")
        self._notify_before_write()
        return ThreadDelivery(
            uuid4().hex,
            thread_id,
            source,
            content,
            time() if available_at is None else available_at,
            "pending",
            expires_at,
            payload,
        )

    async def event_source_status(self) -> tuple[EventSourceStatus, ...]:
        """Inspect registered listeners without activating an agent or a stream."""
        self._require_open()
        return self._subscriptions.status()

    def register_event_source(
        self, name: str, source: EventSource, *, owned: bool = False
    ) -> None:
        """Bind an adapter before startup. Set owned to close it with the service."""
        self._require_open()
        self.event_sources.register(name, source, owned=owned)

    def start_subscriptions(self) -> None:
        """Restore persisted listeners after registering event sources."""
        self._require_open()
        self._subscriptions.start()

    async def subscribe_agent(
        self,
        agent_id: str,
        *,
        server: str,
        event: str,
        source: str = "mcp",
        arguments: dict | None = None,
        filters: dict | None = None,
        once: bool = False,
        expires_at: float | None = None,
        event_ttl: float | None = None,
        min_interval: float = 0.0,
        coalesce: CoalescePolicy | None = None,
        routing: str = "inbox",
        conversation_key: str = "data.thread",
    ) -> AgentSubscription:
        """Persist a listener without loading the target agent."""
        self._require_open()
        return self._subscriptions.subscribe_agent(
            agent_id,
            server=server,
            event=event,
            source=source,
            arguments=arguments,
            filters=filters,
            once=once,
            expires_at=expires_at,
            event_ttl=event_ttl,
            min_interval=min_interval,
            coalesce=coalesce,
            routing=routing,
            conversation_key=conversation_key,
        )

    async def list_agent_subscriptions(
        self, agent_id: str
    ) -> tuple[AgentSubscription, ...]:
        """Return active and retrying listeners for this agent."""
        self._require_open()
        return self._subscriptions.list(agent_id, agent=True)

    async def unsubscribe_agent(self, agent_id: str, subscription_id: str) -> None:
        """Stop future intake without retracting already accepted deliveries."""
        self._require_open()
        self._notify_before_write()
        if not self.store._remove_subscription(agent_id, subscription_id, agent=True):
            raise KeyError(subscription_id)
        await self._subscriptions.stop((subscription_id,))

    async def subscribe_thread(
        self,
        thread_id: str,
        *,
        server: str,
        event: str,
        source: str = "mcp",
        arguments: dict | None = None,
        filters: dict | None = None,
        once: bool = False,
        expires_at: float | None = None,
        event_ttl: float | None = None,
        min_interval: float = 0.0,
        coalesce: CoalescePolicy | None = None,
    ) -> ThreadSubscription:
        """Persist a listener without loading the target agent."""
        self._require_open()
        return self._subscriptions.subscribe(
            thread_id,
            server=server,
            event=event,
            source=source,
            arguments=arguments,
            filters=filters,
            once=once,
            expires_at=expires_at,
            event_ttl=event_ttl,
            min_interval=min_interval,
            coalesce=coalesce,
        )

    async def list_thread_subscriptions(
        self, thread_id: str
    ) -> tuple[ThreadSubscription, ...]:
        """Return active and retrying listeners for this thread."""
        self._require_open()
        return self._subscriptions.list(thread_id)

    async def unsubscribe_thread(self, thread_id: str, subscription_id: str) -> None:
        """Stop future intake without retracting already accepted deliveries."""
        self._require_open()
        self._notify_before_write()
        if not self.store._remove_subscription(thread_id, subscription_id):
            raise KeyError(subscription_id)
        await self._subscriptions.stop((subscription_id,))

    async def steer_thread(self, thread_id: str, content: str) -> ThreadSteerResult:
        """Queue into a live run or admit a new prompt on a genuinely idle thread.

        The activity decision and, when idle, the admission happen under the
        same lock, so two concurrent steers cannot start two workers. A live
        run keeps the strict inbox boundary: once it seals its inbox for
        finalization, or while it drains an interruption request, the call
        raises a retryable :class:`ServiceBusyError` instead of admitting a
        second run or reporting a message as queued.

        This entry point adds no notification journal and no idempotency: a
        repeated call publishes or admits again. Callers must not resend after
        an uncertain transport failure.
        """
        return await self._steer_thread(thread_id, content)

    def _check_agent_capacity(self, delivery: ThreadDelivery | None):
        if delivery is None:
            return
        if len(self._workers) >= self.delivery_policy.max_active_runs:
            raise _DeliveryCapacityError("Service at delivery capacity")
        limit = self.delivery_policy.max_agent_event_runs
        if not delivery.payload or len(self._workers) < limit:
            return
        agent_id = delivery.payload.get("agent_id")
        if not isinstance(agent_id, str) or "subscription_id" not in delivery.payload:
            return
        routes = self.store._agent_route_threads(agent_id)
        if sum(thread in routes for thread, _ in self._workers) >= limit:
            raise _DeliveryCapacityError("Agent at event conversation capacity")

    async def _steer_thread(
        self, thread_id: str, content: str, delivery: ThreadDelivery | None = None
    ) -> ThreadSteerResult:
        if not isinstance(content, str):
            raise TypeError("content must be a string")
        if not content.strip():
            raise ValueError("`content` must be a non-empty string")
        validate_identifier(thread_id, "thread_id")
        async with self._lock:
            self._require_open()
            self._require_no_maintenance(thread_id)
            if delivery:
                delivery.require_fresh()
                receipt = self.store._get_receipt(thread_id, delivery.delivery_id)
                if receipt:
                    return ThreadSteerResult(
                        thread_id=thread_id,
                        run_id=receipt.run_id,
                        request_id=receipt.request_id,
                        status="started",
                    )
            worker = self._active_worker_for_thread(thread_id)
            if worker is not None:
                return self._steer_running_locked(worker, content, delivery)
            self._check_agent_capacity(delivery)
        # Only the idle path needs a live Agent. Loading it may await, so it runs
        # outside the lock and re-checks activity before admitting.
        async with self._use_session(thread_id) as session:
            proof = await self._prevalidate_history(session, thread_id)
            async with self._lock:
                self._require_open()
                self._require_no_maintenance(thread_id)
                if delivery:
                    delivery.require_fresh()
                worker = self._active_worker_for_thread(thread_id)
                if worker is not None:
                    return self._steer_running_locked(worker, content, delivery)
                self._check_agent_capacity(delivery)
                receipt = await self._admit_prompt_locked(
                    session,
                    thread_id,
                    content,
                    delivery.delivery_id if delivery else uuid4().hex,
                    proof=proof,
                )
                return ThreadSteerResult(
                    thread_id=thread_id,
                    run_id=receipt.run_id,
                    status="started",
                    request_id=receipt.request_id,
                )

    def _steer_running_locked(
        self, worker: _Worker, content: str, delivery: ThreadDelivery | None = None
    ) -> ThreadSteerResult:
        """Queue content into a live run while the caller holds the lock."""
        notice = self._publish_user_message_locked(
            worker,
            content,
            delivery=delivery,
            aborted_message=(
                "The run is draining an interruption request; retry after it settles"
            ),
            closed_message=(
                "The target run no longer accepts steering; retry as a new prompt "
                "after it settles"
            ),
        )
        return ThreadSteerResult(
            thread_id=worker.receipt.thread_id,
            run_id=worker.receipt.run_id,
            status="queued",
            notification_id=notice.notification_id,
        )

    async def steer(self, thread_id: str, run_id: str, content: str):
        """Publish a user message through the run's existing AgentInbox."""
        async with self._lock:
            self._require_open()
            worker = self._worker_for_run(thread_id, run_id)
            if worker is None:
                raise ServiceBusyError("The target run is not active in this service")
            return self._publish_user_message_locked(
                worker,
                content,
                aborted_message="The target run is not active in this service",
                closed_message="The target run no longer accepts steering",
            )

    def _recover_approval_owner(self, session, record):
        """Use local host evidence to adopt only an unexecuted approval batch."""
        from msgflux.runtime.service.recovery import (  # noqa: PLC0415
            validate_approval_recovery,
        )

        if self._owner_lease is None:
            raise ServiceRecoveryRequiredError("Establish old-worker quiescence first")
        with self._owner_lease.reclaim(record.owner_id):
            validate_approval_recovery(self, session, record)
            return self.store.adopt_paused(record, self._owner_id)

    async def resume(
        self,
        thread_id: str,
        request_id: str,
        *,
        worker_stopped: bool = False,
    ) -> AdmissionReceipt:
        """Trusted-host recovery, never an implicit retry of a started input.

        The local daemon may verify its old owner's lifetime lock for a paused,
        unexecuted approval batch. Otherwise ``worker_stopped`` is an explicit
        host assertion of quiescence, never inferred from elapsed time.
        A started run without a checkpoint stays uncertain.
        Workspace and approvals remain subject to Agent's recovery validation.
        """
        if not isinstance(worker_stopped, bool):
            raise TypeError("worker_stopped must be a host-supplied bool")
        async with self._use_session(thread_id) as session:
            async with self._lock:
                self._require_no_maintenance(thread_id)
                record = self.store.get(thread_id, request_id)
                if record is None:
                    raise KeyError(request_id)
                if record.namespace != session.namespace:
                    raise ServiceConflictError(
                        "The host changed the checkpoint namespace"
                    )
                if (thread_id, request_id) in self._workers:
                    raise ServiceBusyError("The attempt still has a local worker")
                self._notify_before_write()
                if record.receipt.status == "accepted":
                    self._schedule(record, session)
                    return record.receipt
                if record.receipt.status in {"completed", "interrupted"}:
                    return record.receipt
                if record.owner_id != self._owner_id and not worker_stopped:
                    record = self._recover_approval_owner(session, record)
                state = self._recovery_checkpoint(session, record.receipt)
                record = self.store.prepare_resume(record)
                if state.get("status") in {"completed", "interrupted"}:
                    if not self.store.claim(record, self._owner_id):
                        raise ServiceConflictError("Another worker claimed recovery")
                    claimed = self.receipt(thread_id, request_id)
                    return self.store.finish(claimed, self._owner_id, state["status"])
                self._schedule(record, session)
                return record.receipt

    async def resume_checkpoint(
        self,
        thread_id: str,
        run_id: str,
        *,
        worker_stopped: bool = False,
    ) -> AdmissionReceipt:
        """Resume by run identity, including checkpoints predating the service.

        Importing a checkpoint without an admission requires a trusted host to
        establish worker quiescence. The saved context remains authoritative;
        no original input is reconstructed or resent as a new run.
        """
        if not isinstance(worker_stopped, bool):
            raise TypeError("worker_stopped must be a host-supplied bool")
        validate_identifier(run_id, "run_id")
        async with self._use_session(thread_id) as session:
            async with self._lock:
                self._require_no_maintenance(thread_id)
                record = self.store.get_for_run(thread_id, run_id)
                if record is None:
                    if not worker_stopped:
                        raise ServiceRecoveryRequiredError(
                            "Establish old-worker quiescence before importing "
                            "a checkpoint"
                        )
                    receipt = AdmissionReceipt(
                        thread_id, f"checkpoint:{run_id}", run_id, "running"
                    )
                    state = self._recovery_checkpoint(session, receipt)
                    saved_scope = state.get("scope")
                    saved_account = (
                        saved_scope.get("account_name")
                        if isinstance(saved_scope, dict)
                        else None
                    )
                    if saved_account is not None:
                        saved_account = self._validate_account_name(saved_account)
                    self._notify_before_write()
                    record = self.store.adopt_checkpoint(
                        thread_id, run_id, session.namespace, saved_account
                    )
                request_id = record.receipt.request_id
        return await self.resume(thread_id, request_id, worker_stopped=worker_stopped)

    @staticmethod
    def _recovery_checkpoint(session: AgentSession, receipt: AdmissionReceipt):
        store = session.checkpoint_store
        state = (
            store.load_state(session.namespace, receipt.thread_id, receipt.run_id)
            if store is not None
            else None
        )
        if state is None:
            raise ServiceRecoveryRequiredError("A started run has no checkpoint")
        try:
            session.agent._validated_checkpoint_messages(state)
        except ValueError as error:
            raise ServiceRecoveryRequiredError(
                f"The checkpoint conversation history is malformed: {error}"
            ) from error
        latest = store.load_latest_run(session.namespace, receipt.thread_id)
        if (
            state.get("status") not in {"completed", "interrupted"}
            and latest is not None
            and latest.get("scope", {}).get("run_id") != receipt.run_id
        ):
            raise ServiceRecoveryRequiredError(
                "Only the latest unfinished run can resume"
            )
        with session.context(session.scope(receipt.thread_id, run_id=receipt.run_id)):
            AgentService._validate_command_receipts(session, state)
            session.agent._validate_checkpoint_workspace(state)
        return state

    async def aclose(self) -> None:
        """Stop admissions, join foreground work, then close factory-owned resources.

        Cancellation of this wait leaves shutdown running. Non-cooperative code
        can delay shutdown; this method does not forcibly kill external workers.
        Borrowed stores remain open for host inspection and recovery.
        """
        async with self._lock:
            if self._shutdown_task is None:
                self._closed = True
                self._shutdown_task = asyncio.create_task(
                    self._shutdown(), context=contextvars.Context()
                )
            task = self._shutdown_task
        await asyncio.shield(task)

    async def _shutdown(self) -> None:
        await self._deliveries.close()
        await self._subscriptions.stop(tuple(self._subscriptions.tasks))
        maintenance = tuple(self._maintenance_tasks.values())
        for task in maintenance:
            task.cancel()
        if maintenance:
            await asyncio.gather(*maintenance, return_exceptions=True)
        workers = tuple(self._producer_tasks.values())
        for worker in workers:
            worker.scope.abort_signal.abort("AgentService shutdown")
        errors = []
        for result in await asyncio.gather(
            *(worker.task for worker in workers), return_exceptions=True
        ):
            if isinstance(result, Exception):
                errors.append(result)
        # An observation may still be reading a session's checkpoint store.
        await asyncio.gather(*(read.wait() for read in self._observation_reads))
        for watcher in tuple(self._watchers):
            await watcher.aclose()
        self._watchers.clear()
        errors.extend(await self._cache.close_all())
        try:
            await self.event_sources.aclose()
        except Exception as error:
            errors.append(error)
        try:
            await self.mcp_registry.aclose()
        except Exception as error:
            errors.append(error)
        if errors:
            raise ExceptionGroup("AgentService shutdown failed", errors)
