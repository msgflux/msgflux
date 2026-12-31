# ruff: noqa: A002

import asyncio
import contextvars
import logging
import warnings
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from threading import RLock
from typing import (
    Any,
    Dict,
    List,
    Literal,
    Mapping,
    Optional,
    Union,
)

from msgflux.chat_messages import ChatMessages
from msgflux.data.stores.base import CheckpointConflictError
from msgflux.data.stores.history import (
    _projection_options,
    _supports_chatml,
    validate_history_window,
)
from msgflux.data.stores.observation import observe_checkpoints
from msgflux.exceptions import (
    AbortRequestedError,
    TaskInterruptRequestedError,
    TaskPauseRequestedError,
)
from msgflux.nn.extensions.base import (
    AgentExtension,
    AgentExtensionHandle,
    _AgentToolsExtension,
    _extension_snapshot,
    _ExtensionHook,
    _get_extension_snapshot,
)
from msgflux.nn.extensions.skills import SkillsExtension
from msgflux.nn.hooks import Hook
from msgflux.nn.hooks.events import (
    OutputContext,
    RunEndContext,
)
from msgflux.nn.modules.agent.context import (
    _CURRENT_AGENT_CONTEXT,
    _UNSET,
    _agent_context,
    _BeforeRunEndHookError,
    _require_lifecycle_payload,
    _same_agent_invocation,
)
from msgflux.nn.modules.container import ModuleDict
from msgflux.runtime.abort import AbortSignal
from msgflux.runtime.context import (
    ExecutionScope,
    _get_execution_scope_ceiling,
    execution_context,
    get_execution_context,
)
from msgflux.runtime.event_hub import ThreadWatcher, get_event_hub
from msgflux.runtime.permissions import intersect_permissions

_AGENT_EVENT_STREAM_ROOT = ContextVar("msgflux_agent_event_stream_root", default=None)
logger = logging.getLogger(__name__)


def _note_terminal_hook_failure(primary_error: BaseException, hook_error: Exception):
    primary_error.add_note(
        "before_run_end hook failed during terminal settlement: "
        f"{type(hook_error).__name__}: {hook_error}"
    )


def _can_transfer_store_history(store) -> bool:
    # Look up the capability on the class so a delegating proxy cannot
    # accidentally inherit a wrapped store's ownership guarantee.
    transfer = getattr(type(store), "_can_transfer_history", None)
    return callable(transfer) and transfer(store) is True


def _seal_terminal_steering(agent, messages, primary_error: BaseException) -> None:
    """Close steering admission before settling a run, preserving its failure."""
    try:
        agent._seal_steering(messages, force=True)
    except BaseException as seal_error:
        note = (
            "Steering inbox could not be sealed during terminal settlement: "
            f"{type(seal_error).__name__}: {seal_error}"
        )
        if isinstance(
            primary_error,
            (
                AbortRequestedError,
                TaskInterruptRequestedError,
                TaskPauseRequestedError,
                asyncio.CancelledError,
            ),
        ):
            primary_error.add_note(note)
            raise primary_error from seal_error
        raise BaseExceptionGroup(
            "Terminal settlement and steering inbox sealing failed",
            [primary_error, seal_error],
        ) from None


@contextmanager
def _warn_after_commit(event, outcome):
    try:
        yield
    except (Exception, asyncio.CancelledError) as hook_error:
        warnings.warn(
            f"{event} hook failed after {outcome} run commit: {hook_error}",
            RuntimeWarning,
            stacklevel=3,
        )


class AgentLifecycleMixin:
    """Agent extension, lifecycle-hook, event-stream, and watch behavior."""

    def watch_commits(
        self,
        thread_id: str,
        run_id: str,
        *,
        after=None,
        limit: int = 100,
        poll_interval: float = 0.1,
    ):
        """Observe persisted commits with reconnect cursors, unlike live watch()."""
        store = self._get_effective_checkpoint_store(thread_id)
        if store is None:
            raise ValueError("watch_commits requires a checkpoint store")
        return observe_checkpoints(
            store,
            self.get_module_name(),
            thread_id,
            run_id,
            after=after,
            limit=limit,
            poll_interval=poll_interval,
        )

    def _initialize_extensions(self) -> None:
        self._extension_lock = RLock()
        self.extensions = ModuleDict()
        self._extension_hook_handles: dict[str, list[Any]] = {}
        self._extension_library_handles: dict[str, Any] = {}
        self._extension_capabilities: dict[str, frozenset[str]] = {}
        self._extension_refcounts: dict[str, int] = {}
        self._pending_extensions: dict[str, AgentExtension] = {}
        self._extension_async_cleanup_waiters: dict[str, Any] = {}
        self._extension_async_cleanup_tasks: dict[str, asyncio.Task] = {}

    def _set_extensions(
        self,
        extensions: Union[List[AgentExtension], Mapping[str, AgentExtension]],
    ) -> None:
        entries = (
            extensions.items()
            if isinstance(extensions, Mapping)
            else ((extension.name, extension) for extension in extensions)
        )
        for name, extension in entries:
            self.register_extension(name, extension)

    def register_extension(
        self,
        name: str,
        extension: AgentExtension,
    ) -> AgentExtensionHandle:
        """Install a named extension and return its ownership handle."""
        with self._extension_lock:
            return self._register_extension(name, extension)

    def _register_extension(
        self,
        name: str,
        extension: AgentExtension,
    ) -> AgentExtensionHandle:
        self._validate_extension_registration(name, extension)
        extension_hooks = tuple(extension.hooks())
        extension_tools = tuple(extension.tools())
        extension_capabilities = self._validate_extension_capabilities(
            name,
            extension.capabilities(),
        )
        hook_handles = []
        library_handle = None
        try:
            if extension_tools:
                contribution = _AgentToolsExtension(name, extension_tools)
                library_handle = self.tool_library.register_extension(
                    contribution.name,
                    contribution,
                )
            for hook in extension_hooks:
                hook_handles.append(self._register_extension_hook(name, hook))
            self.extensions[name] = extension
            self._extension_hook_handles[name] = hook_handles
            self._extension_capabilities[name] = extension_capabilities
            if library_handle is not None:
                self._extension_library_handles[name] = library_handle
            self._extension_refcounts[name] = 0
            extension._bind_agent(self)
            extension.on_register(self)
        except Exception:
            extension._unbind_agent()
            if name in self.extensions:
                del self.extensions[name]
            self._extension_capabilities.pop(name, None)
            for handle in reversed(hook_handles):
                handle.remove()
            if library_handle is not None:
                library_handle.remove()
            raise
        return AgentExtensionHandle(self, name)

    @staticmethod
    def _validate_extension_capabilities(
        extension_name: str,
        capabilities: Any,
    ) -> frozenset[str]:
        if isinstance(capabilities, (str, bytes)):
            raise TypeError(
                f"Extension `{extension_name}` capabilities must be an iterable "
                "of names, not a single string"
            )
        try:
            values = tuple(capabilities)
        except TypeError as error:
            raise TypeError(
                f"Extension `{extension_name}` capabilities must be iterable"
            ) from error
        for capability in values:
            if not isinstance(capability, str) or not capability.strip():
                raise ValueError(
                    f"Extension `{extension_name}` capability names must be "
                    "non-empty strings"
                )
        if len(values) != len(set(values)):
            raise ValueError(
                f"Extension `{extension_name}` declares duplicate capabilities"
            )
        return frozenset(values)

    def _validate_extension_registration(
        self,
        name: str,
        extension: AgentExtension,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("`name` must be a non-empty string")
        if not isinstance(extension, AgentExtension):
            raise TypeError(
                f"`extension` must be an AgentExtension, given `{type(extension)}`"
            )
        if name in self.extensions or name in self._pending_extensions:
            raise ValueError(f"The extension name `{name}` is already registered")

    def _register_extension_hook(self, name: str, hook: Hook):
        if not isinstance(hook, Hook):
            raise TypeError(
                f"Extension `{name}` returned a non-Hook contribution: `{type(hook)}`"
            )
        owned_hook = _ExtensionHook(self, name, hook)
        target = (
            getattr(self, owned_hook.target) if owned_hook.target is not None else self
        )
        return owned_hook.register(target)

    def has_extension(self, name: str) -> bool:
        """Return whether an extension is enabled for new runs."""
        with self._extension_lock:
            return name in self.extensions

    def has_extension_capability(self, capability: str) -> bool:
        """Return whether the current run exposes an extension capability."""
        if not isinstance(capability, str) or not capability.strip():
            raise ValueError("`capability` must be a non-empty string")
        snapshot = _get_extension_snapshot(self)
        with self._extension_lock:
            names = snapshot if snapshot is not None else frozenset(self.extensions)
            return any(
                capability in self._extension_capabilities.get(name, ())
                for name in names
            )

    def remove_extension(self, name: str) -> None:
        """Disable an extension for new runs and remove it when no run uses it."""
        with self._extension_lock:
            if name not in self.extensions:
                return
            extension = self.extensions[name]
            del self.extensions[name]
            self._pending_extensions[name] = extension
            cleanup_now = self._extension_refcounts.get(name, 0) == 0
        if cleanup_now:
            self._cleanup_extension(name)

    async def aremove_extension(self, name: str) -> None:
        """Async removal, using async cleanup when no active run retains it."""
        with self._extension_lock:
            task = self._extension_async_cleanup_tasks.get(name)
            if task is None:
                if name not in self.extensions:
                    return
                extension = self.extensions[name]
                del self.extensions[name]
                self._pending_extensions[name] = extension
                loop = asyncio.get_running_loop()
                ready = asyncio.Event()
                self._extension_async_cleanup_waiters[name] = (loop, ready)
                if self._extension_refcounts.get(name, 0) == 0:
                    ready.set()
                cleanup = self._finish_async_extension_removal(name, extension, ready)
                try:
                    task = asyncio.create_task(
                        cleanup,
                        context=contextvars.Context(),
                    )
                except BaseException:
                    cleanup.close()
                    self._extension_async_cleanup_waiters.pop(name, None)
                    self._pending_extensions.pop(name, None)
                    self.extensions[name] = extension
                    raise
                self._extension_async_cleanup_tasks[name] = task
                task.add_done_callback(
                    lambda done, extension_name=name: self._observe_extension_cleanup(
                        extension_name, done
                    )
                )
        # Shield only the owned cleanup task. Cancellation of this caller does
        # not cancel cleanup or the waiter used by the last active run.
        await asyncio.shield(task)

    async def _finish_async_extension_removal(
        self, name: str, extension: AgentExtension, ready: asyncio.Event
    ) -> None:
        await ready.wait()
        self._cleanup_extension_contributions(name)
        try:
            await extension.aon_remove(self)
        finally:
            extension._unbind_agent()

    def _observe_extension_cleanup(self, name: str, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error(
                "Agent extension %r async cleanup failed",
                name,
                exc_info=(type(error), error, error.__traceback__),
            )
            return
        with self._extension_lock:
            if self._extension_async_cleanup_tasks.get(name) is not task:
                return
            extension = self._pending_extensions.pop(name, None)
            self._extension_async_cleanup_tasks.pop(name, None)
            if extension is not None:
                self._extension_refcounts.pop(name, None)
            self._extension_async_cleanup_waiters.pop(name, None)

    async def _wait_for_extension_cleanup_tasks(self) -> None:
        """Join cancelled-caller removals before owned stores are closed."""
        with self._extension_lock:
            tasks = tuple(self._extension_async_cleanup_tasks.values())
        if not tasks:
            return
        results = await asyncio.gather(*tasks, return_exceptions=True)
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise BaseExceptionGroup("Agent extension cleanup failed", errors)

    def _cleanup_extension_contributions(self, name: str) -> None:
        for handle in self._extension_hook_handles.pop(name, ()):
            handle.remove()
        library_handle = self._extension_library_handles.pop(name, None)
        if library_handle is not None:
            library_handle.remove()
        self._extension_capabilities.pop(name, None)

    def _cleanup_extension(self, name: str) -> None:
        extension = self._pending_extensions.pop(name, None)
        if extension is None:
            return
        self._cleanup_extension_contributions(name)
        self._extension_refcounts.pop(name, None)
        try:
            extension.on_remove(self)
        finally:
            extension._unbind_agent()

    def _extension_is_visible(self, name: str) -> bool:
        snapshot = _get_extension_snapshot(self)
        if snapshot is not None:
            return name in snapshot
        with self._extension_lock:
            return name in self.extensions

    @contextmanager
    def _extension_run_snapshot(self, scope=None):
        current = _get_extension_snapshot(self)
        existing = (_CURRENT_AGENT_CONTEXT.get() or {}).get(id(self))
        requested_scope = (
            scope if scope is not None else get_execution_context()["scope"]
        )
        reuse_current = current is not None and (
            existing is None
            or _same_agent_invocation(existing["scope"], requested_scope)
        )
        with self._extension_lock:
            names = current if reuse_current else frozenset(self.extensions)
            for name in names:
                self._extension_refcounts[name] = (
                    self._extension_refcounts.get(name, 0) + 1
                )
        snapshot_context = (
            nullcontext(current) if reuse_current else _extension_snapshot(self, names)
        )
        try:
            with snapshot_context:
                yield names
        finally:
            self._release_extension_snapshot(names)

    def _retain_detached_event_context(self):
        """Keep resources and extensions alive through detached event finalizing."""
        release_resources = self._retain_detached_resources()
        names = _get_extension_snapshot(self)
        names = names if names is not None else frozenset()
        self._retain_extension_snapshot(names)
        released = False
        release_lock = RLock()

        def release() -> None:
            nonlocal released
            with release_lock:
                if released:
                    return
                released = True
            try:
                self._release_extension_snapshot(names)
            finally:
                release_resources()

        return release

    def _retain_extension_snapshot(self, names: frozenset[str]) -> None:
        with self._extension_lock:
            for name in names:
                self._extension_refcounts[name] = (
                    self._extension_refcounts.get(name, 0) + 1
                )

    def _release_extension_snapshot(self, names: frozenset[str]) -> None:
        wakeups = []
        cleanups = []
        with self._extension_lock:
            for name in names:
                count = self._extension_refcounts.get(name, 1) - 1
                self._extension_refcounts[name] = count
                if count != 0 or name not in self._pending_extensions:
                    continue
                waiter = self._extension_async_cleanup_waiters.get(name)
                if waiter is not None:
                    wakeups.append(waiter)
                else:
                    cleanups.append(name)
        for loop, waiter in wakeups:
            loop.call_soon_threadsafe(waiter.set)
        for name in cleanups:
            self._cleanup_extension(name)

    def _call_impl_with_hooks(self, *args, **kwargs):
        scope = self._workspace_scope(kwargs.get("scope"))
        if scope is not None:
            kwargs["scope"] = scope
        with self._resource_context(kwargs), self._extension_run_snapshot(scope):
            with (
                execution_context(scope=kwargs.get("scope")),
                _agent_context(
                    self,
                    scope=kwargs.get("scope") or get_execution_context()["scope"],
                    vars=kwargs.get("vars") or {},
                ),
            ):
                result = super()._call_impl_with_hooks(*args, **kwargs)
                self._attach_detached_event_context(result)
                return result

    async def _acall_impl_with_hooks(self, *args, **kwargs):
        scope = self._workspace_scope(kwargs.get("scope"))
        if scope is not None:
            kwargs["scope"] = scope
        with self._resource_context(kwargs), self._extension_run_snapshot(scope):
            with (
                execution_context(scope=kwargs.get("scope")),
                _agent_context(
                    self,
                    scope=kwargs.get("scope") or get_execution_context()["scope"],
                    vars=kwargs.get("vars") or {},
                ),
            ):
                result = await super()._acall_impl_with_hooks(*args, **kwargs)
                self._attach_detached_event_context(result)
                return result

    def _attach_detached_event_context(self, result: Any) -> None:
        """Transfer active resource/extension pins to a returned stream."""
        stream = self._stream_response_from_result(result)
        if stream is None or _AGENT_EVENT_STREAM_ROOT.get() is self:
            return
        release = self._retain_detached_event_context()
        stream._msgflux_detached_event_context = (
            release,
            contextvars.copy_context(),
        )

    @contextmanager
    def _event_stream_execution_context(self, kwargs: Dict[str, Any]):
        with (
            self._resource_context(kwargs),
            self._extension_run_snapshot(kwargs.get("scope")),
            _agent_context(
                self,
                scope=kwargs.get("scope") or get_execution_context()["scope"],
                vars=kwargs.get("vars") or {},
            ),
        ):
            token = _AGENT_EVENT_STREAM_ROOT.set(self)
            try:
                yield
            finally:
                _AGENT_EVENT_STREAM_ROOT.reset(token)

    def _update_agent_context(self, inputs: Mapping[str, Any]) -> None:
        state = (_CURRENT_AGENT_CONTEXT.get() or {}).get(id(self))
        if state is not None:
            state["scope"] = inputs.get("scope") or state["scope"]
            state["vars"] = inputs.get("vars") or {}
            state["model_preference"] = inputs.get("model_preference")
            run = state["run"]
            run.namespace = state["scope"].namespace
            run.thread_id = state["scope"].thread_id
            run.run_id = state["scope"].run_id
            run.parent_run_id = state["scope"].parent_run_id
            run.root_run_id = state["scope"].root_run_id
            messages = inputs.get("messages")
            if isinstance(messages, ChatMessages):
                state["messages"] = messages
                branch = (
                    messages.metadata.get("runtime", {})
                    .get("context_scopes", {})
                    .get("active")
                )
                if branch is not None:
                    run.branch_id = branch

    def _output_context(self, output: Any) -> OutputContext:
        state = (_CURRENT_AGENT_CONTEXT.get() or {}).get(id(self), {})
        return OutputContext(
            output=output,
            scope=state.get("scope") or get_execution_context()["scope"],
            vars=state.get("vars") or {},
        )

    def _transform_module_output(self, output: Any) -> Any:
        if self._stream_response_from_result(output) is not None:
            return output
        context = self._run_lifecycle_hooks(
            "transform_output",
            self._output_context(output),
        )
        if not isinstance(context, OutputContext):
            raise TypeError("Agent `transform_output` hooks must return OutputContext")
        return context.output

    def _run_end_context(
        self,
        *,
        outcome: Literal["completed", "failed", "interrupted", "paused"],
        messages: Any,
        vars: Mapping[str, Any],
        scope: Optional[ExecutionScope],
        output: Any = None,
        error: BaseException | None = None,
    ) -> RunEndContext:
        return RunEndContext(
            scope=scope or get_execution_context()["scope"],
            vars=vars,
            outcome=outcome,
            messages=messages,
            output=output,
            error=error,
        )

    def _run_run_end_hook(self, event: str, context: RunEndContext) -> RunEndContext:
        transformed = self._run_lifecycle_hooks(event, context)
        return _require_lifecycle_payload(event, transformed, RunEndContext)

    async def _arun_run_end_hook(
        self, event: str, context: RunEndContext
    ) -> RunEndContext:
        transformed = await self._arun_lifecycle_hooks(event, context)
        return _require_lifecycle_payload(event, transformed, RunEndContext)

    def _run_end_observers(self):
        # Snapshot registrations like lifecycle dispatch, but never thread a
        # handler's return value into the next observer or the settled output.
        hooks = self._lifecycle_hooks.get("observe_run_end")
        return tuple(hooks.values()) if hooks else ()

    def _run_after_run_end_hook(self, context: RunEndContext) -> RunEndContext:
        with _warn_after_commit("after_run_end", context.outcome):
            context = self._run_run_end_hook("after_run_end", context)
        for observer in self._run_end_observers():
            with _warn_after_commit("observe_run_end", context.outcome):
                observer.handle(context)
        return context

    async def _arun_after_run_end_hook(
        self,
        context: RunEndContext,
    ) -> RunEndContext:
        with _warn_after_commit("after_run_end", context.outcome):
            context = await self._arun_run_end_hook("after_run_end", context)
        for observer in self._run_end_observers():
            with _warn_after_commit("observe_run_end", context.outcome):
                await observer.ahandle(context)
        return context

    def _stage_terminal_checkpoint_history(self, messages):
        staged = self._stage_checkpoint_history(messages)
        if staged is not messages:
            inbox = self._get_effective_agent_inbox()
            if inbox is not None:
                self._record_inbox_receipts(staged, inbox.delivered_ids())
        return staged

    def _settle_terminal_run(
        self,
        inputs: Mapping[str, Any],
        outcome: Literal["failed", "interrupted", "paused"],
        error: BaseException,
        *,
        run_before_hook: bool = True,
    ) -> RunEndContext:
        _seal_terminal_steering(self, inputs.get("messages"), error)
        run_end = self._run_end_context(
            outcome=outcome,
            messages=inputs.get("messages"),
            vars=inputs.get("vars", {}),
            scope=inputs.get("scope"),
            error=error,
        )
        if run_before_hook:
            try:
                run_end = self._run_run_end_hook("before_run_end", run_end)
            except (
                AbortRequestedError,
                TaskInterruptRequestedError,
                TaskPauseRequestedError,
                asyncio.CancelledError,
            ) as hook_error:
                self._release_inbox_notifications(hook_error)
                raise
            except Exception as hook_error:
                _note_terminal_hook_failure(error, hook_error)
        original_messages = run_end.messages
        settled_messages = self._stage_terminal_checkpoint_history(original_messages)
        settled_inputs = {**inputs, "messages": settled_messages}
        if outcome == "interrupted":
            self._checkpoint_interrupted(settled_inputs, error)
        elif outcome == "paused":
            if (
                isinstance(settled_messages, ChatMessages)
                and settled_messages.get_active_turn() is not None
            ):
                settled_messages.end_turn(event="pause")
            self._checkpoint_save(
                settled_messages,
                inputs.get("vars", {}),
                status="paused",
            )
        else:
            self._checkpoint_save_on_error(settled_inputs)
        self._publish_checkpoint_history(original_messages, settled_messages)
        return self._run_after_run_end_hook(run_end)

    async def _asettle_terminal_run(
        self,
        inputs: Mapping[str, Any],
        outcome: Literal["failed", "interrupted", "paused"],
        error: BaseException,
        *,
        run_before_hook: bool = True,
    ) -> RunEndContext:
        _seal_terminal_steering(self, inputs.get("messages"), error)
        run_end = self._run_end_context(
            outcome=outcome,
            messages=inputs.get("messages"),
            vars=inputs.get("vars", {}),
            scope=inputs.get("scope"),
            error=error,
        )
        if run_before_hook:
            try:
                run_end = await self._arun_run_end_hook("before_run_end", run_end)
            except (
                AbortRequestedError,
                TaskInterruptRequestedError,
                TaskPauseRequestedError,
                asyncio.CancelledError,
            ) as hook_error:
                self._release_inbox_notifications(hook_error)
                raise
            except Exception as hook_error:
                _note_terminal_hook_failure(error, hook_error)
        original_messages = run_end.messages
        settled_messages = self._stage_terminal_checkpoint_history(original_messages)
        settled_inputs = {**inputs, "messages": settled_messages}
        if outcome == "interrupted":
            await self._acheckpoint_interrupted(settled_inputs, error)
        elif outcome == "paused":
            if (
                isinstance(settled_messages, ChatMessages)
                and settled_messages.get_active_turn() is not None
            ):
                settled_messages.end_turn(event="pause")
            await self._acheckpoint_save(
                settled_messages,
                inputs.get("vars", {}),
                status="paused",
            )
        else:
            await self._acheckpoint_save_on_error(settled_inputs)
        self._publish_checkpoint_history(original_messages, settled_messages)
        return await self._arun_after_run_end_hook(run_end)

    @staticmethod
    def _terminal_error_outcome(
        error: BaseException,
    ) -> Literal["failed", "interrupted", "paused"]:
        if isinstance(error, TaskPauseRequestedError):
            return "paused"
        if isinstance(
            error,
            (AbortRequestedError, TaskInterruptRequestedError, asyncio.CancelledError),
        ):
            return "interrupted"
        return "failed"

    def _settle_processing_error(
        self,
        inputs: Mapping[str, Any],
        error: Exception,
    ) -> BaseException:
        if isinstance(error, CheckpointConflictError):
            return error
        if not isinstance(error, _BeforeRunEndHookError):
            self._settle_terminal_run(inputs, "failed", error)
            return error
        self._settle_terminal_run(
            inputs,
            self._terminal_error_outcome(error.error),
            error.error,
            run_before_hook=False,
        )
        if isinstance(error.error, AbortRequestedError):
            self._raise_interrupted_from_abort(inputs, error.error)
        return error.error

    async def _asettle_processing_error(
        self,
        inputs: Mapping[str, Any],
        error: Exception,
    ) -> BaseException:
        if isinstance(error, CheckpointConflictError):
            return error
        if not isinstance(error, _BeforeRunEndHookError):
            await self._asettle_terminal_run(inputs, "failed", error)
            return error
        await self._asettle_terminal_run(
            inputs,
            self._terminal_error_outcome(error.error),
            error.error,
            run_before_hook=False,
        )
        if isinstance(error.error, AbortRequestedError):
            self._raise_interrupted_from_abort(inputs, error.error)
        return error.error

    async def _atransform_module_output(self, output: Any) -> Any:
        if self._stream_response_from_result(output) is not None:
            return output
        context = await self._arun_lifecycle_hooks(
            "transform_output",
            self._output_context(output),
        )
        if not isinstance(context, OutputContext):
            raise TypeError("Agent `transform_output` hooks must return OutputContext")
        return context.output

    @property
    def agent_skill_manager(self):
        """Compatibility access to the manager owned by SkillsExtension."""
        extension = self.extensions["skills"]
        if not isinstance(extension, SkillsExtension):
            raise AttributeError("The Agent has no SkillsExtension")
        return extension.manager

    def _get_requested_scope(
        self, kwargs: Mapping[str, Any]
    ) -> Optional[ExecutionScope]:
        scope = kwargs.get("scope")
        if scope is not None and not isinstance(scope, ExecutionScope):
            raise TypeError(
                f"`scope` must be an ExecutionScope or None, given `{type(scope)}`"
            )
        return self._workspace_scope(scope)

    def _workspace_scope(self, scope):
        if scope is not None and not isinstance(scope, ExecutionScope):
            raise TypeError("scope must be ExecutionScope or None")
        current = _get_execution_scope_ceiling()
        base = scope or current
        if (
            self.workspace is not None
            and base.workspace is not None
            and self.workspace is not base.workspace
            and self.workspace.shares_environment(base.workspace)
        ):
            return base.with_overrides(
                permissions=intersect_permissions(
                    base.permissions or base.workspace.permissions,
                    self.workspace.permissions,
                    workspace_id=self.workspace.workspace_id,
                ),
            )
        if base.workspace is None:
            workspace = current.workspace or self.workspace
            if workspace is not None:
                return base.with_overrides(workspace=workspace)
        return scope

    def _load_observation_messages(
        self, thread_id, limit, at_item_id=None, *, chatml=False
    ):
        checkpoint_store = self._get_effective_checkpoint_store(thread_id)
        if checkpoint_store is None:
            if at_item_id is not None:
                raise ValueError("at_item_id no longer exists in this thread's history")
            return None
        namespace = self.get_module_name()
        if limit is not None:
            read = checkpoint_store.load_history_page
            return read(
                namespace,
                thread_id,
                limit=limit,
                at_item_id=at_item_id,
                **_projection_options(read, chatml),
            )
        owned = _can_transfer_store_history(checkpoint_store)
        state = checkpoint_store.load_latest_run(namespace, thread_id)
        if not isinstance(state, Mapping):
            return None
        messages_state = state.get("messages")
        if not isinstance(messages_state, Mapping):
            return None
        messages = ChatMessages()
        messages._hydrate_state(messages_state, take_ownership=owned)
        return messages

    @_supports_chatml
    def watch(
        self,
        thread_id: str,
        *,
        approvals=_UNSET,
        event_buffer_limit: int | None = None,
        limit: int | None = None,
        _chatml=False,
    ) -> ThreadWatcher:
        """Observe a thread snapshot and its future process-local events."""
        validate_history_window(limit)
        policy = self._get_effective_approvals(approvals)
        return get_event_hub().watch(
            thread_id,
            namespace=self.get_module_name(),
            event_buffer_limit=event_buffer_limit,
            load_messages=lambda: self._load_observation_messages(
                thread_id, limit, chatml=_chatml
            ),
            load_approvals=lambda: self._load_approval_snapshot(
                thread_id, approvals=policy
            ),
        )

    @_supports_chatml
    async def observation_snapshot(
        self, thread_id, *, approvals=_UNSET, limit=None, at_item_id=None, _chatml=False
    ):
        """Read the current presentation state without allocating a watcher."""
        validate_history_window(limit, at_item_id)
        policy = self._get_effective_approvals(approvals)
        return await get_event_hub().snapshot(
            thread_id,
            namespace=self.get_module_name(),
            load_messages=lambda: self._load_observation_messages(
                thread_id, limit, at_item_id, chatml=_chatml
            ),
            load_approvals=lambda: self._load_approval_snapshot(
                thread_id, approvals=policy
            ),
        )

    def _prepare_event_stream_kwargs(self, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Give an event stream a cancellable, fully identified Agent scope."""
        prepared = dict(kwargs)
        scope = (
            self._workspace_scope(prepared.get("scope"))
            or get_execution_context()["scope"]
        )
        abort_signal = scope.abort_signal or AbortSignal()
        messages = prepared.get("messages")
        thread_id = self._resolve_thread_id(
            messages=messages,
            thread_id=scope.thread_id,
        )
        run_id = self._resolve_run_id(
            messages=messages,
            run_id=scope.run_id,
        )
        prepared["scope"] = scope.with_overrides(
            thread_id=thread_id,
            namespace=self.get_module_name(),
            run_id=run_id,
            abort_signal=abort_signal,
        )
        return prepared

    # --- Model Execution ---
