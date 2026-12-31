"""First-class Inline module built on compiled delta workflows."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import msgspec

from msgflux.dsl.inline.compiler import CompiledProgram, compile_pipeline
from msgflux.dsl.inline.parser import parse_pipeline
from msgflux.dsl.inline.runtime import InlineRuntime
from msgflux.dsl.inline.store import InlineCheckpointStore
from msgflux.nn.modules.container import ModuleDict
from msgflux.nn.modules.module import Module
from msgflux.nn.parameter import Parameter

__all__ = ["Inline"]

_UNSET = object()

_IDENTIFIER_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
)


def _valid_identifier(name: str) -> bool:
    return (
        bool(name)
        and (name[0].isalpha() or name[0] == "_")
        and all(char in _IDENTIFIER_CHARS for char in name)
    )


def _check_state_validator(value: Any) -> Callable[[Mapping[str, Any]], Any] | None:
    if value is None:
        return None
    if not callable(value):
        raise TypeError("`state_validator` must be callable or None")
    if inspect.iscoroutinefunction(value) or inspect.iscoroutinefunction(
        type(value).__call__
    ):
        raise TypeError("`state_validator` must be a synchronous callable")
    return value


def _check_state_schema(value: Any) -> Any:
    if value is None:
        return None
    try:
        msgspec.msgpack.Decoder(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"`state_schema` is not a valid msgspec type: {error}"
        ) from error
    return value


def _resolve_step_name(target: Callable[..., Any]) -> str:
    if isinstance(target, Module):
        name = target.get_module_name()
        if isinstance(name, str) and name:
            return name
    name = getattr(target, "name", None)
    if isinstance(name, str) and name:
        return name
    name = getattr(target, "__name__", None)
    if isinstance(name, str) and name:
        return name
    return type(target).__name__


class Inline(Module):
    """Compiled, delta-based workflow orchestrator.

    The expression is parsed and compiled to Python once per definition. Each
    step receives an isolated snapshot of a plain state dictionary and returns
    either ``None``, an :class:`~msgflux.core.update.Update` delta, or a
    mapping delta whose keys replace top-level state values.

    Args:
        expression:
            DSL expression or :class:`~msgflux.nn.Parameter` holding one.
        modules:
            Mapping of step names to callables or ``nn.Module`` instances.
        max_iterations:
            Maximum iterations for each while loop.
        max_transitions:
            Maximum node entries for graphs using ``@label:`` /
            ``@goto(label)``.
        lease_seconds:
            SQLite execution lease duration for durable runs. Concurrent calls
            sharing a ``run_id`` are rejected while a lease is active.
        state_schema:
            Optional msgspec-supported type (for example a ``msgspec.Struct``,
            ``TypedDict``, or ``dict[str, ...]`` annotation). State snapshots
            are validated with ``msgspec.convert(..., strict=True)`` initially
            and after every dispatch.
        state_validator:
            Optional synchronous callable receiving an isolated state snapshot
            initially and after every dispatch. It runs after schema
            validation and may raise to reject a state or return ``False``.
        checkpointer:
            Optional :class:`InlineCheckpointStore` for durable replay and
            time travel.
        namespace:
            Logical checkpoint namespace.
        session_id:
            Optional checkpoint session identifier.
        run_id:
            Default durable run identifier. When omitted and a checkpointer is
            used, a new identifier is generated per call.
        name:
            Optional module name.
    """

    def __init__(  # noqa: C901
        self,
        expression: str | Parameter,
        modules: Mapping[str, Callable[..., Any]]
        | Iterable[Callable[..., Any]]
        | None = None,
        *,
        max_iterations: int = 1000,
        max_transitions: int = 1000,
        lease_seconds: float = 300.0,
        state_schema: Any = None,
        state_validator: Callable[[Mapping[str, Any]], Any] | None = None,
        checkpointer: InlineCheckpointStore | None = None,
        namespace: str = "inline",
        session_id: str | None = None,
        run_id: str | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(expression, (str, Parameter)):
            raise TypeError("`expression` must be a str or nn.Parameter")
        for field_name, value in (
            ("max_iterations", max_iterations),
            ("max_transitions", max_transitions),
        ):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"`{field_name}` must be an int")
            if value <= 0:
                raise ValueError(f"`{field_name}` must be positive")
        if modules is None:
            modules = {}
        if isinstance(modules, Mapping):
            module_items = list(modules.items())
        elif isinstance(modules, Iterable) and not isinstance(modules, (str, bytes)):
            targets = list(modules)
            module_items = [(_resolve_step_name(target), target) for target in targets]
            if not module_items:
                raise ValueError("`modules` must not be empty")
        else:
            raise TypeError("`modules` must be a mapping or iterable of callables")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise ValueError("`lease_seconds` must be positive")
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("`namespace` must be a non-empty string")
        if session_id is not None and not isinstance(session_id, str):
            raise TypeError("`session_id` must be a string or None")
        if run_id is not None and (not isinstance(run_id, str) or not run_id):
            raise ValueError("`run_id` must be a non-empty string or None")
        if checkpointer is not None and not isinstance(
            checkpointer, InlineCheckpointStore
        ):
            raise TypeError("`checkpointer` must be an InlineCheckpointStore or None")
        state_schema = _check_state_schema(state_schema)
        state_validator = _check_state_validator(state_validator)

        definition = (
            expression
            if isinstance(expression, Parameter)
            else Parameter(expression, "workflow")
        )
        self.definition = definition
        object.__setattr__(self, "_compiled_key", None)
        object.__setattr__(self, "_program", None)
        object.__setattr__(self, "checkpointer", checkpointer)
        object.__setattr__(self, "namespace", namespace)
        object.__setattr__(self, "session_id", session_id)
        object.__setattr__(self, "run_id", run_id)
        object.__setattr__(self, "max_iterations", max_iterations)
        object.__setattr__(self, "max_transitions", max_transitions)
        object.__setattr__(self, "lease_seconds", lease_seconds)
        object.__setattr__(self, "state_schema", state_schema)
        object.__setattr__(self, "state_validator", state_validator)
        object.__setattr__(self, "last_run_id", None)

        callable_steps: dict[str, Callable[..., Any]] = {}
        child_modules: dict[str, Module] = {}
        for step_name, target in module_items:
            if not isinstance(step_name, str) or not _valid_identifier(step_name):
                raise ValueError(f"Invalid module name: {step_name!r}")
            if not callable(target):
                raise TypeError(
                    f"Module `{step_name}` must be callable, "
                    f"got `{type(target).__name__}`"
                )
            if step_name in callable_steps or step_name in child_modules:
                raise ValueError(f"Duplicate module name: `{step_name}`")
            if isinstance(target, Module):
                child_modules[step_name] = target
            else:
                callable_steps[step_name] = target
        object.__setattr__(self, "_callable_steps", callable_steps)
        self.steps = ModuleDict(child_modules)
        if name is not None:
            self.set_name(name)
        self._ensure_compiled()

    @property
    def expression(self) -> str:
        value = self.definition.data
        if not isinstance(value, str):
            raise TypeError("Inline expression must be a string")
        return value

    def _module_map(self) -> dict[str, Callable[..., Any]]:
        return {
            **self._callable_steps,
            **{name: self.steps[name] for name in self.steps.keys()},
        }

    def _ensure_compiled(self) -> CompiledProgram:
        expression = self.expression
        max_iterations = self.max_iterations
        max_transitions = self.max_transitions
        for name, value in (
            ("max_iterations", max_iterations),
            ("max_transitions", max_transitions),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"`{name}` must be a positive integer")
        modules = self._module_map()
        key = (
            expression,
            max_iterations,
            max_transitions,
            tuple(sorted(modules)),
        )
        if self._program is not None and self._compiled_key == key:
            return self._program
        steps = parse_pipeline(expression, set(modules))
        program = compile_pipeline(
            steps,
            max_iterations=max_iterations,
            max_transitions=max_transitions,
        )
        object.__setattr__(self, "_compiled_key", key)
        object.__setattr__(self, "_program", program)
        return program

    def _make_runtime(
        self,
        *,
        checkpointer: Any,
        run_id: Any,
        namespace: str | None,
        session_id: str | None,
    ) -> InlineRuntime:
        store = self.checkpointer if checkpointer is _UNSET else checkpointer
        if store is not None and not isinstance(store, InlineCheckpointStore):
            raise TypeError("`checkpointer` must be an InlineCheckpointStore or None")
        resolved_run_id = self.run_id if run_id is _UNSET else run_id
        if resolved_run_id is not None and (
            not isinstance(resolved_run_id, str) or not resolved_run_id
        ):
            raise ValueError("`run_id` must be a non-empty string or None")
        resolved_namespace = self.namespace if namespace is None else namespace
        if not isinstance(resolved_namespace, str) or not resolved_namespace:
            raise ValueError("`namespace` must be a non-empty string")
        resolved_session = self.session_id if session_id is None else session_id
        if resolved_session is not None and not isinstance(resolved_session, str):
            raise TypeError("`session_id` must be a string or None")
        program = self._ensure_compiled()
        lease_seconds = self.lease_seconds
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise ValueError("`lease_seconds` must be positive")
        state_schema = _check_state_schema(self.state_schema)
        state_validator = _check_state_validator(self.state_validator)
        return InlineRuntime(
            program=program,
            modules=self._module_map(),
            store=store,
            run_id=resolved_run_id,
            namespace=resolved_namespace,
            session_id=resolved_session,
            lease_seconds=lease_seconds,
            state_schema=state_schema,
            state_validator=state_validator,
        )

    def forward(
        self,
        state: Mapping[str, Any] | None = None,
        *,
        checkpointer: Any = _UNSET,
        run_id: Any = _UNSET,
        namespace: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute the compiled workflow synchronously."""
        runtime = self._make_runtime(
            checkpointer=checkpointer,
            run_id=run_id,
            namespace=namespace,
            session_id=session_id,
        )
        try:
            return runtime.run_sync(state)
        finally:
            if runtime.store is not None and runtime.run_id is not None:
                object.__setattr__(self, "last_run_id", runtime.run_id)

    async def aforward(
        self,
        state: Mapping[str, Any] | None = None,
        *,
        checkpointer: Any = _UNSET,
        run_id: Any = _UNSET,
        namespace: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute the compiled workflow asynchronously."""
        runtime = self._make_runtime(
            checkpointer=checkpointer,
            run_id=run_id,
            namespace=namespace,
            session_id=session_id,
        )
        try:
            return await runtime.run_async(state)
        finally:
            if runtime.store is not None and runtime.run_id is not None:
                object.__setattr__(self, "last_run_id", runtime.run_id)

    def __repr__(self) -> str:
        names = ", ".join(self._module_map())
        return f"Inline(expression={self.expression!r}, modules=[{names}])"
