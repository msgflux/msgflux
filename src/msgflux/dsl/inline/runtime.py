"""Execution runtime and durable replay/time-travel support for Inline."""

from __future__ import annotations

import asyncio
import functools
import inspect
import threading
from collections.abc import Callable, Mapping
from typing import Any
from uuid import uuid4

import msgspec

import msgflux.nn.functional as F
from msgflux.dsl.inline.codec import (
    STATE_OVERRIDE_MODULE,
    StoredDelta,
    apply_delta,
    check_parallel_conflicts,
    decode_delta,
    encode_delta,
    normalize_delta,
    snapshot_state,
    states_equal,
)
from msgflux.dsl.inline.compiler import CompiledProgram
from msgflux.dsl.inline.store import InlineCheckpointStore
from msgflux.exceptions import (
    AbortRequestedError,
    TaskError,
    TaskInterruptRequestedError,
    TaskPauseRequestedError,
)
from msgflux.runtime.context import inline_state_context

_CONTROL_ERRORS = (
    AbortRequestedError,
    TaskInterruptRequestedError,
    TaskPauseRequestedError,
)


class _LeaseHeartbeat:
    """Renew a durable run's lease while modules execute."""

    def __init__(self, runtime: InlineRuntime) -> None:
        self._runtime = runtime
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name=f"inline-lease-{runtime.run_id}",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        interval = max(0.001, self._runtime.lease_seconds / 3.0)
        while not self._stop_event.wait(interval):
            store = self._runtime.store
            run_id = self._runtime.run_id
            if store is None or run_id is None:
                return
            try:
                store.renew_run_lease(
                    run_id,
                    owner=self._runtime._owner,
                    lease_seconds=self._runtime.lease_seconds,
                )
            except Exception:
                return

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread.ident is not None:
            self._thread.join()

    async def astop(self) -> None:
        self._stop_event.set()
        if self._thread.ident is not None:
            await asyncio.to_thread(self._thread.join)


class InlineRuntime:
    """Execute a compiled Inline program with optional SQLite checkpoints."""

    def __init__(
        self,
        *,
        program: CompiledProgram,
        modules: Mapping[str, Callable[..., Any]],
        store: InlineCheckpointStore | None = None,
        run_id: str | None = None,
        namespace: str = "inline",
        session_id: str | None = None,
        lease_seconds: float = 300.0,
        state_schema: Any = None,
        state_validator: Callable[[Mapping[str, Any]], Any] | None = None,
    ) -> None:
        self.program = program
        self.modules = modules
        self.store = store
        self.run_id = run_id
        self.namespace = namespace
        self.session_id = session_id
        self.lease_seconds = lease_seconds
        self._state_schema = state_schema
        self._state_validator = state_validator
        self._owner = uuid4().hex
        self._sequence = 0
        self._journal: dict[tuple[int, int], tuple[str, StoredDelta]] = {}
        self._start_state: dict[str, Any] = {}

    # ── Run preparation and finalization ─────────────────────────────────

    def _validate_state(self, state: Mapping[str, Any]) -> None:
        if self._state_schema is None and self._state_validator is None:
            return
        snapshot = snapshot_state(state)
        if self._state_schema is not None:
            msgspec.convert(snapshot, type=self._state_schema, strict=True)
        if self._state_validator is not None:
            result = self._state_validator(snapshot)
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError(
                    "`state_validator` returned an awaitable; Inline requires a "
                    "synchronous state validator"
                )
            if result is False:
                raise ValueError("Inline workflow state failed validation")

    def _prepare(  # noqa: C901
        self, state: Mapping[str, Any] | None
    ) -> dict[str, Any] | None:
        if self.store is None:
            initial = snapshot_state({} if state is None else state)
            self._validate_state(initial)
            self._start_state = initial
            return None
        if self.run_id is None:
            self.run_id = uuid4().hex
        for _attempt in range(3):
            existing = self.store.get_run(self.run_id)
            if existing is None:
                initial = snapshot_state({} if state is None else state)
                self._validate_state(initial)
                try:
                    self.store.create_run(
                        self.run_id,
                        namespace=self.namespace,
                        session_id=self.session_id,
                        definition_hash=self.program.definition_hash,
                        source=self.program.source,
                        initial_state=initial,
                        lease_owner=self._owner,
                        lease_seconds=self.lease_seconds,
                    )
                except ValueError as error:
                    if "already exists" not in str(error):
                        raise
                    continue
                self._start_state = initial
                return None

            if existing.definition_hash != self.program.definition_hash:
                raise ValueError(
                    f"Run `{self.run_id}` was created with a different "
                    "Inline definition"
                )
            if (
                existing.namespace != self.namespace
                or existing.session_id != self.session_id
            ):
                raise ValueError(
                    f"Run `{self.run_id}` belongs to namespace "
                    f"`{existing.namespace}` and session `{existing.session_id}`"
                )
            stored_initial = self.store.load_initial_state(self.run_id)
            if state is not None:
                provided = snapshot_state(state)
                self._validate_state(provided)
                if not states_equal(provided, stored_initial):
                    raise ValueError(
                        f"Run `{self.run_id}` was created with a different "
                        "initial state"
                    )
            self._validate_state(stored_initial)
            if existing.status == "completed":
                result = self.store.load_result(self.run_id)
                if result is None:
                    raise RuntimeError(
                        f"Completed run `{self.run_id}` has no stored result"
                    )
                self._validate_state(result)
                return result

            acquired = self.store.acquire_run(
                self.run_id,
                owner=self._owner,
                lease_seconds=self.lease_seconds,
            )
            if acquired == "completed":
                result = self.store.load_result(self.run_id)
                if result is None:
                    raise RuntimeError(
                        f"Completed run `{self.run_id}` has no stored result"
                    )
                self._validate_state(result)
                return result
            if acquired == "missing":
                continue
            try:
                self._journal = {}
                for row in self.store.load_journal(self.run_id):
                    self._journal[(row.sequence, row.worker_index)] = (
                        row.module_name,
                        decode_delta(row.delta),
                    )
                self._start_state = stored_initial
            except BaseException as error:
                self._record_failure(error)
                raise
            return None
        raise RuntimeError(f"Could not acquire Inline run `{self.run_id}`")

    def _record_failure(self, error: BaseException) -> None:
        if self.store is None or self.run_id is None:
            return
        try:
            self.store.update_run(
                self.run_id,
                status="failed",
                error=str(error),
                lease_owner=self._owner,
            )
        except Exception as store_error:
            error.add_note(f"Could not persist Inline failure: {store_error}")

    def _start_heartbeat(self) -> _LeaseHeartbeat | None:
        if self.store is None or self.run_id is None:
            return None
        heartbeat = _LeaseHeartbeat(self)
        heartbeat.start()
        return heartbeat

    def run_sync(self, state: Mapping[str, Any] | None) -> dict[str, Any]:
        completed = self._prepare(state)
        if completed is not None:
            return completed
        heartbeat = self._start_heartbeat()
        try:
            result = self.program.sync_fn(self._start_state, self._dispatch_sync)
        except BaseException as error:
            if heartbeat is not None:
                heartbeat.stop()
            self._record_failure(error)
            raise
        if heartbeat is not None:
            heartbeat.stop()
        if self.store is not None:
            self.store.update_run(
                self.run_id,
                status="completed",
                result=result,
                lease_owner=self._owner,
            )
        return result

    async def run_async(self, state: Mapping[str, Any] | None) -> dict[str, Any]:
        if self.store is not None:
            completed = await asyncio.to_thread(self._prepare, state)
        else:
            completed = self._prepare(state)
        if completed is not None:
            return completed
        heartbeat = self._start_heartbeat()
        try:
            result = await self.program.async_fn(
                self._start_state, self._dispatch_async
            )
        except BaseException as error:
            if heartbeat is not None:
                await heartbeat.astop()
            if self.store is not None:
                await asyncio.to_thread(self._record_failure, error)
            raise
        if heartbeat is not None:
            await heartbeat.astop()
        if self.store is not None:
            await asyncio.to_thread(
                self.store.update_run,
                self.run_id,
                status="completed",
                result=result,
                lease_owner=self._owner,
            )
        return result

    # ── Delta handling ───────────────────────────────────────────────────

    @staticmethod
    def _encode_result(module_name: str, result: Any) -> tuple[StoredDelta, bytes]:
        try:
            stored = normalize_delta(result)
            blob = encode_delta(stored)
            # Apply the MessagePack-normalized delta so the first run sees the
            # exact same value types (e.g. Struct -> dict) as a replayed run.
            return decode_delta(blob), blob
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"Invalid delta returned by module `{module_name}`: {error}"
            ) from error

    def _apply_dispatch(
        self,
        *,
        names: tuple[str, ...],
        state: Mapping[str, Any],
        deltas: list[StoredDelta | None],
    ) -> dict[str, Any]:
        named = [
            (name, delta)
            for name, delta in zip(names, deltas)
            if delta is not None and delta.kind != "none"
        ]
        if len(names) > 1:
            check_parallel_conflicts(named, state)
        result = state
        for _name, delta in named:
            result = apply_delta(result, delta)
        return result

    def _state_override(self, sequence: int) -> dict[str, Any] | None:
        marker = self._journal.get((sequence, -1))
        if marker is None or marker[0] != STATE_OVERRIDE_MODULE:
            return None
        if marker[1].kind != "state":
            return None
        return marker[1].value

    def _cached_or_missing(
        self, sequence: int, names: tuple[str, ...]
    ) -> tuple[list[StoredDelta | None], list[tuple[int, str]]]:
        deltas: list[StoredDelta | None] = [None] * len(names)
        missing: list[tuple[int, str]] = []
        for worker_index, name in enumerate(names):
            cached = self._journal.get((sequence, worker_index))
            if cached is not None and cached[0] == name:
                deltas[worker_index] = cached[1]
            else:
                missing.append((worker_index, name))
        return deltas, missing

    def _record_worker_result(
        self,
        *,
        sequence: int,
        worker_index: int,
        name: str,
        result: Any,
        deltas: list[StoredDelta | None],
        new_entries: list[tuple[int, str, bytes]],
    ) -> None:
        stored, blob = self._encode_result(name, result)
        deltas[worker_index] = stored
        self._journal[(sequence, worker_index)] = (name, stored)
        new_entries.append((worker_index, name, blob))

    def _collect_parallel_results(
        self,
        *,
        sequence: int,
        missing: list[tuple[int, str]],
        results: tuple[Any, ...],
        deltas: list[StoredDelta | None],
        new_entries: list[tuple[int, str, bytes]],
    ) -> None:
        failures: list[str] = []
        for (worker_index, name), result in zip(missing, results):
            error: BaseException | None = None
            if isinstance(result, TaskError):
                error = result.exception
            elif isinstance(result, BaseException):
                error = result
            if error is not None:
                if isinstance(error, _CONTROL_ERRORS) or isinstance(
                    error, asyncio.CancelledError
                ):
                    raise error
                failures.append(f"`{name}`: {error}")
                continue
            self._record_worker_result(
                sequence=sequence,
                worker_index=worker_index,
                name=name,
                result=result,
                deltas=deltas,
                new_entries=new_entries,
            )
        if failures:
            raise RuntimeError("Parallel execution failed for: " + ", ".join(failures))

    # ── Sync execution ───────────────────────────────────────────────────

    def _call_module_sync(self, name: str, state: dict[str, Any]) -> Any:
        module = self.modules[name]
        with inline_state_context():
            result = module(state)
        if inspect.iscoroutine(result):
            result.close()
            raise RuntimeError(
                f"Module `{name}` returned a coroutine in sync execution. "
                "Use `acall` instead."
            )
        return result

    def _invoke_sync_sequential(self, name: str, state: Mapping[str, Any]) -> Any:
        snapshot = snapshot_state(state)
        try:
            result = self._call_module_sync(name, snapshot)
        except _CONTROL_ERRORS:
            raise
        except Exception as error:
            raise RuntimeError(f"Execution failed for `{name}`: {error}") from error
        if isinstance(result, TaskError):
            raise RuntimeError(f"Execution failed for `{name}`: {result.exception}")
        return result

    def _invoke_sync_parallel(self, name: str, state: Mapping[str, Any]) -> Any:
        return self._call_module_sync(name, snapshot_state(state))

    def _dispatch_sync(
        self, site_id: int, names: tuple[str, ...], state: Mapping[str, Any]
    ) -> dict[str, Any]:
        self._sequence += 1
        sequence = self._sequence
        override = self._state_override(sequence)
        if override is not None:
            override = snapshot_state(override)
            self._validate_state(override)
            return override
        deltas, missing = self._cached_or_missing(sequence, names)
        new_entries: list[tuple[int, str, bytes]] = []
        if missing:
            if len(names) == 1:
                worker_index, name = missing[0]
                result = self._invoke_sync_sequential(name, state)
                self._record_worker_result(
                    sequence=sequence,
                    worker_index=worker_index,
                    name=name,
                    result=result,
                    deltas=deltas,
                    new_entries=new_entries,
                )
            else:
                functions = [
                    functools.partial(self._invoke_sync_parallel, name)
                    for _index, name in missing
                ]
                results = F.bcast_gather(functions, state)
                self._collect_parallel_results(
                    sequence=sequence,
                    missing=missing,
                    results=results,
                    deltas=deltas,
                    new_entries=new_entries,
                )
        new_state = self._apply_dispatch(
            names=names,
            state=state,
            deltas=deltas,
        )
        self._validate_state(new_state)
        if new_entries and self.store is not None:
            self.store.commit_step(
                self.run_id,
                sequence=sequence,
                site_id=site_id,
                modules=names,
                state=new_state,
                journal_entries=new_entries,
                lease_owner=self._owner,
                lease_seconds=self.lease_seconds,
            )
        return new_state

    # ── Async execution ──────────────────────────────────────────────────

    async def _call_module_async(self, name: str, state: dict[str, Any]) -> Any:
        module = self.modules[name]
        with inline_state_context():
            if hasattr(module, "acall"):
                result = await module.acall(state)
            elif inspect.iscoroutinefunction(module):
                result = await module(state)
            else:
                result = module(state)
                if inspect.isawaitable(result):
                    result = await result
        return result

    async def _invoke_async_sequential(
        self, name: str, state: Mapping[str, Any]
    ) -> Any:
        snapshot = snapshot_state(state)
        try:
            result = await self._call_module_async(name, snapshot)
        except _CONTROL_ERRORS:
            raise
        except Exception as error:
            raise RuntimeError(f"Execution failed for `{name}`: {error}") from error
        if isinstance(result, TaskError):
            raise RuntimeError(f"Execution failed for `{name}`: {result.exception}")
        return result

    async def _invoke_async_parallel(self, name: str, state: Mapping[str, Any]) -> Any:
        return await self._call_module_async(name, snapshot_state(state))

    async def _dispatch_async(
        self, site_id: int, names: tuple[str, ...], state: Mapping[str, Any]
    ) -> dict[str, Any]:
        self._sequence += 1
        sequence = self._sequence
        override = self._state_override(sequence)
        if override is not None:
            override = snapshot_state(override)
            self._validate_state(override)
            return override
        deltas, missing = self._cached_or_missing(sequence, names)
        new_entries: list[tuple[int, str, bytes]] = []
        if missing:
            if len(names) == 1:
                worker_index, name = missing[0]
                result = await self._invoke_async_sequential(name, state)
                self._record_worker_result(
                    sequence=sequence,
                    worker_index=worker_index,
                    name=name,
                    result=result,
                    deltas=deltas,
                    new_entries=new_entries,
                )
            else:
                functions = [
                    functools.partial(self._invoke_async_parallel, name)
                    for _index, name in missing
                ]
                results = await F.ascatter_gather(
                    functions,
                    args_list=[(state,)] * len(functions),
                )
                self._collect_parallel_results(
                    sequence=sequence,
                    missing=missing,
                    results=results,
                    deltas=deltas,
                    new_entries=new_entries,
                )
        new_state = self._apply_dispatch(
            names=names,
            state=state,
            deltas=deltas,
        )
        self._validate_state(new_state)
        if new_entries and self.store is not None:
            await asyncio.to_thread(
                self.store.commit_step,
                self.run_id,
                sequence=sequence,
                site_id=site_id,
                modules=names,
                state=new_state,
                journal_entries=new_entries,
                lease_owner=self._owner,
                lease_seconds=self.lease_seconds,
            )
        return new_state
