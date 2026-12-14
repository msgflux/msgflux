"""Return freed heap pages to the OS after agent runs.

Long agent runs allocate and free many short-lived buffers (model payloads,
checkpoint JSON). glibc keeps freed arenas mapped, so RSS stays at its peak
long after the run ends; with dozens of subagents per process that idle
footprint adds up. ``malloc_trim`` hands those pages back.

One worker per process groups nearby run completions so the last run
can release its inputs before glibc scans the heap. Set
``MSGFLUX_MALLOC_TRIM=0`` to disable it. It is a no-op outside glibc.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from contextvars import Context
from threading import Lock, Thread
from typing import Any, Iterator, Optional

TRIM_INTERVAL_SECONDS = 1.0

_malloc_trim: Optional[Any] = None
_resolved = False


def _resolve() -> Optional[Any]:
    global _malloc_trim, _resolved  # noqa: PLW0603
    if not _resolved:
        if sys.platform.startswith("linux") and os.environ.get(
            "MSGFLUX_MALLOC_TRIM", "1"
        ).strip().lower() not in {"0", "false", "no", "off"}:
            try:
                libc = ctypes.CDLL(None)
                trim = libc.malloc_trim
            except (OSError, AttributeError):
                trim = None
            if trim is not None:
                trim.argtypes = [ctypes.c_size_t]
                trim.restype = ctypes.c_int
            _malloc_trim = trim
        _resolved = True
    return _malloc_trim


class _TrimScheduler:
    """Coalesce requests without retaining the caller or its Agent context."""

    def __init__(self):
        self._lock = Lock()
        self._active = False
        self._runs = 0
        self._due: float | None = None
        self._last_trim = float("-inf")

    def _schedule_locked(self) -> bool:
        self._due = time.monotonic() + TRIM_INTERVAL_SECONDS
        if self._active or self._runs:
            return False
        self._active = True
        return True

    @contextmanager
    def activity(self, trim) -> Iterator[None]:
        with self._lock:
            self._runs += 1
        try:
            yield
        finally:
            # The parent lock may be stale if a context exits after fork.
            if self is _scheduler:
                with self._lock:
                    self._runs -= 1
                    start = self._due is not None and self._schedule_locked()
                if start:
                    self._start(trim)

    def request(self, trim, *, background: bool) -> bool:
        if background:
            with self._lock:
                start = self._schedule_locked()
            return start and self._start(trim)
        with self._lock:
            now = time.monotonic()
            if (
                self._active
                or self._runs
                or now - self._last_trim < TRIM_INTERVAL_SECONDS
            ):
                return False
            self._last_trim = now
            self._active = True
        self._run(trim)
        return True

    def _start(self, trim) -> bool:
        # Python 3.14 can inherit ContextVars, including the whole trajectory.
        options = {"context": Context()} if sys.version_info >= (3, 14) else {}
        try:
            Thread(
                target=self._wait_and_run,
                args=(trim,),
                name="msgflux-malloc-trim",
                daemon=True,
                **options,
            ).start()
        except RuntimeError:
            with self._lock:
                self._due = None
                self._active = False
            return False
        return True

    def _run(self, trim) -> None:
        try:
            trim(0)
        finally:
            # A completion during the native call needs a later pass.
            with self._lock:
                pending = self._active = self._due is not None and not self._runs
            if pending:
                self._start(trim)

    def _wait_and_run(self, trim) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                if self._runs or self._due is None:
                    # The last exiting Agent will re-arm the deferred request.
                    self._active = False
                    return
                delay = self._due - now
                if delay <= 0:
                    self._due = None
                    self._last_trim = now
                    break
            time.sleep(delay)
        self._run(trim)


_scheduler = _TrimScheduler()


def _reset_scheduler() -> None:
    global _scheduler  # noqa: PLW0603
    _scheduler = _TrimScheduler()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_scheduler)


def agent_activity():
    """Defer heap scans until overlapping Agent execution contexts unwind."""
    trim = _resolve()
    return _scheduler.activity(trim) if trim is not None else nullcontext()


def release_freed_memory(*, background: bool = True) -> bool:
    """Request a process-wide trim and return whether this started new work.

    The default worker waits for a gap between Agent runs. Synchronous calls run
    immediately when no worker is active and the throttle interval has passed.
    """
    trim = _resolve()
    return trim is not None and _scheduler.request(trim, background=background)
