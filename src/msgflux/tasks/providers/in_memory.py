from __future__ import annotations

import time
from copy import deepcopy
from threading import RLock
from typing import Any, Dict, List, Mapping
from uuid import uuid4

from msgspec.structs import replace

from msgflux.exceptions import TaskIdCollisionError
from msgflux.tasks.dataclasses import TaskActivity, TaskRecord
from msgflux.tasks.lease import TaskLease
from msgflux.tasks.records import TaskSummary
from msgflux.tasks.registry import register_task_store
from msgflux.tasks.types import InMemoryTaskStoreType
from msgflux.utils.errors import exception_message
from msgflux.utils.time import utc_now_isoformat


@register_task_store
class InMemoryTaskStore(InMemoryTaskStoreType):
    """Thread-safe in-memory store for background task state."""

    provider = "default"

    def __init__(self):
        self._lock = RLock()
        self._tasks: Dict[str, TaskRecord] = {}
        self._activities: Dict[str, List[TaskActivity]] = {}
        self._messages: Dict[str, Dict[str, str]] = {}
        self._worker_leases: Dict[str, TaskLease] = {}
        self._clock = time.time

    def claim_worker(
        self,
        task_id: str,
        owner_id: str,
        *,
        lease_seconds: float,
        recover_expired: bool = False,
    ) -> TaskLease | None:
        if lease_seconds <= 0:
            raise ValueError("`lease_seconds` must be positive")
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            now = self._clock()
            previous = self._worker_leases.get(task_id)
            can_claim = task.status == "queued" or (
                recover_expired
                and task.status == "running"
                and previous is not None
                and previous.expires_at <= now
            )
            if not can_claim:
                return None
            lease = TaskLease(task_id, owner_id, now + lease_seconds)
            self._worker_leases[task_id] = lease
            task.status = "running"
            task.updated_at = utc_now_isoformat()
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="status",
                    summary="Task running.",
                    created_at=task.updated_at,
                    metadata={"status": "running"},
                )
            )
            return lease

    def get_worker_lease(self, task_id: str) -> TaskLease | None:
        with self._lock:
            return self._worker_leases.get(task_id)

    def renew_worker(
        self, task_id: str, owner_id: str, *, lease_seconds: float
    ) -> bool:
        if lease_seconds <= 0:
            raise ValueError("`lease_seconds` must be positive")
        with self._lock:
            task = self._tasks.get(task_id)
            lease = self._worker_leases.get(task_id)
            now = self._clock()
            if (
                task is None
                or task.status != "running"
                or lease is None
                or lease.owner_id != owner_id
                or lease.expires_at <= now
            ):
                return False
            self._worker_leases[task_id] = TaskLease(
                task_id, owner_id, now + lease_seconds
            )
            return True

    def release_worker(self, task_id: str, owner_id: str) -> bool:
        with self._lock:
            lease = self._worker_leases.get(task_id)
            if lease is None or lease.owner_id != owner_id:
                return False
            self._worker_leases[task_id] = TaskLease(
                task_id, owner_id, min(lease.expires_at, self._clock() - 1)
            )
            return True

    def _owns_worker_locked(self, task_id: str, owner_id: str | None) -> bool:
        if owner_id is None:
            return task_id not in self._worker_leases
        lease = self._worker_leases.get(task_id)
        return bool(
            lease is not None
            and lease.owner_id == owner_id
            and lease.expires_at > self._clock()
        )

    def enqueue_message(self, task_id: str, message_id: str, message: str) -> bool:
        """Persist a message against the task, independent of its current run."""
        with self._lock:
            if task_id not in self._tasks:
                return False
            self._messages.setdefault(task_id, {}).setdefault(message_id, message)
            return True

    def pending_messages(self, task_id: str) -> List[tuple[str, str]]:
        with self._lock:
            return list(self._messages.get(task_id, {}).items())

    def ack_messages(self, task_id: str, message_ids: List[str]) -> None:
        with self._lock:
            pending = self._messages.get(task_id)
            if pending is None:
                return
            for message_id in message_ids:
                pending.pop(message_id, None)
            if not pending:
                self._messages.pop(task_id, None)

    # --- Query Operations ---

    def create(
        self,
        tool_name: str,
        *,
        task_id: str | None = None,
        metadata: Dict[str, Any] | None = None,
    ) -> TaskRecord:
        now = utc_now_isoformat()
        task = TaskRecord(
            task_id=task_id or uuid4().hex[:8],
            tool_name=tool_name,
            status="queued",
            created_at=now,
            updated_at=now,
            metadata=deepcopy(metadata or {}),
        )
        with self._lock:
            if task.task_id in self._tasks:
                raise TaskIdCollisionError(task.task_id)
            self._tasks[task.task_id] = task
            self._activities[task.task_id] = []
            self._activities[task.task_id].append(
                TaskActivity(
                    task_id=task.task_id,
                    kind="status",
                    summary="Task queued.",
                    created_at=now,
                    metadata={"status": "queued", "tool": tool_name},
                )
            )
        return self.get(task.task_id)  # type: ignore[return-value]

    def get(self, task_id: str, *, include_result: bool = True) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            snapshot = task if include_result else replace(task, result=None)
            return deepcopy(snapshot)

    def list(
        self, *, status: str | None = None, include_result: bool = True
    ) -> List[TaskRecord]:
        with self._lock:
            tasks = list(self._tasks.values())
            if status is not None:
                tasks = [task for task in tasks if task.status == status]
            if not include_result:
                tasks = [replace(task, result=None) for task in tasks]
            return deepcopy(tasks)

    def list_summaries(self, *, thread_id: str, run_id: str) -> List[TaskSummary]:
        with self._lock:
            summaries = [
                TaskSummary(
                    task_id=task.task_id,
                    tool_name=task.tool_name,
                    status=task.status,
                    updated_at=task.updated_at,
                    error=task.error,
                )
                for task in self._tasks.values()
                if task.metadata.get("thread_id") == thread_id
                and (
                    task.metadata.get("root_run_id") == run_id
                    or task.metadata.get("parent_run_id") == run_id
                )
            ]
        return sorted(
            summaries, key=lambda item: (item.updated_at, item.task_id), reverse=True
        )

    def has_unfinished_for_thread(self, *, thread_id: str) -> bool:
        """Check active task metadata without copying task payloads or results."""
        with self._lock:
            return any(
                task.status in {"queued", "running", "paused"}
                and task.metadata.get("thread_id") == thread_id
                for task in self._tasks.values()
            )

    def list_activity(
        self, task_id: str, *, limit: int | None = None
    ) -> List[TaskActivity]:
        with self._lock:
            activity = deepcopy(self._activities.get(task_id, []))
        if limit is not None:
            return activity[-limit:]
        return activity

    def get_last_activity(self, task_id: str) -> TaskActivity | None:
        with self._lock:
            activity = self._activities.get(task_id, [])
            if not activity:
                return None
            return deepcopy(activity[-1])

    def add_activity(
        self,
        task_id: str,
        *,
        kind: str,
        summary: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> TaskActivity | None:
        with self._lock:
            if task_id not in self._tasks:
                return None
            activity = TaskActivity(
                task_id=task_id,
                kind=kind,
                summary=summary,
                created_at=utc_now_isoformat(),
                metadata=deepcopy(dict(metadata or {})),
            )
            self._activities.setdefault(task_id, []).append(activity)
            return deepcopy(activity)

    def update_metadata(
        self,
        task_id: str,
        metadata: Mapping[str, Any],
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            task.metadata.update(deepcopy(dict(metadata)))
            task.updated_at = utc_now_isoformat()
            return deepcopy(task)

    # --- State Transitions ---

    def set_running(
        self,
        task_id: str,
        *,
        stage: str | None = None,
        message: str | None = None,
        owner_id: str | None = None,
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not self._owns_worker_locked(task_id, owner_id):
                return None
            task.status = "running"
            task.updated_at = utc_now_isoformat()
            if stage is not None:
                task.progress.stage = stage
            if message is not None:
                task.progress.message = message
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="status",
                    summary="Task running.",
                    created_at=task.updated_at,
                    metadata={
                        "status": "running",
                        "stage": task.progress.stage,
                        "message": task.progress.message,
                    },
                )
            )
            return deepcopy(task)

    def update_progress(
        self,
        task_id: str,
        *,
        stage: str | None = None,
        message: str | None = None,
        current: int | None = None,
        total: int | None = None,
        percent: float | None = None,
        owner_id: str | None = None,
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not self._owns_worker_locked(task_id, owner_id):
                return None
            if task.status == "queued":
                task.status = "running"
            task.updated_at = utc_now_isoformat()
            if stage is not None:
                task.progress.stage = stage
            if message is not None:
                task.progress.message = message
            if current is not None:
                task.progress.current = current
            if total is not None:
                task.progress.total = total
            if (
                percent is None
                and task.progress.current is not None
                and task.progress.total
            ):
                percent = (task.progress.current / task.progress.total) * 100
            if percent is not None:
                task.progress.percent = round(percent, 2)
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="progress",
                    summary=task.progress.message
                    or task.progress.stage
                    or "Progress updated.",
                    created_at=task.updated_at,
                    metadata=task.progress.to_dict(),
                )
            )
            return deepcopy(task)

    def complete(
        self, task_id: str, result: Any, *, owner_id: str | None = None
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not self._owns_worker_locked(task_id, owner_id):
                return None
            now = utc_now_isoformat()
            task.status = "completed"
            task.updated_at = now
            task.completed_at = now
            task.result = result
            task.error = None
            task.metadata["interrupt_requested"] = False
            self._worker_leases.pop(task_id, None)
            if task.progress.percent is None and task.progress.total:
                task.progress.percent = 100.0
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="status",
                    summary="Task completed.",
                    created_at=now,
                    metadata={"status": "completed"},
                )
            )
            return deepcopy(task)

    def fail(
        self, task_id: str, error: Any, *, owner_id: str | None = None
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not self._owns_worker_locked(task_id, owner_id):
                return None
            now = utc_now_isoformat()
            task.status = "failed"
            task.updated_at = now
            task.completed_at = now
            task.error = (
                exception_message(error)
                if isinstance(error, BaseException)
                else str(error)
            )
            task.metadata["interrupt_requested"] = False
            self._worker_leases.pop(task_id, None)
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="error",
                    summary="Task failed.",
                    created_at=now,
                    metadata={"status": "failed", "error": task.error},
                )
            )
            return deepcopy(task)

    def interrupt(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        owner_id: str | None = None,
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not self._owns_worker_locked(task_id, owner_id):
                return None
            now = utc_now_isoformat()
            task.status = "interrupted"
            task.updated_at = now
            task.completed_at = now
            task.metadata["interrupt_requested"] = False
            self._worker_leases.pop(task_id, None)
            if reason:
                task.metadata["interrupt_reason"] = reason
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="status",
                    summary="Task interrupted.",
                    created_at=now,
                    metadata={"status": "interrupted", "reason": reason},
                )
            )
            return deepcopy(task)

    def pause(
        self,
        task_id: str,
        *,
        reason: str | None = None,
        owner_id: str | None = None,
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None or not self._owns_worker_locked(task_id, owner_id):
                return None
            now = utc_now_isoformat()
            task.status = "paused"
            task.updated_at = now
            task.metadata["interrupt_requested"] = False
            self._worker_leases.pop(task_id, None)
            if reason:
                task.metadata["pause_reason"] = reason
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="status",
                    summary="Task paused.",
                    created_at=now,
                    metadata={"status": "paused", "reason": reason},
                )
            )
            return deepcopy(task)

    def request_interrupt(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if task.status in {"completed", "failed", "interrupted"}:
                return deepcopy(task)
            if task.status == "queued" and task_id not in self._worker_leases:
                return self.interrupt(
                    task_id,
                    reason="Task was cancelled before it started running.",
                )
            now = utc_now_isoformat()
            task.updated_at = now
            task.metadata["interrupt_requested"] = True
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="status",
                    summary="Interrupt requested.",
                    created_at=now,
                    metadata={"status": task.status},
                )
            )
            return deepcopy(task)

    def clear_interrupt_request(self, task_id: str) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            task.metadata["interrupt_requested"] = False
            task.updated_at = utc_now_isoformat()
            return deepcopy(task)

    def requeue(
        self,
        task_id: str,
        *,
        expected_status: str | None = None,
        expected_generation: int | None = None,
        run_id: str | None = None,
    ) -> TaskRecord | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return None
            if expected_status is not None:
                if (
                    task.status != expected_status
                    or task.metadata.get("resume_generation", 0) != expected_generation
                ):
                    return None
                task.metadata["resume_generation"] = expected_generation + 1
            if run_id is not None:
                previous_run_id = task.metadata.get("checkpoint_run_id")
                if (
                    run_id != previous_run_id
                    and isinstance(previous_run_id, str)
                    and previous_run_id
                ):
                    task.metadata["checkpoint_origin_run_id"] = previous_run_id
                elif run_id != previous_run_id:
                    task.metadata.pop("checkpoint_origin_run_id", None)
                task.metadata["checkpoint_run_id"] = run_id
            now = utc_now_isoformat()
            task.status = "queued"
            task.updated_at = now
            task.completed_at = None
            task.result = None
            task.error = None
            task.metadata["interrupt_requested"] = False
            task.metadata.pop("interrupt_reason", None)
            task.metadata.pop("pause_reason", None)
            self._activities.setdefault(task_id, []).append(
                TaskActivity(
                    task_id=task_id,
                    kind="status",
                    summary="Task re-queued.",
                    created_at=now,
                    metadata={"status": "queued"},
                )
            )
            return deepcopy(task)
