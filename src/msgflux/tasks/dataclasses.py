from __future__ import annotations

from typing import Any, Dict

import msgspec

from msgflux._private.record_snapshot import SnapshotStruct


class TaskProgress(SnapshotStruct):
    stage: str | None = None
    message: str | None = None
    current: int | None = None
    total: int | None = None
    percent: float | None = None

    def to_dict(self) -> Dict[str, Any]:
        return msgspec.structs.asdict(self)


class TaskActivity(SnapshotStruct):
    task_id: str
    kind: str
    summary: str
    created_at: str
    metadata: Dict[str, Any] = msgspec.field(default_factory=dict)


class TaskRecord(SnapshotStruct):
    task_id: str
    tool_name: str
    status: str
    created_at: str
    updated_at: str
    completed_at: str | None = None
    result: Any | None = None
    error: str | None = None
    progress: TaskProgress = msgspec.field(default_factory=TaskProgress)
    metadata: Dict[str, Any] = msgspec.field(default_factory=dict)
