"""SQLite-backed checkpoint and journal store for Inline workflows."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from threading import RLock
from typing import Any, NamedTuple

import msgspec

from msgflux._private.sqlite import prepare_sqlite_file
from msgflux.dsl.inline.codec import (
    STATE_OVERRIDE_MODULE,
    StoredDelta,
    decode_state,
    encode_delta,
    encode_state,
)

__all__ = [
    "CheckpointInfo",
    "InlineCheckpointStore",
    "InlineRunBusyError",
    "RunInfo",
]

_SYNCHRONOUS_MODES = frozenset({"OFF", "NORMAL", "FULL", "EXTRA"})

_CREATE_TABLES = """
CREATE TABLE IF NOT EXISTS inline_runs (
    run_id          TEXT PRIMARY KEY,
    namespace       TEXT NOT NULL,
    session_id      TEXT,
    definition_hash TEXT NOT NULL,
    source          TEXT NOT NULL,
    initial_state   BLOB NOT NULL,
    status          TEXT NOT NULL,
    result          BLOB,
    error           TEXT,
    parent_run_id   TEXT,
    fork_revision   INTEGER,
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL,
    lease_owner     TEXT,
    lease_expires_at REAL
);

CREATE TABLE IF NOT EXISTS inline_journal (
    run_id        TEXT NOT NULL,
    sequence      INTEGER NOT NULL,
    worker_index  INTEGER NOT NULL,
    module_name   TEXT NOT NULL,
    delta         BLOB NOT NULL,
    created_at    REAL NOT NULL,
    PRIMARY KEY (run_id, sequence, worker_index),
    FOREIGN KEY (run_id) REFERENCES inline_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS inline_checkpoints (
    run_id       TEXT NOT NULL,
    revision     INTEGER NOT NULL,
    site_id      INTEGER NOT NULL,
    modules      TEXT NOT NULL,
    state        BLOB NOT NULL,
    created_at   REAL NOT NULL,
    PRIMARY KEY (run_id, revision),
    FOREIGN KEY (run_id) REFERENCES inline_runs(run_id) ON DELETE CASCADE
);
"""


class RunInfo(msgspec.Struct, frozen=True, kw_only=True):
    """Metadata for one durable Inline run."""

    run_id: str
    namespace: str
    session_id: str | None
    definition_hash: str
    status: str
    created_at: float
    updated_at: float
    parent_run_id: str | None = None
    fork_revision: int | None = None
    error: str | None = None


class CheckpointInfo(msgspec.Struct, frozen=True, kw_only=True):
    """Metadata for one checkpoint revision."""

    run_id: str
    revision: int
    site_id: int
    modules: tuple[str, ...]
    created_at: float


class JournalRow(NamedTuple):
    sequence: int
    worker_index: int
    module_name: str
    delta: bytes


class InlineRunBusyError(RuntimeError):
    """Raised when another caller holds the active execution lease for a run."""

    def __init__(
        self,
        run_id: str,
        owner: str | None = None,
        expires_at: float | None = None,
    ) -> None:
        self.run_id = run_id
        self.owner = owner
        self.expires_at = expires_at
        super().__init__(f"Run `{run_id}` is already running under an active lease")


class InlineCheckpointStore:
    """SQLite checkpoint, journal, and time-travel store for Inline runs.

    Every completed dispatch is committed as a checkpoint state snapshot and
    per-module journal deltas. Re-running a ``run_id`` replays committed module
    results instead of re-executing them. Historical checkpoints can be read
    with :meth:`get_checkpoint` or branched with :meth:`fork_run`.
    """

    def __init__(
        self,
        path: str | Path = ".msgflux/inline.sqlite3",
        *,
        synchronous: str = "FULL",
    ) -> None:
        mode = synchronous.upper() if isinstance(synchronous, str) else None
        if mode not in _SYNCHRONOUS_MODES:
            raise ValueError(
                f"synchronous must be one of {sorted(_SYNCHRONOUS_MODES)}, "
                f"given {synchronous!r}"
            )
        self.path = Path(path)
        self._lock = RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        prepare_sqlite_file(self.path)
        self._conn = sqlite3.connect(
            self.path,
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(f"PRAGMA synchronous={mode}")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(_CREATE_TABLES)
        columns = {
            row[1] for row in self._conn.execute("PRAGMA table_info(inline_runs)")
        }
        if "lease_owner" not in columns:
            self._conn.execute("ALTER TABLE inline_runs ADD COLUMN lease_owner TEXT")
        if "lease_expires_at" not in columns:
            self._conn.execute(
                "ALTER TABLE inline_runs ADD COLUMN lease_expires_at REAL"
            )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> InlineCheckpointStore:
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()

    def _rollback(self, error: BaseException) -> None:
        try:
            if self._conn.in_transaction:
                self._conn.rollback()
        except sqlite3.Error as rollback_error:
            error.add_note(f"SQLite rollback failed: {rollback_error}")

    @staticmethod
    def _row_to_run(row: tuple[Any, ...]) -> RunInfo:
        return RunInfo(
            run_id=row[0],
            namespace=row[1],
            session_id=row[2],
            definition_hash=row[3],
            status=row[5],
            created_at=row[7],
            updated_at=row[8],
            error=row[6],
            parent_run_id=row[9],
            fork_revision=row[10],
        )

    @staticmethod
    def _validate_run_id(run_id: str) -> None:
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("`run_id` must be a non-empty string")

    def create_run(
        self,
        run_id: str,
        *,
        namespace: str,
        session_id: str | None,
        definition_hash: str,
        source: str,
        initial_state: Mapping[str, Any],
        parent_run_id: str | None = None,
        fork_revision: int | None = None,
        lease_owner: str | None = None,
        lease_seconds: float | None = None,
    ) -> RunInfo:
        self._validate_run_id(run_id)
        initial_blob = encode_state(initial_state)
        now = time.time()
        lease_expiry = None
        if lease_owner is not None:
            if (
                isinstance(lease_seconds, bool)
                or not isinstance(lease_seconds, (int, float))
                or not math.isfinite(lease_seconds)
                or lease_seconds <= 0
            ):
                raise ValueError("`lease_seconds` must be positive")
            lease_expiry = now + lease_seconds
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO inline_runs
                        (run_id, namespace, session_id, definition_hash, source,
                         initial_state, status, result, error, parent_run_id,
                         fork_revision, created_at, updated_at, lease_owner,
                         lease_expires_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'running', NULL, NULL, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        run_id,
                        namespace,
                        session_id,
                        definition_hash,
                        source,
                        initial_blob,
                        parent_run_id,
                        fork_revision,
                        now,
                        now,
                        lease_owner,
                        lease_expiry,
                    ),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as error:
                self._rollback(error)
                raise ValueError(f"Run `{run_id}` already exists") from error
            except BaseException as error:
                self._rollback(error)
                raise
        run = self.get_run(run_id)
        if run is None:
            raise RuntimeError(f"Run `{run_id}` disappeared after creation")
        return run

    def get_run(self, run_id: str) -> RunInfo | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT run_id, namespace, session_id, definition_hash, source,
                       status, error, created_at, updated_at, parent_run_id,
                       fork_revision
                FROM inline_runs WHERE run_id=?
                """,
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return self._row_to_run(row)

    def load_initial_state(self, run_id: str) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT initial_state FROM inline_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Run `{run_id}` not found")
        return decode_state(bytes(row[0]))

    def load_result(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT result FROM inline_runs WHERE run_id=?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise ValueError(f"Run `{run_id}` not found")
        if row[0] is None:
            return None
        return decode_state(bytes(row[0]))

    def load_journal(self, run_id: str) -> list[JournalRow]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT sequence, worker_index, module_name, delta
                FROM inline_journal WHERE run_id=?
                ORDER BY sequence ASC, worker_index ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            JournalRow(int(row[0]), int(row[1]), row[2], bytes(row[3])) for row in rows
        ]

    def acquire_run(
        self,
        run_id: str,
        *,
        owner: str,
        lease_seconds: float,
    ) -> str:
        """Atomically acquire the single-writer lease for a non-completed run.

        Returns ``"missing"``, ``"completed"``, or ``"acquired"``. Failed runs
        and running runs whose lease expired or is unset can be reclaimed.
        """
        self._validate_run_id(run_id)
        if not isinstance(owner, str) or not owner:
            raise ValueError("`owner` must be a non-empty string")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise ValueError("`lease_seconds` must be positive")
        with self._lock:
            cursor = self._conn.cursor()
            try:
                cursor.execute("BEGIN IMMEDIATE")
                row = cursor.execute(
                    """
                    SELECT status, lease_owner, lease_expires_at
                    FROM inline_runs WHERE run_id=?
                    """,
                    (run_id,),
                ).fetchone()
                if row is None:
                    self._conn.commit()
                    return "missing"
                status, lease_owner, lease_expires_at = row
                if status == "completed":
                    self._conn.commit()
                    return "completed"
                now = time.time()
                lease_active = (
                    status == "running"
                    and lease_owner is not None
                    and lease_expires_at is not None
                    and lease_expires_at > now
                )
                if lease_active and lease_owner != owner:
                    self._conn.rollback()
                    raise InlineRunBusyError(run_id, lease_owner, lease_expires_at)
                cursor.execute(
                    """
                    UPDATE inline_runs
                    SET status='running', result=NULL, error=NULL,
                        updated_at=?, lease_owner=?, lease_expires_at=?
                    WHERE run_id=?
                    """,
                    (now, owner, now + lease_seconds, run_id),
                )
                self._conn.commit()
                return "acquired"
            except InlineRunBusyError:
                raise
            except BaseException as error:
                self._rollback(error)
                raise

    def renew_run_lease(
        self,
        run_id: str,
        *,
        owner: str,
        lease_seconds: float,
    ) -> float:
        """Extend an active execution lease and return its new expiry time."""
        self._validate_run_id(run_id)
        if not isinstance(owner, str) or not owner:
            raise ValueError("`owner` must be a non-empty string")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, (int, float))
            or not math.isfinite(lease_seconds)
            or lease_seconds <= 0
        ):
            raise ValueError("`lease_seconds` must be positive")
        now = time.time()
        expiry = now + lease_seconds
        with self._lock:
            cursor = self._conn.cursor()
            try:
                cursor.execute(
                    """
                    UPDATE inline_runs
                    SET updated_at=?, lease_expires_at=?
                    WHERE run_id=? AND lease_owner=? AND status='running'
                    """,
                    (now, expiry, run_id, owner),
                )
                if cursor.rowcount == 0:
                    row = cursor.execute(
                        """
                        SELECT lease_owner, lease_expires_at
                        FROM inline_runs WHERE run_id=?
                        """,
                        (run_id,),
                    ).fetchone()
                    if row is None:
                        raise ValueError(f"Run `{run_id}` not found")
                    raise InlineRunBusyError(run_id, row[0], row[1])
                self._conn.commit()
                return expiry
            except BaseException as error:
                self._rollback(error)
                raise

    def commit_step(
        self,
        run_id: str,
        *,
        sequence: int,
        site_id: int,
        modules: Iterable[str],
        state: Mapping[str, Any],
        journal_entries: Iterable[tuple[int, str, bytes]],
        lease_owner: str | None = None,
        lease_seconds: float | None = None,
    ) -> None:
        state_blob = encode_state(state)
        modules_json = json.dumps(list(modules))
        now = time.time()
        with self._lock:
            cursor = self._conn.cursor()
            try:
                cursor.execute("BEGIN IMMEDIATE")
                row = cursor.execute(
                    "SELECT lease_owner FROM inline_runs WHERE run_id=?",
                    (run_id,),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Run `{run_id}` not found")
                if lease_owner is not None and row[0] != lease_owner:
                    raise InlineRunBusyError(run_id, row[0], None)
                for worker_index, module_name, delta_blob in journal_entries:
                    cursor.execute(
                        """
                        INSERT OR REPLACE INTO inline_journal
                            (run_id, sequence, worker_index, module_name, delta,
                             created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            run_id,
                            sequence,
                            worker_index,
                            module_name,
                            delta_blob,
                            now,
                        ),
                    )
                cursor.execute(
                    """
                    INSERT OR REPLACE INTO inline_checkpoints
                        (run_id, revision, site_id, modules, state, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (run_id, sequence, site_id, modules_json, state_blob, now),
                )
                if lease_owner is not None and lease_seconds is not None:
                    cursor.execute(
                        """
                        UPDATE inline_runs
                        SET updated_at=?, lease_expires_at=?
                        WHERE run_id=? AND lease_owner=?
                        """,
                        (now, now + lease_seconds, run_id, lease_owner),
                    )
                else:
                    cursor.execute(
                        "UPDATE inline_runs SET updated_at=? WHERE run_id=?",
                        (now, run_id),
                    )
                self._conn.commit()
            except BaseException as error:
                self._rollback(error)
                raise

    def update_run(
        self,
        run_id: str,
        *,
        status: str,
        result: Mapping[str, Any] | None = None,
        error: str | None = None,
        lease_owner: str | None = None,
    ) -> None:
        result_blob = None if result is None else encode_state(result)
        now = time.time()
        terminal = status in {"completed", "failed"}
        assignment = (
            "status=?, result=?, error=?, updated_at=?, "
            "lease_owner=NULL, lease_expires_at=NULL"
            if terminal
            else "status=?, result=?, error=?, updated_at=?"
        )
        params: list[Any] = [status, result_blob, error, now]
        where = "WHERE run_id=?"
        params.append(run_id)
        if lease_owner is not None:
            where += " AND lease_owner=?"
            params.append(lease_owner)
        query = f"UPDATE inline_runs SET {assignment} {where}"  # noqa: S608
        with self._lock:
            try:
                cursor = self._conn.execute(query, params)
                if cursor.rowcount == 0:
                    existing = self._conn.execute(
                        "SELECT lease_owner FROM inline_runs WHERE run_id=?",
                        (run_id,),
                    ).fetchone()
                    if existing is None:
                        raise ValueError(f"Run `{run_id}` not found")
                    raise InlineRunBusyError(run_id, existing[0], None)
                self._conn.commit()
            except BaseException as exc:
                self._rollback(exc)
                raise

    def list_checkpoints(self, run_id: str) -> list[CheckpointInfo]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT revision, site_id, modules, created_at
                FROM inline_checkpoints WHERE run_id=?
                ORDER BY revision ASC
                """,
                (run_id,),
            ).fetchall()
        return [
            CheckpointInfo(
                run_id=run_id,
                revision=int(row[0]),
                site_id=int(row[1]),
                modules=tuple(json.loads(row[2])),
                created_at=float(row[3]),
            )
            for row in rows
        ]

    def get_checkpoint(self, run_id: str, revision: int) -> dict[str, Any]:
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise TypeError("`revision` must be an int")
        if revision < 0:
            raise ValueError("`revision` must be non-negative")
        if revision == 0:
            return self.load_initial_state(run_id)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT state FROM inline_checkpoints
                WHERE run_id=? AND revision=?
                """,
                (run_id, revision),
            ).fetchone()
        if row is None:
            raise ValueError(
                f"Checkpoint revision {revision} not found for run `{run_id}`"
            )
        return decode_state(bytes(row[0]))

    def fork_run(
        self,
        source_run_id: str,
        revision: int,
        new_run_id: str,
        *,
        state: Mapping[str, Any] | None = None,
    ) -> RunInfo:
        self._validate_run_id(new_run_id)
        if isinstance(revision, bool) or not isinstance(revision, int):
            raise TypeError("`revision` must be an int")
        if revision < 0:
            raise ValueError("`revision` must be non-negative")
        override_blob = None if state is None else encode_state(state)
        now = time.time()
        with self._lock:
            cursor = self._conn.cursor()
            try:
                cursor.execute("BEGIN IMMEDIATE")
                source = cursor.execute(
                    """
                    SELECT namespace, session_id, definition_hash, source,
                           initial_state
                    FROM inline_runs WHERE run_id=?
                    """,
                    (source_run_id,),
                ).fetchone()
                if source is None:
                    raise ValueError(f"Source run `{source_run_id}` not found")
                if cursor.execute(
                    "SELECT 1 FROM inline_runs WHERE run_id=?", (new_run_id,)
                ).fetchone():
                    raise ValueError(f"Run `{new_run_id}` already exists")
                if (
                    revision > 0
                    and cursor.execute(
                        """
                    SELECT 1 FROM inline_checkpoints
                    WHERE run_id=? AND revision=?
                    """,
                        (source_run_id, revision),
                    ).fetchone()
                    is None
                ):
                    raise ValueError(
                        f"Checkpoint revision {revision} not found for "
                        f"run `{source_run_id}`"
                    )

                initial_blob = source[4]
                if revision == 0 and override_blob is not None:
                    initial_blob = override_blob

                cursor.execute(
                    """
                    INSERT INTO inline_runs
                        (run_id, namespace, session_id, definition_hash, source,
                         initial_state, status, result, error, parent_run_id,
                         fork_revision, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'running', NULL, NULL, ?, ?, ?, ?)
                    """,
                    (
                        new_run_id,
                        source[0],
                        source[1],
                        source[2],
                        source[3],
                        initial_blob,
                        source_run_id,
                        revision,
                        now,
                        now,
                    ),
                )
                cursor.execute(
                    """
                    INSERT INTO inline_journal
                        (run_id, sequence, worker_index, module_name, delta,
                         created_at)
                    SELECT ?, sequence, worker_index, module_name, delta, created_at
                    FROM inline_journal
                    WHERE run_id=? AND sequence <= ?
                    """,
                    (new_run_id, source_run_id, revision),
                )
                cursor.execute(
                    """
                    INSERT INTO inline_checkpoints
                        (run_id, revision, site_id, modules, state, created_at)
                    SELECT ?, revision, site_id, modules, state, created_at
                    FROM inline_checkpoints
                    WHERE run_id=? AND revision <= ?
                    """,
                    (new_run_id, source_run_id, revision),
                )
                if override_blob is not None and revision > 0:
                    cursor.execute(
                        """
                        DELETE FROM inline_journal
                        WHERE run_id=? AND sequence=?
                        """,
                        (new_run_id, revision),
                    )
                    marker = StoredDelta(
                        kind="state",
                        value=decode_state(override_blob),
                    )
                    cursor.execute(
                        """
                        INSERT INTO inline_journal
                            (run_id, sequence, worker_index, module_name,
                             delta, created_at)
                        VALUES (?, ?, -1, ?, ?, ?)
                        """,
                        (
                            new_run_id,
                            revision,
                            STATE_OVERRIDE_MODULE,
                            encode_delta(marker),
                            now,
                        ),
                    )
                    cursor.execute(
                        """
                        UPDATE inline_checkpoints SET state=?
                        WHERE run_id=? AND revision=?
                        """,
                        (override_blob, new_run_id, revision),
                    )
                self._conn.commit()
            except BaseException as error:
                self._rollback(error)
                raise
        run = self.get_run(new_run_id)
        if run is None:
            raise RuntimeError(f"Run `{new_run_id}` disappeared after creation")
        return run

    def list_runs(
        self,
        *,
        namespace: str | None = None,
        session_id: str | None = None,
        status: str | None = None,
    ) -> list[RunInfo]:
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace=?")
            params.append(namespace)
        if session_id is not None:
            clauses.append("session_id=?")
            params.append(session_id)
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT run_id, namespace, session_id, definition_hash, "  # noqa: S608
            "source, status, error, created_at, updated_at, "
            "parent_run_id, fork_revision FROM inline_runs "
            + where
            + " ORDER BY updated_at DESC"
        )
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_run(row) for row in rows]

    def delete_run(self, run_id: str) -> bool:
        with self._lock:
            try:
                cursor = self._conn.execute(
                    "DELETE FROM inline_runs WHERE run_id=?", (run_id,)
                )
                self._conn.commit()
            except BaseException as error:
                self._rollback(error)
                raise
        return cursor.rowcount > 0
