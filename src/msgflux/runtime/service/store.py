"""Small SQLite admission journal; conversation and task stores remain separate."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from threading import RLock
from time import monotonic, sleep, time

import msgspec

from msgflux._private.sqlite import execute_guarded_write, prepare_sqlite_file
from msgflux.runtime.context import new_run_id
from msgflux.runtime.permissions import ResourcePermission
from msgflux.runtime.service.coalescing import CoalescePolicy, prepare_batch
from msgflux.runtime.service.delivery import (
    DEFAULT_DELIVERY_POLICY,
    DeliveryInfo,
    DeliveryPolicy,
    ThreadDelivery,
    validate_delivery_limit,
)
from msgflux.runtime.service.records import (
    AdmissionReceipt,
    AdmissionRecord,
    AdmissionStatus,
    ServiceBusyError,
    ServiceConflictError,
    ServiceThread,
)
from msgflux.runtime.workspace.policy import WorkspacePolicy
from msgflux.utils.time import utc_now_isoformat
from msgflux.utils.validation import validate_model_path

_PROMPT_CHUNK_CHARS = 32 * 1024
# Keep large immutable inputs off pages rewritten by claim and finish.
_INLINE_PROMPT_CHARS = 32 * 1024
_INSERT_PROMPT = """INSERT INTO service_admission_prompts (run_id, prompt)
    SELECT ?, ? WHERE ?1 IS NOT NULL"""
_INSERT_ADMISSION = """INSERT INTO service_admissions
    (thread_id, request_id, run_id, namespace, prompt,
     fingerprint, status, account_name, reasoning_effort, separate_prompt)
    SELECT ?, ?, ?, ?, ?, ?, 'accepted', ?, ?, ? WHERE ?1 IS NOT NULL"""


def _admission_fingerprint(namespace: str, prompt: str) -> str:
    """Hash the original JSON pair without encoding a large prompt all at once."""
    if len(prompt) <= _PROMPT_CHUNK_CHARS:
        return hashlib.sha256(msgspec.json.encode([namespace, prompt])).hexdigest()

    digest = hashlib.sha256(b"[")
    digest.update(msgspec.json.encode(namespace))
    digest.update(b',"')
    for start in range(0, len(prompt), _PROMPT_CHUNK_CHARS):
        chunk = msgspec.json.encode(prompt[start : start + _PROMPT_CHUNK_CHARS])
        # JSON escapes are per character. Only omit each chunk's outer quotes.
        digest.update(memoryview(chunk)[1:-1])
    digest.update(b'"]')
    return digest.hexdigest()


def validate_identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{label}` must be a non-empty string")


def _enable_wal(connection: sqlite3.Connection) -> None:
    deadline = monotonic() + 30
    while True:
        try:
            result = connection.execute("PRAGMA journal_mode=WAL").fetchone()
            if result is None or str(result[0]).lower() != "wal":
                raise sqlite3.OperationalError("SQLite did not enable WAL journal mode")
            return
        except sqlite3.OperationalError as error:
            error_code = getattr(error, "sqlite_errorcode", None)
            primary_code = error_code & 0xFF if isinstance(error_code, int) else None
            if (
                primary_code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                or monotonic() >= deadline
            ):
                raise
            sleep(0.01)


class DeletedThreadError(KeyError):
    """A retired thread ID must never be rebound."""


class SQLiteServiceStore:
    """Persist admissions at an explicit host path, or use ``:memory:``.

    This journal has no model history, credentials, tasks, or permission grants.
    A conditional claim fences journal writes, not arbitrary external effects.
    The host owns and closes the store, independently of AgentService.
    """

    def __init__(self, path: str | Path = ":memory:") -> None:  # noqa: C901
        self._lock = RLock()
        self._path = None if str(path) == ":memory:" else Path(path).resolve()
        prepare_sqlite_file(path)
        self._connection = sqlite3.connect(str(path), check_same_thread=False)
        try:
            self._connection.execute("PRAGMA busy_timeout=30000")
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA foreign_keys=ON")
            # Serialize schema inspection and migration across independent processes.
            # SQLite DDL is transactional, so a second opener sees either the old
            # schema or the fully migrated one.
            with self._lock:
                self._connection.execute("BEGIN IMMEDIATE")
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_owner_leases (
                    owner_id TEXT PRIMARY KEY, path TEXT NOT NULL,
                    device INTEGER NOT NULL, inode INTEGER NOT NULL
                    )"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_threads (
                    thread_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, cwd TEXT
                    )"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_deliveries (
                    delivery_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES service_threads(thread_id),
                    source TEXT NOT NULL, dedupe_key TEXT NOT NULL,
                    content TEXT NOT NULL, payload BLOB, available_at REAL NOT NULL,
                    expires_at REAL, next_attempt REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(thread_id, source, dedupe_key))"""
                )
                self._upgrade_deliveries()
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_event_members (
                    thread_id TEXT NOT NULL, subscription_id TEXT NOT NULL,
                    dedupe_key TEXT NOT NULL, accepted_at REAL NOT NULL,
                    body BLOB, ordinal INTEGER,
                    delivery_id TEXT NOT NULL
                        REFERENCES service_deliveries(delivery_id) ON DELETE CASCADE,
                    PRIMARY KEY(thread_id,dedupe_key))"""
                )
                member_fields = {
                    row["name"]
                    for row in self._connection.execute(
                        "PRAGMA table_info(service_event_members)"
                    )
                }
                if "body" not in member_fields:
                    self._connection.execute(
                        "ALTER TABLE service_event_members ADD COLUMN body BLOB"
                    )
                if "ordinal" not in member_fields:
                    self._connection.execute(
                        "ALTER TABLE service_event_members ADD COLUMN ordinal INTEGER"
                    )
                    self._connection.execute(
                        "DROP INDEX IF EXISTS service_member_delivery"
                    )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_member_window
                    ON service_event_members(thread_id,subscription_id)"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_member_delivery
                    ON service_event_members(delivery_id,ordinal)"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_member_accepted
                    ON service_event_members(thread_id,accepted_at)"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_delivery_due
                    ON service_deliveries(next_attempt)
                    WHERE status IN ('pending','dispatching')"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_delivery_deadline
                    ON service_deliveries(CASE WHEN status='dispatching'
                        THEN next_attempt ELSE max(next_attempt,expires_at) END)
                    WHERE status='dispatching'
                    OR (status='pending' AND expires_at IS NOT NULL)"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_subscriptions (
                    subscription_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES service_threads(thread_id)
                        ON DELETE CASCADE,
                    config BLOB NOT NULL, cursor TEXT, last_sent REAL
                    )"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_subscription_thread
                    ON service_subscriptions(thread_id)"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_agent_subscriptions (
                    subscription_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL,
                    config BLOB NOT NULL, cursor TEXT, last_sent REAL
                    )"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_agent_routes (
                    agent_id TEXT NOT NULL, route TEXT NOT NULL,
                    thread_id TEXT UNIQUE NOT NULL
                        REFERENCES service_threads(thread_id),
                    PRIMARY KEY (agent_id, route))"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_delivery_thread_time
                    ON service_deliveries(thread_id, available_at)"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_delivery_thread_open
                    ON service_deliveries(thread_id)
                    WHERE status IN ('pending','dispatching')"""
                )
                columns = {
                    row["name"]
                    for row in self._connection.execute(
                        "PRAGMA table_info(service_threads)"
                    )
                }
                if "cwd" not in columns:
                    self._connection.execute(
                        "ALTER TABLE service_threads ADD COLUMN cwd TEXT"
                    )
                if "interactive" not in columns:
                    self._connection.execute(
                        "ALTER TABLE service_threads ADD COLUMN "
                        "interactive INTEGER NOT NULL DEFAULT 1"
                    )
                if "reasoning_effort" not in columns:
                    self._connection.execute(
                        "ALTER TABLE service_threads ADD COLUMN reasoning_effort TEXT"
                    )
                if "account_name" not in columns:
                    self._connection.execute(
                        "ALTER TABLE service_threads ADD COLUMN account_name TEXT"
                    )
                if "model" not in columns:
                    self._connection.execute(
                        "ALTER TABLE service_threads ADD COLUMN model TEXT"
                    )
                if "deleted_at" not in columns:
                    self._connection.execute(
                        "ALTER TABLE service_threads ADD COLUMN deleted_at TEXT"
                    )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_admissions (
                    thread_id TEXT NOT NULL REFERENCES service_threads(thread_id),
                    request_id TEXT NOT NULL, run_id TEXT NOT NULL UNIQUE,
                    namespace TEXT NOT NULL, prompt TEXT NOT NULL,
                    fingerprint TEXT NOT NULL,
                    status TEXT NOT NULL, owner_id TEXT, error TEXT,
                    revision INTEGER NOT NULL DEFAULT 0,
                    account_name TEXT,
                    PRIMARY KEY (thread_id, request_id)
                    )"""
                )
                admission_columns = {
                    row["name"]
                    for row in self._connection.execute(
                        "PRAGMA table_info(service_admissions)"
                    )
                }
                if "reasoning_effort" not in admission_columns:
                    self._connection.execute(
                        "ALTER TABLE service_admissions "
                        "ADD COLUMN reasoning_effort TEXT"
                    )
                if "account_name" not in admission_columns:
                    self._connection.execute(
                        "ALTER TABLE service_admissions ADD COLUMN account_name TEXT"
                    )
                if "separate_prompt" not in admission_columns:
                    self._connection.execute(
                        "ALTER TABLE service_admissions "
                        "ADD COLUMN separate_prompt INTEGER NOT NULL DEFAULT 0"
                    )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_admission_prompts (
                    run_id TEXT PRIMARY KEY REFERENCES service_admissions(run_id)
                        ON DELETE CASCADE,
                    prompt TEXT NOT NULL
                    ) WITHOUT ROWID"""
                )
                self._connection.execute(
                    """CREATE UNIQUE INDEX IF NOT EXISTS service_active_thread
                    ON service_admissions(thread_id)
                    WHERE status IN ('accepted', 'running', 'paused')"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_workspace_policies (
                    thread_id TEXT PRIMARY KEY
                        REFERENCES service_threads(thread_id) ON DELETE CASCADE,
                    permissions TEXT NOT NULL,
                    resources TEXT NOT NULL,
                    approval_policy TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK (revision > 0),
                    updated_at TEXT NOT NULL
                    )"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_workspace_policy_history (
                    thread_id TEXT NOT NULL
                        REFERENCES service_threads(thread_id) ON DELETE CASCADE,
                    permissions TEXT NOT NULL,
                    resources TEXT NOT NULL,
                    approval_policy TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK (revision > 0),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (thread_id, revision)
                    )"""
                )
                self._connection.execute(
                    """CREATE TRIGGER IF NOT EXISTS
                    immutable_workspace_policy_history_update
                    BEFORE UPDATE ON service_workspace_policy_history
                    BEGIN
                        SELECT RAISE(ABORT, 'workspace policy history is append-only');
                    END"""
                )
                self._connection.execute(
                    """CREATE TRIGGER IF NOT EXISTS
                    immutable_workspace_policy_history_delete
                    BEFORE DELETE ON service_workspace_policy_history
                    BEGIN
                        SELECT RAISE(ABORT, 'workspace policy history is append-only');
                    END"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_mcp_servers (
                        name TEXT PRIMARY KEY, config BLOB NOT NULL
                    )"""
                )
                self._connection.execute(
                    """CREATE TABLE IF NOT EXISTS service_mcp_catalogs (
                        name TEXT NOT NULL REFERENCES service_mcp_servers(name)
                            ON DELETE CASCADE,
                        cache_key BLOB NOT NULL, expires_at REAL NOT NULL,
                        tools BLOB NOT NULL, PRIMARY KEY(name, cache_key)
                    )"""
                )
                self._connection.execute(
                    """CREATE INDEX IF NOT EXISTS service_mcp_catalog_expiry
                    ON service_mcp_catalogs(expires_at)"""
                )
                self._connection.commit()
                if str(path) != ":memory:":
                    _enable_wal(self._connection)
        except BaseException:
            try:
                self._connection.rollback()
            except sqlite3.Error:
                pass
            finally:
                self._connection.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _mcp_servers(self) -> list[dict]:
        with self._lock:
            return [
                msgspec.json.decode(row[0], type=dict)
                for row in self._connection.execute(
                    "SELECT config FROM service_mcp_servers ORDER BY name"
                )
            ]

    def _mcp_catalog(self, name: str, key: bytes, now: float) -> bytes | None:
        with self._lock:
            row = self._connection.execute(
                """SELECT tools FROM service_mcp_catalogs
                WHERE name=? AND cache_key=? AND expires_at>?""",
                (name, key, now),
            ).fetchone()
        return row[0] if row is not None else None

    def _save_mcp_catalog(
        self, name: str, key: bytes, tools: bytes, now: float, ttl: float
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM service_mcp_catalogs WHERE expires_at<=?", (now,)
            )
            self._connection.execute(
                """INSERT OR REPLACE INTO service_mcp_catalogs
                (name, cache_key, expires_at, tools) VALUES (?, ?, ?, ?)""",
                (name, key, now + ttl, tools),
            )

    def _add_mcp_server(self, config: dict) -> None:
        data = msgspec.json.encode(config)
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO service_mcp_servers (name, config) VALUES (?, ?)",
                (config["name"], data),
            )

    def _remove_mcp_server(self, name: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM service_mcp_servers WHERE name = ?", (name,)
            )

    def bind_thread(self, thread: ServiceThread) -> ServiceThread:
        try:
            thread = msgspec.convert(thread, type=ServiceThread, strict=True)
        except (msgspec.ValidationError, TypeError) as error:
            raise ValueError(f"Invalid service thread: {error}") from error
        validate_identifier(thread.thread_id, "thread_id")
        validate_identifier(thread.agent_id, "agent_id")
        if type(thread.interactive) is not bool:
            raise ValueError("interactive must be a boolean")
        if thread.model is not None:
            validate_model_path(thread.model)
        if thread.cwd is not None:
            validate_identifier(thread.cwd, "cwd")
            if not Path(thread.cwd).is_absolute():
                raise ValueError("`cwd` must be an absolute path")
        with self._lock, self._connection:
            self._bind_thread_locked(thread)
        return thread

    def _bind_thread_locked(self, thread):
        self._connection.execute(
            """INSERT OR IGNORE INTO service_threads
            (thread_id, agent_id, cwd, interactive, model, account_name)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (
                thread.thread_id,
                thread.agent_id,
                thread.cwd,
                int(thread.interactive),
                thread.model,
                thread.account_name,
            ),
        )
        existing = self.thread(thread.thread_id)
        if existing != thread:
            raise ServiceConflictError("The thread binding conflicts with stored state")

    def _agent_busy(self, agent_id: str, now: float) -> bool:
        """Bound input before creating routes. Counts survive service restarts."""
        with self._lock:
            return self._connection.execute(
                """SELECT EXISTS(
                SELECT 1 FROM service_agent_routes r
                JOIN service_deliveries d ON d.thread_id=r.thread_id
                WHERE r.agent_id=? AND d.status IN ('pending','dispatching')
                LIMIT 1 OFFSET 31) OR EXISTS(
                SELECT 1 FROM service_agent_routes r
                JOIN service_deliveries d ON d.thread_id=r.thread_id
                WHERE r.agent_id=? AND d.available_at>=?
                AND substr(d.source,-6)='_event' AND NOT EXISTS(
                    SELECT 1 FROM service_event_members m
                    WHERE m.delivery_id=d.delivery_id)
                UNION ALL
                SELECT 1 FROM service_agent_routes r
                JOIN service_event_members m ON m.thread_id=r.thread_id
                WHERE r.agent_id=? AND m.accepted_at>=?
                LIMIT 1 OFFSET 59)""",
                (agent_id, agent_id, now - 60, agent_id, now - 60),
            ).fetchone()[0]

    def _agent_route_threads(self, agent_id):
        with self._lock:
            return {
                row[0]
                for row in self._connection.execute(
                    "SELECT thread_id FROM service_agent_routes WHERE agent_id=?",
                    (agent_id,),
                )
            }

    def _agent_route(self, agent_id, route, account_name):
        """Resolve an existing binding without taking the SQLite writer lock."""
        with self._lock:
            row = self._connection.execute(
                """SELECT r.thread_id, t.account_name, t.deleted_at
                FROM service_agent_routes r
                JOIN service_threads t ON t.thread_id=r.thread_id
                WHERE r.agent_id=? AND r.route=?""",
                (agent_id, route),
            ).fetchone()
            if row is None:
                return None
            self._require_live_thread(row, row["thread_id"])
            if row["account_name"] != account_name:
                raise ServiceConflictError("Account changed for the agent route")
            return row["thread_id"]

    def _route_agent(self, route: str, candidate: ServiceThread) -> str | None:
        """Allocate one lazy binding per routing identity in the same transaction."""
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            # Another connection could have created this route since lookup.
            existing = self._agent_route(
                candidate.agent_id, route, candidate.account_name
            )
            if existing is not None:
                return existing
            if self._connection.execute(
                "SELECT 1 FROM service_agent_routes WHERE agent_id=? "
                "LIMIT 1 OFFSET 255",
                (candidate.agent_id,),
            ).fetchone():
                return None
            self._bind_thread_locked(candidate)
            self._connection.execute(
                "INSERT INTO service_agent_routes VALUES (?,?,?)",
                (candidate.agent_id, route, candidate.thread_id),
            )
            return candidate.thread_id

    def delete_thread(self, thread_id: str) -> None:
        """Retire a thread ID without removing its retained execution state."""
        validate_identifier(thread_id, "thread_id")
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            row = self._connection.execute(
                "SELECT deleted_at FROM service_threads WHERE thread_id=?", (thread_id,)
            ).fetchone()
            if row is None:
                raise KeyError(thread_id)
            if row["deleted_at"] is not None:
                return
            unfinished = self._connection.execute(
                """SELECT 1 FROM service_admissions WHERE thread_id=?
                AND status IN ('accepted', 'running', 'paused') LIMIT 1""",
                (thread_id,),
            ).fetchone()
            if unfinished is not None:
                raise ServiceBusyError(
                    "Settle the active or paused run before deleting its thread"
                )
            self._connection.execute(
                "UPDATE service_threads SET deleted_at=? WHERE thread_id=?",
                (utc_now_isoformat(), thread_id),
            )
            self._connection.execute(
                "DELETE FROM service_agent_routes WHERE thread_id=?", (thread_id,)
            )
            self._connection.execute(
                "DELETE FROM service_subscriptions WHERE thread_id=?", (thread_id,)
            )

            self._connection.execute(
                "DELETE FROM service_deliveries WHERE thread_id=?", (thread_id,)
            )

    @staticmethod
    def _subscription_table(*, agent: bool):
        if agent:
            return "service_agent_subscriptions", "agent_id"
        return "service_subscriptions", "thread_id"

    def _subscriptions(self, thread_id=None, *, agent=False):
        table, owner = self._subscription_table(agent=agent)
        query = f"SELECT * FROM {table}"  # noqa: S608
        with self._lock:
            if thread_id is None:
                return self._connection.execute(query).fetchall()
            return self._connection.execute(
                query + f" WHERE {owner}=?", (thread_id,)
            ).fetchall()

    def _reconcile_subscriptions(self, desired):
        """Preserve cursor and last_sent when a manifest rule is unchanged."""
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            present = {
                row[0]
                for row in self._connection.execute(
                    "SELECT subscription_id FROM service_agent_subscriptions "
                    "WHERE subscription_id LIKE 'manifest-%'"
                )
            }
            self._connection.executemany(
                "DELETE FROM service_agent_subscriptions WHERE subscription_id=?",
                [(key,) for key in present - desired.keys()],
            )
            self._connection.executemany(
                "INSERT INTO service_agent_subscriptions "
                "(subscription_id, agent_id, config) VALUES (?, ?, ?)",
                [(key, *desired[key]) for key in desired.keys() - present],
            )

    def _add_subscription(self, thread_id, subscription_id, config, *, agent=False):
        table, owner = self._subscription_table(agent=agent)
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            if not agent:
                self.thread(thread_id)
            self._connection.execute(
                f"INSERT INTO {table} ({owner}, subscription_id, config) "  # noqa: S608
                "VALUES (?, ?, ?)",
                (thread_id, subscription_id, config),
            )

    def _remove_subscription(self, thread_id, subscription_id, *, agent=False):
        table, owner = self._subscription_table(agent=agent)
        with self._lock, self._connection:
            return self._connection.execute(
                f"DELETE FROM {table} WHERE {owner}=? AND subscription_id=?",  # noqa: S608
                (thread_id, subscription_id),
            ).rowcount

    def _advance_subscriptions(self, updates):
        """Commit one bounded group and report which subscriptions still exist."""
        results = []
        with self._lock, self._connection:
            for subscription_id, cursor, last_sent, agent in updates:
                table, _ = self._subscription_table(agent=agent)
                row = self._connection.execute(
                    f"UPDATE {table} SET cursor=?, last_sent=? WHERE subscription_id=?",  # noqa: S608
                    (cursor, last_sent, subscription_id),
                )
                results.append(bool(row.rowcount))
        return results

    def _upgrade_deliveries(self):
        fields = {
            row["name"]
            for row in self._connection.execute("PRAGMA table_info(service_deliveries)")
        }
        if "merge_bytes" not in fields:
            self._connection.execute(
                "ALTER TABLE service_deliveries ADD COLUMN merge_bytes INTEGER"
            )
        if "retry_base" not in fields:
            self._connection.execute(
                "ALTER TABLE service_deliveries ADD COLUMN retry_base "
                "INTEGER NOT NULL DEFAULT 0"
            )
            self._connection.execute(
                "ALTER TABLE service_deliveries ADD COLUMN last_error TEXT"
            )
            self._connection.execute(
                "ALTER TABLE service_deliveries ADD COLUMN run_id TEXT"
            )
            self._connection.execute(
                "ALTER TABLE service_deliveries ADD COLUMN updated_at REAL"
            )
            self._connection.execute(
                "UPDATE service_deliveries SET updated_at=available_at"
            )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS service_delivery_recent "
            "ON service_deliveries(updated_at DESC,delivery_id)"
        )
        self._connection.execute(
            "CREATE INDEX IF NOT EXISTS service_delivery_failed "
            "ON service_deliveries(updated_at DESC,delivery_id) "
            "WHERE status='dead_letter'"
        )

    def _delivery(self, row):
        payload = msgspec.json.decode(row["payload"]) if row["payload"] else None
        if row["merge_bytes"] is not None:
            members = self._connection.execute(
                """SELECT body FROM service_event_members
                WHERE delivery_id=? AND body IS NOT NULL ORDER BY ordinal""",
                (row["delivery_id"],),
            )
            payload["events"].extend(msgspec.json.decode(m[0]) for m in members)
            if len(payload["events"]) != payload["event_count"]:
                raise ValueError("Incomplete event window")
        return ThreadDelivery(
            delivery_id=row["delivery_id"],
            thread_id=row["thread_id"],
            source=row["source"],
            content=row["content"],
            available_at=row["available_at"],
            status=row["status"],
            expires_at=row["expires_at"],
            attempts=row["attempts"],
            retry_base=row["retry_base"],
            payload=payload,
        )

    def enqueue_delivery(
        self, item: ThreadDelivery, key: str, *, coalesce: CoalescePolicy | None = None
    ) -> ThreadDelivery:
        if coalesce is not None:
            return self._enqueue_batch(item, key, coalesce, materialize=True)
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            self.thread(item.thread_id)
            self._insert_delivery(item, key)
            return self._delivery(
                self._connection.execute(
                    """SELECT * FROM service_deliveries
                WHERE thread_id=? AND source=? AND dedupe_key=?""",
                    (item.thread_id, item.source, key),
                ).fetchone()
            )

    def _insert_delivery(self, item, key, merge_bytes=None):
        payload = (
            msgspec.json.encode(item.payload) if item.payload is not None else None
        )
        self._connection.execute(
            """INSERT INTO service_deliveries
                (delivery_id, thread_id, source, dedupe_key, content, payload,
                available_at, expires_at, next_attempt, updated_at, merge_bytes)
                VALUES(?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(thread_id, source, dedupe_key) DO NOTHING""",
            (
                item.delivery_id,
                item.thread_id,
                item.source,
                key,
                item.content,
                payload,
                item.available_at,
                item.expires_at,
                item.available_at,
                time(),
                merge_bytes,
            ),
        )

    def _enqueue_batch(self, item, key, policy, *, materialize=False):
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            self.thread(item.thread_id)
            delivery_id = self._append_member(item, key, policy)
            if not materialize:
                return delivery_id
            return self._delivery(
                self._connection.execute(
                    "SELECT * FROM service_deliveries WHERE delivery_id=?",
                    (delivery_id,),
                ).fetchone()
            )

    def _append_members(self, updates):
        """Commit concurrent listeners together while isolating bad inputs."""
        results = []
        with self._lock, self._connection as db:
            db.execute("BEGIN IMMEDIATE")
            for item, key, policy in updates:
                db.execute("SAVEPOINT member")
                try:
                    self.thread(item.thread_id)
                    result = self._append_member(item, key, policy)
                except (KeyError, ValueError, TypeError, sqlite3.IntegrityError) as exc:
                    db.execute("ROLLBACK TO member")
                    result = exc
                db.execute("RELEASE member")
                results.append(result)
        return results

    def _append_member(self, item, key, policy):
        db = self._connection
        existing = db.execute(
            """SELECT delivery_id FROM service_event_members
            WHERE thread_id=? AND dedupe_key=?""",
            (item.thread_id, key),
        ).fetchone()
        if existing:
            return existing["delivery_id"]
        batch, body, merge_bytes = prepare_batch(db, item, policy)
        if batch.delivery_id == item.delivery_id:
            self._insert_delivery(batch, key, merge_bytes)
        else:
            db.execute(
                """UPDATE service_deliveries SET payload=?, available_at=?,
                next_attempt=?, expires_at=?, updated_at=?, merge_bytes=?
                WHERE delivery_id=?""",
                (
                    msgspec.json.encode(batch.payload),
                    batch.available_at,
                    batch.available_at,
                    batch.expires_at,
                    time(),
                    merge_bytes,
                    batch.delivery_id,
                ),
            )
        db.execute(
            """INSERT INTO service_event_members
            (thread_id,subscription_id,dedupe_key,delivery_id,accepted_at,body,ordinal)
            VALUES(?,?,?,?,?,?,?)""",
            (
                item.thread_id,
                item.payload["subscription_id"],
                key,
                batch.delivery_id,
                item.available_at,
                body,
                batch.payload["event_count"] if body is not None else None,
            ),
        )
        return batch.delivery_id

    def list_deliveries(
        self,
        *,
        failed: bool = False,
        limit: int = 50,
        agent_id: str | None = None,
        delivery_id: str | None = None,
    ) -> tuple[DeliveryInfo, ...]:
        validate_delivery_limit(limit)
        if type(failed) is not bool:
            raise TypeError("failed must be a boolean")
        query = """SELECT d.delivery_id,d.thread_id,t.agent_id,d.source,d.status,
            d.attempts,d.available_at,d.expires_at,
            CASE WHEN d.status='pending' THEN d.next_attempt END AS next_attempt,
            d.last_error,d.run_id,d.updated_at
            FROM service_deliveries d JOIN service_threads t USING(thread_id)
            WHERE t.deleted_at IS NULL"""
        params = []
        if failed:
            query += " AND d.status='dead_letter'"
        if agent_id is not None:
            query += " AND t.agent_id=?"
            params.append(agent_id)
        if delivery_id is not None:
            query += " AND d.delivery_id=?"
            params.append(delivery_id)
        query += " ORDER BY d.updated_at DESC,d.delivery_id LIMIT ?"
        with self._lock:
            return tuple(
                DeliveryInfo(**row)
                for row in self._connection.execute(query, (*params, limit))
            )

    def inspect_delivery(self, delivery_id: str) -> DeliveryInfo:
        validate_identifier(delivery_id, "delivery_id")
        rows = self.list_deliveries(delivery_id=delivery_id, limit=1)
        if not rows:
            raise KeyError(delivery_id)
        return rows[0]

    def retry_delivery(self, delivery_id: str) -> DeliveryInfo:
        """Keep the dedupe identity and total attempt counter across manual replays."""
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            item = self.inspect_delivery(delivery_id)
            if item.status != "dead_letter":
                raise ServiceConflictError("Only dead letters can be retried")
            now = time()
            if item.expires_at is not None and item.expires_at <= now:
                raise ServiceConflictError("Expired deliveries cannot be retried")
            if self._has_admission(item.thread_id, delivery_id):
                raise ServiceConflictError("Delivery was already admitted")
            self._connection.execute(
                """UPDATE service_deliveries SET status='pending',next_attempt=?,
                updated_at=?,retry_base=attempts,last_error=NULL WHERE delivery_id=?""",
                (now, now, delivery_id),
            )
            return self.inspect_delivery(delivery_id)

    def _delivery_counts(self):
        with self._lock:
            return {
                row[0]: tuple(row[1:])
                for row in self._connection.execute(
                    """SELECT t.agent_id, SUM(d.status IN ('pending','dispatching')),
                SUM(d.status='dead_letter'),MAX(d.updated_at)
                FROM service_deliveries d JOIN service_threads t USING(thread_id)
                WHERE t.deleted_at IS NULL GROUP BY t.agent_id"""
                )
            }

    def _listener_counts(self, retrying):
        counts = {}
        with self._lock:
            for agent_id, sid in self._connection.execute(
                """SELECT agent_id,subscription_id FROM service_agent_subscriptions
                UNION ALL SELECT t.agent_id,s.subscription_id
                FROM service_subscriptions s JOIN service_threads t USING(thread_id)
                WHERE t.deleted_at IS NULL"""
            ):
                total, errors = counts.get(agent_id, (0, 0))
                counts[agent_id] = (total + 1, errors + (sid in retrying))
        return counts

    def list_schedules(self, thread_id: str) -> tuple[ThreadDelivery, ...]:
        with self._lock:
            self.thread(thread_id)
            return tuple(
                self._delivery(row)
                for row in self._connection.execute(
                    """SELECT * FROM service_deliveries
                WHERE thread_id=? AND source='schedule'
                AND status IN ('pending','dispatching')
                ORDER BY available_at,delivery_id""",
                    (thread_id,),
                )
            )

    def cancel_schedule(self, thread_id: str, delivery_id: str) -> ThreadDelivery:
        validate_identifier(delivery_id, "delivery_id")
        with self._lock, self._connection:
            self.thread(thread_id)
            row = self._connection.execute(
                """UPDATE service_deliveries SET status='cancelled', updated_at=?
                WHERE thread_id=? AND delivery_id=? AND source='schedule'
                AND status='pending' RETURNING *""",
                (time(), thread_id, delivery_id),
            ).fetchone()
            if row is None:
                raise KeyError(delivery_id)
            return self._delivery(row)

    def _next_delivery(self, active_threads):
        if not active_threads or len(active_threads) > 999:
            # Fall back to ordinary fenced admission for unusually large
            # worker pools beyond SQLite's portable bind parameter budget.
            return self._connection.execute(
                """SELECT delivery_id,thread_id,status,next_attempt AS due
                FROM service_deliveries
                WHERE status IN ('pending','dispatching')
                ORDER BY next_attempt LIMIT 1"""
            ).fetchone()

        # Only a live inbox can accept new work at capacity. Keep abandoned
        # leases and TTL deadlines visible without decoding blocked payloads.
        slots = ",".join("?" for _ in active_threads)
        # Only placeholders enter the SQL. All thread IDs are bound values.
        query = f"""SELECT delivery_id,thread_id,status,next_attempt AS due
                FROM service_deliveries INDEXED BY service_delivery_thread_open
                WHERE status IN ('pending','dispatching') AND thread_id IN ({slots})
                UNION ALL
                SELECT delivery_id,thread_id,status,CASE WHEN status='dispatching'
                    THEN next_attempt ELSE max(next_attempt,expires_at) END AS due
                FROM service_deliveries INDEXED BY service_delivery_deadline
                WHERE status='dispatching'
                    OR (status='pending' AND expires_at IS NOT NULL)
                ORDER BY due LIMIT 1"""  # noqa: S608
        return self._connection.execute(query, active_threads).fetchone()

    def claim_delivery(
        self,
        now: float,
        *,
        policy: DeliveryPolicy = DEFAULT_DELIVERY_POLICY,
        active_threads: tuple[str, ...] = (),
    ) -> tuple[ThreadDelivery | None, float]:
        """Fence concurrent dispatchers; reclaim abandoned attempts after a lease."""
        with self._lock, self._connection:
            row = self._next_delivery(active_threads)
            if row is None:
                return None, 60
            if row["due"] > now:
                return None, min(60, row["due"] - now)
            # Reconcile a crash after prompt commit, even if its lease
            # expired on the final attempt. Avoid materializing the prompt.
            if row["status"] == "dispatching":
                receipt = self._get_receipt(row["thread_id"], row["delivery_id"])
                if receipt:
                    self._connection.execute(
                        """UPDATE service_deliveries SET status='delivered',run_id=?,
                        last_error=NULL,updated_at=? WHERE delivery_id=?
                        AND status='dispatching' AND next_attempt<=?""",
                        (receipt.run_id, now, row["delivery_id"], now),
                    )
                    return None, 0
            row = self._connection.execute(
                """UPDATE service_deliveries SET
                status=CASE WHEN expires_at<=? THEN 'expired'
                  WHEN status='dispatching' AND attempts-retry_base>=?
                  THEN 'dead_letter' ELSE 'dispatching' END,
                last_error=CASE WHEN status='dispatching' THEN 'lease_expired'
                                ELSE last_error END,
                attempts=attempts+CASE WHEN expires_at<=? OR
                  (status='dispatching' AND attempts-retry_base>=?) THEN 0 ELSE 1 END,
                next_attempt=?, updated_at=?
                WHERE delivery_id=? AND status IN ('pending','dispatching')
                AND next_attempt<=? RETURNING *""",
                (
                    now,
                    policy.max_attempts,
                    now,
                    policy.max_attempts,
                    now + 60,
                    now,
                    row["delivery_id"],
                    now,
                ),
            ).fetchone()
            if row is None or row["status"] != "dispatching":
                return None, 0
            return self._delivery(row), 0

    def finish_delivery(
        self,
        item: ThreadDelivery,
        status: str,
        now: float,
        *,
        policy: DeliveryPolicy = DEFAULT_DELIVERY_POLICY,
        last_error: str | None = None,
        run_id: str | None = None,
    ) -> None:
        # Keep attempts monotonic for lease fencing. A capacity deferral
        # consumes no failure budget and must not amplify failure backoff.
        deferred = last_error == "capacity"
        retry = now + (
            policy.initial_delay
            if deferred
            else policy.delay(item.attempts - item.retry_base)
        )
        if item.expires_at is not None:
            retry = min(retry, item.expires_at)
            if status != "delivered" and now >= item.expires_at:
                status = "expired"
        with self._lock, self._connection:
            self._connection.execute(
                """UPDATE service_deliveries SET status=?, next_attempt=?,
                last_error=?,run_id=?,updated_at=?,retry_base=retry_base+?
                WHERE delivery_id=? AND status='dispatching' AND attempts=?""",
                (
                    status,
                    retry,
                    last_error,
                    run_id,
                    now,
                    int(deferred),
                    item.delivery_id,
                    item.attempts,
                ),
            )

    def thread_effort(self, thread_id: str) -> str | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT reasoning_effort, deleted_at FROM service_threads "
                "WHERE thread_id=?",
                (thread_id,),
            ).fetchone()
            self._require_live_thread(row, thread_id)
            return row["reasoning_effort"]

    def set_thread_effort(self, thread_id: str, effort: str) -> None:
        with self._lock, self._connection:
            updated = self._connection.execute(
                "UPDATE service_threads SET reasoning_effort=? WHERE thread_id=? "
                "AND deleted_at IS NULL",
                (effort, thread_id),
            )
            if not updated.rowcount:
                self.thread(thread_id)

    def thread(self, thread_id: str) -> ServiceThread:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM service_threads WHERE thread_id=?",
                (thread_id,),
            ).fetchone()
        self._require_live_thread(row, thread_id)
        return self._thread(row)

    @staticmethod
    def _require_live_thread(row: sqlite3.Row | None, thread_id: str) -> None:
        if row is None:
            raise KeyError(thread_id)
        if row["deleted_at"] is not None:
            raise DeletedThreadError(thread_id)

    @staticmethod
    def _thread(row: sqlite3.Row) -> ServiceThread:
        return ServiceThread(
            row["thread_id"],
            row["agent_id"],
            row["cwd"],
            bool(row["interactive"]),
            row["model"],
            row["account_name"],
        )

    def threads(self) -> tuple[ServiceThread, ...]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM service_threads "
                "WHERE deleted_at IS NULL ORDER BY thread_id"
            ).fetchall()
        return tuple(self._thread(row) for row in rows)

    @staticmethod
    def _policy_values(policy: WorkspacePolicy) -> tuple[str, str, str]:
        policy.permission_set()
        permissions = msgspec.json.encode(policy.permissions).decode("utf-8")
        resources = msgspec.json.encode(
            [
                {"resource": item.resource, "action": item.action}
                for item in policy.resources
            ]
        ).decode("utf-8")
        return permissions, resources, policy.approval_policy

    @staticmethod
    def _workspace_policy(row: sqlite3.Row) -> WorkspacePolicy:
        permissions = msgspec.json.decode(row["permissions"], type=tuple[str, ...])
        resource_values = msgspec.json.decode(
            row["resources"], type=list[dict[str, str]]
        )
        resources = tuple(ResourcePermission(**item) for item in resource_values)
        return WorkspacePolicy(
            thread_id=row["thread_id"],
            permissions=permissions,
            resources=resources,
            approval_policy=row["approval_policy"],
            revision=row["revision"],
            updated_at=row["updated_at"],
        )

    def workspace_policy(self, thread_id: str) -> WorkspacePolicy | None:
        """Read the current policy for a known thread without creating a row."""
        return self._workspace_policy_after(thread_id, -1)

    def _workspace_policy_after(
        self, thread_id: str, revision: int
    ) -> WorkspacePolicy | None:
        """Keep the thread visible even when the policy revision is unchanged."""
        validate_identifier(thread_id, "thread_id")
        with self._lock:
            row = self._connection.execute(
                """SELECT t.deleted_at, p.*
                FROM service_threads AS t
                LEFT JOIN service_workspace_policies AS p
                  ON p.thread_id=t.thread_id AND p.revision>?
                WHERE t.thread_id=?""",
                (revision, thread_id),
            ).fetchone()
        self._require_live_thread(row, thread_id)
        return self._workspace_policy(row) if row["thread_id"] is not None else None

    def update_workspace_policy(
        self,
        policy: WorkspacePolicy,
        *,
        expected_revision: int | None = None,
    ) -> WorkspacePolicy:
        """Persist a policy revision and its audit row using one SQLite CAS."""
        if not isinstance(policy, WorkspacePolicy):
            raise TypeError("policy must be a WorkspacePolicy")
        validate_identifier(policy.thread_id, "thread_id")
        if expected_revision is not None and (
            type(expected_revision) is not int or expected_revision < 0
        ):
            raise ValueError("expected_revision must be a non-negative integer or None")
        values = self._policy_values(policy)
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            self.thread(policy.thread_id)
            return self._write_policy_locked(policy, values, expected_revision)

    def _write_policy_locked(
        self,
        policy: WorkspacePolicy,
        encoded: tuple[str, str, str],
        expected_revision: int | None,
    ) -> WorkspacePolicy:
        """Write the policy and its audit row in the caller's transaction."""
        permissions, resources, approval_policy = encoded
        current = self._connection.execute(
            "SELECT revision FROM service_workspace_policies WHERE thread_id=?",
            (policy.thread_id,),
        ).fetchone()
        current_revision = current["revision"] if current is not None else 0
        if expected_revision is not None and expected_revision != current_revision:
            raise ServiceConflictError("Workspace policy changed")
        revision = current_revision + 1
        updated_at = utc_now_isoformat()
        values = (
            permissions,
            resources,
            approval_policy,
            revision,
            updated_at,
            policy.thread_id,
        )
        self._connection.execute(
            """INSERT INTO service_workspace_policies
            (permissions, resources, approval_policy, revision, updated_at,
             thread_id)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                permissions=excluded.permissions,
                resources=excluded.resources,
                approval_policy=excluded.approval_policy,
                revision=excluded.revision,
                updated_at=excluded.updated_at""",
            values,
        )
        self._connection.execute(
            """INSERT INTO service_workspace_policy_history
            (thread_id, permissions, resources, approval_policy, revision,
             updated_at)
            VALUES (?, ?, ?, ?, ?, ?)""",
            (
                policy.thread_id,
                permissions,
                resources,
                approval_policy,
                revision,
                updated_at,
            ),
        )
        return self._workspace_policy(
            self._connection.execute(
                "SELECT * FROM service_workspace_policies WHERE thread_id=?",
                (policy.thread_id,),
            ).fetchone()
        )

    def workspace_policy_history(self, thread_id: str) -> tuple[WorkspacePolicy, ...]:
        """Return every recorded policy revision in revision order."""
        validate_identifier(thread_id, "thread_id")
        self.thread(thread_id)
        with self._lock:
            rows = self._connection.execute(
                """SELECT * FROM service_workspace_policy_history
                WHERE thread_id=? ORDER BY revision""",
                (thread_id,),
            ).fetchall()
        return tuple(self._workspace_policy(row) for row in rows)

    @staticmethod
    def _receipt(row: sqlite3.Row) -> AdmissionReceipt:
        return AdmissionReceipt(
            row["thread_id"],
            row["request_id"],
            row["run_id"],
            row["status"],
            row["error"],
            revision=row["revision"],
        )

    def _record(self, row: sqlite3.Row) -> AdmissionRecord:
        prompt = row["prompt"]
        if row["separate_prompt"]:
            with self._lock:
                payload = self._connection.execute(
                    "SELECT prompt FROM service_admission_prompts WHERE run_id=?",
                    (row["run_id"],),
                ).fetchone()
            if payload is None:
                raise sqlite3.DatabaseError("Missing admission prompt")
            prompt = payload["prompt"]
        return AdmissionRecord(
            self._receipt(row),
            row["namespace"],
            prompt,
            row["owner_id"],
            row["account_name"],
            row["reasoning_effort"],
        )

    def _admission_row(
        self,
        thread_id: str,
        key: str,
        *,
        by_run: bool = False,
        receipt_only: bool = False,
    ) -> sqlite3.Row | None:
        # Project receipts in SQL so status polling never materializes the prompt.
        select = (
            "SELECT a.thread_id, a.request_id, a.run_id, a.status, a.error, a.revision "
            if receipt_only
            else "SELECT a.* "
        )
        if by_run:
            validate_identifier(thread_id, "thread_id")
            validate_identifier(key, "run_id")
            self.thread(thread_id)
            query = "FROM service_admissions AS a WHERE a.thread_id=? AND a.run_id=?"
        else:
            query = """FROM service_admissions AS a
                JOIN service_threads AS thread USING (thread_id)
                WHERE a.thread_id=? AND a.request_id=? AND thread.deleted_at IS NULL"""
        with self._lock:
            return self._connection.execute(select + query, (thread_id, key)).fetchone()

    def _has_admission(self, thread_id: str, request_id: str) -> bool:
        # Only a preflight hint for an acquired session. admit() rechecks
        # liveness and input identity in its write transaction.
        with self._lock:
            row = self._connection.execute(
                "SELECT 1 FROM service_admissions WHERE thread_id=? AND request_id=?",
                (thread_id, request_id),
            ).fetchone()
        return row is not None

    def _get_receipt(
        self, thread_id: str, key: str, *, by_run: bool = False
    ) -> AdmissionReceipt | None:
        row = self._admission_row(thread_id, key, by_run=by_run, receipt_only=True)
        return self._receipt(row) if row is not None else None

    def get(self, thread_id: str, request_id: str) -> AdmissionRecord | None:
        row = self._admission_row(thread_id, request_id)
        return self._record(row) if row is not None else None

    def get_for_run(self, thread_id: str, run_id: str) -> AdmissionRecord | None:
        """Find the journal entry for a checkpoint run identity."""
        row = self._admission_row(thread_id, run_id, by_run=True)
        return self._record(row) if row is not None else None

    def latest_admission(self, thread_id: str) -> AdmissionRecord | None:
        """Return the most recently inserted admission, regardless of its status."""
        validate_identifier(thread_id, "thread_id")
        self.thread(thread_id)
        with self._lock:
            # Insertion order survives reopening and is unchanged by duplicate
            # requests, checkpoint updates, or recovery of an older run.
            row = self._connection.execute(
                """SELECT * FROM service_admissions
                WHERE thread_id=? ORDER BY rowid DESC LIMIT 1""",
                (thread_id,),
            ).fetchone()
        return self._record(row) if row is not None else None

    def adopt_checkpoint(
        self,
        thread_id: str,
        run_id: str,
        namespace: str,
        account_name: str | None = None,
    ) -> AdmissionRecord:
        """Journal an existing checkpoint identity without scheduling work.

        The reserved owner marks the row as belonging to an older, untracked
        worker. A trusted service must establish quiescence before preparing it
        for resume.
        """
        validate_identifier(thread_id, "thread_id")
        validate_identifier(run_id, "run_id")
        validate_identifier(namespace, "namespace")
        request_id = f"checkpoint:{run_id}"
        fingerprint = _admission_fingerprint(namespace, "")
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            self.thread(thread_id)
            existing_run = self._connection.execute(
                "SELECT * FROM service_admissions WHERE thread_id=? AND run_id=?",
                (thread_id, run_id),
            ).fetchone()
            if existing_run is not None:
                existing = self._record(existing_run)
                if existing.namespace != namespace:
                    raise ServiceConflictError(
                        "The checkpoint run belongs to another namespace"
                    )
                return existing

            existing_request = self._connection.execute(
                "SELECT * FROM service_admissions WHERE thread_id=? AND request_id=?",
                (thread_id, request_id),
            ).fetchone()
            if existing_request is not None:
                raise ServiceConflictError(
                    "The reserved checkpoint request_id identifies another run"
                )

            active = self._connection.execute(
                """SELECT 1 FROM service_admissions WHERE thread_id=?
                AND status IN ('accepted', 'running', 'paused') LIMIT 1""",
                (thread_id,),
            ).fetchone()
            if active is not None:
                raise ServiceBusyError("The thread has unfinished admitted work")

            try:
                self._connection.execute(
                    """INSERT INTO service_admissions
                    (thread_id, request_id, run_id, namespace, prompt,
                     fingerprint, status, owner_id, revision, account_name)
                    VALUES (?, ?, ?, ?, '', ?, 'running', 'checkpoint', 1, ?)""",
                    (
                        thread_id,
                        request_id,
                        run_id,
                        namespace,
                        fingerprint,
                        account_name,
                    ),
                )
            except sqlite3.IntegrityError as error:
                active = self._connection.execute(
                    """SELECT 1 FROM service_admissions WHERE thread_id=?
                    AND status IN ('accepted', 'running', 'paused') LIMIT 1""",
                    (thread_id,),
                ).fetchone()
                if active is not None:
                    raise ServiceBusyError(
                        "The thread has unfinished admitted work"
                    ) from error
                raise ServiceConflictError(
                    "The checkpoint identity conflicts with an existing admission"
                ) from error
            row = self._connection.execute(
                "SELECT * FROM service_admissions WHERE thread_id=? AND run_id=?",
                (thread_id, run_id),
            ).fetchone()
            return self._record(row)

    def admit(
        self,
        thread_id: str,
        request_id: str,
        prompt: str,
        namespace: str,
        account_name: str | None = None,
        *,
        run_id: str | None = None,
        check_account: bool = True,
    ) -> AdmissionRecord:
        record, _ = self._admit(
            thread_id,
            request_id,
            prompt,
            namespace,
            account_name,
            run_id=run_id,
            check_account=check_account,
            initial_policy=None,
        )
        return record

    def _run_id_exists(self, run_id: str) -> bool:
        return (
            self._connection.execute(
                "SELECT 1 FROM service_admissions WHERE run_id=?",
                (run_id,),
            ).fetchone()
            is not None
        )

    def _admission_run_id(self, run_id: str | None) -> str:
        if run_id is None:
            return new_run_id()
        if self._run_id_exists(run_id):
            raise ServiceConflictError("run_id identifies another admission")
        return run_id

    def _validate_duplicate_admission(
        self,
        existing: AdmissionRecord,
        namespace: str,
        prompt: str,
        account_name: str | None,
        *,
        check_account: bool,
        run_id: str | None,
    ) -> None:
        if (existing.namespace, existing.prompt) != (namespace, prompt):
            raise ServiceConflictError("request_id identifies another input")
        if check_account and existing.account_name != account_name:
            raise ServiceConflictError("request_id identifies another account")
        if run_id is not None and existing.receipt.run_id != run_id:
            raise ServiceConflictError("request_id identifies another run")

    def _admission_conflict(self, thread_id: str, run_id: str):
        if self._run_id_exists(run_id):
            return ServiceConflictError("run_id identifies another admission")
        active = self._connection.execute(
            """SELECT 1 FROM service_admissions WHERE thread_id=?
            AND status IN ('accepted', 'running', 'paused')""",
            (thread_id,),
        ).fetchone()
        if active is not None:
            return ServiceBusyError("The thread has unfinished admitted work")
        return None

    def _admit(
        self,
        thread_id: str,
        request_id: str,
        prompt: str,
        namespace: str,
        account_name: str | None,
        *,
        run_id: str | None = None,
        check_account: bool,
        initial_policy: WorkspacePolicy | None,
    ) -> tuple[AdmissionRecord, WorkspacePolicy | None]:
        validate_identifier(thread_id, "thread_id")
        validate_identifier(request_id, "request_id")
        validate_identifier(namespace, "namespace")
        if run_id is not None:
            validate_identifier(run_id, "run_id")
        try:
            prompt = msgspec.convert(prompt, type=str, strict=True)
        except (msgspec.ValidationError, TypeError) as error:
            raise ValueError("`prompt` must be a string") from error
        if initial_policy is not None and (
            initial_policy.thread_id != thread_id or initial_policy.revision != 0
        ):
            raise ValueError("Expected an initial policy for the admitted thread")
        encoded = (
            self._policy_values(initial_policy) if initial_policy is not None else None
        )
        fingerprint = _admission_fingerprint(namespace, prompt)
        with self._lock, self._connection:
            # Serialize admission across independent connections as well as callers.
            self._connection.execute("BEGIN IMMEDIATE")
            row = self._connection.execute(
                """SELECT t.deleted_at, t.reasoning_effort AS thread_effort, a.*
                FROM service_threads AS t
                LEFT JOIN service_admissions AS a
                  ON a.thread_id=t.thread_id AND a.request_id=? AND t.deleted_at IS NULL
                WHERE t.thread_id=?""",
                (request_id, thread_id),
            ).fetchone()
            self._require_live_thread(row, thread_id)
            effort = row["thread_effort"]
            saved = None
            if initial_policy is not None and encoded is not None:
                saved = self._write_policy_locked(
                    initial_policy, encoded, expected_revision=0
                )
            if row["request_id"] is not None:
                existing = self._record(row)
                self._validate_duplicate_admission(
                    existing,
                    namespace,
                    prompt,
                    account_name,
                    check_account=check_account,
                    run_id=run_id,
                )
                return existing, saved
            run_id = self._admission_run_id(run_id)
            separate = len(prompt) > _INLINE_PROMPT_CHARS
            params = (
                thread_id,
                request_id,
                run_id,
                namespace,
                "" if separate else prompt,
                fingerprint,
                account_name,
                effort,
                separate,
            )
            self._insert_admission(thread_id, run_id, params)
            if separate:
                inserted = execute_guarded_write(
                    self._connection,
                    _INSERT_PROMPT,
                    (run_id, prompt),
                    payload_chars=len(prompt),
                )
                if inserted != 1:
                    raise sqlite3.IntegrityError("Admission prompt was not inserted")
            record = AdmissionRecord(
                AdmissionReceipt(thread_id, request_id, run_id, "accepted"),
                namespace,
                prompt,
                account_name=account_name,
                reasoning_effort=effort,
            )
            return record, saved

    def _insert_admission(self, thread_id: str, run_id: str, params: tuple) -> None:
        try:
            inserted = self._connection.execute(_INSERT_ADMISSION, params).rowcount
            if inserted != 1:
                raise sqlite3.IntegrityError("Admission was not inserted")
        except sqlite3.IntegrityError as error:
            conflict = self._admission_conflict(thread_id, run_id)
            if conflict is not None:
                raise conflict from error
            raise

    def claim(self, record: AdmissionRecord, owner_id: str) -> bool:
        validate_identifier(owner_id, "owner_id")
        record = msgspec.convert(record, type=AdmissionRecord, strict=True)
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            changed = self._connection.execute(
                """UPDATE service_admissions
                SET status='running', owner_id=?, revision=revision+1
                WHERE thread_id=? AND request_id=? AND run_id=?
                AND status='accepted' AND revision=?""",
                (
                    owner_id,
                    record.receipt.thread_id,
                    record.receipt.request_id,
                    record.receipt.run_id,
                    record.receipt.revision,
                ),
            )
            return changed.rowcount == 1

    def _claim_receipt(
        self, record: AdmissionRecord, owner_id: str
    ) -> AdmissionReceipt | None:
        if not self.claim(record, owner_id):
            return None
        # The conditional UPDATE matched this exact run and revision. A
        # separate SELECT could observe a later transition by another owner.
        receipt = record.receipt
        return msgspec.structs.replace(
            receipt, status="running", revision=receipt.revision + 1
        )

    def finish(
        self,
        receipt: AdmissionReceipt,
        owner_id: str,
        status: AdmissionStatus,
        error: str | None = None,
    ) -> AdmissionReceipt:
        if status in {"accepted", "running"}:
            raise ValueError("Finishing an attempt requires a settled status")
        if status not in {"completed", "paused", "interrupted", "failed"}:
            raise ValueError("Unknown admission status")
        validate_identifier(owner_id, "owner_id")
        receipt = msgspec.convert(receipt, type=AdmissionReceipt, strict=True)
        with self._lock, self._connection:
            changed = self._connection.execute(
                """UPDATE service_admissions SET status=?, error=?,
                revision=revision+1
                WHERE thread_id=? AND request_id=? AND run_id=?
                AND status='running' AND owner_id=? AND revision=?""",
                (
                    status,
                    error,
                    receipt.thread_id,
                    receipt.request_id,
                    receipt.run_id,
                    owner_id,
                    receipt.revision,
                ),
            )
            if changed.rowcount != 1:
                raise ServiceConflictError(
                    "The admission is no longer owned by this worker"
                )
            settled = self._get_receipt(receipt.thread_id, receipt.request_id)
            if settled is None:
                raise KeyError(receipt.request_id)
            return settled

    def prepare_resume(self, record: AdmissionRecord) -> AdmissionRecord:
        """CAS after the trusted host has established old-worker quiescence."""
        record = msgspec.convert(record, type=AdmissionRecord, strict=True)
        if (
            record.receipt.status not in {"running", "paused", "failed"}
            or not record.owner_id
        ):
            raise ServiceConflictError(
                "Only an owned interrupted attempt can be resumed"
            )
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            changed = self._connection.execute(
                """UPDATE service_admissions
                SET status='accepted', owner_id=NULL, error=NULL,
                revision=revision+1
                WHERE thread_id=? AND request_id=? AND run_id=? AND status=?
                AND owner_id IS ? AND revision=?""",
                (
                    record.receipt.thread_id,
                    record.receipt.request_id,
                    record.receipt.run_id,
                    record.receipt.status,
                    record.owner_id,
                    record.receipt.revision,
                ),
            )
            if changed.rowcount != 1:
                raise ServiceConflictError("Admission changed while preparing recovery")
            return self.get(record.receipt.thread_id, record.receipt.request_id)

    def register_owner_lease(
        self, owner_id: str, *, path: str, device: int, inode: int
    ) -> None:
        """Register immutable evidence after the host acquires its lifetime lock."""
        validate_identifier(owner_id, "owner_id")
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO service_owner_leases VALUES (?, ?, ?, ?)",
                (owner_id, str(path), device, inode),
            )

    def owner_lease(self, owner_id: str) -> tuple[str, int, int] | None:
        """Return registered lock identity, never inferred from an admission."""
        with self._lock:
            row = self._connection.execute(
                "SELECT path, device, inode FROM service_owner_leases WHERE owner_id=?",
                (owner_id,),
            ).fetchone()
            return (row["path"], row["device"], row["inode"]) if row else None

    def adopt_paused(self, record: AdmissionRecord, owner_id: str) -> AdmissionRecord:
        """Transfer a validated paused run while its old owner lock is held."""
        if record.receipt.status != "paused" or not record.owner_id:
            raise ServiceConflictError("Only an owned paused admission can be adopted")
        validate_identifier(owner_id, "owner_id")
        with self._lock, self._connection:
            self._connection.execute("BEGIN IMMEDIATE")
            changed = self._connection.execute(
                """UPDATE service_admissions SET owner_id=?, revision=revision+1
                WHERE thread_id=? AND request_id=? AND run_id=? AND status='paused'
                AND owner_id=? AND revision=?""",
                (
                    owner_id,
                    record.receipt.thread_id,
                    record.receipt.request_id,
                    record.receipt.run_id,
                    record.owner_id,
                    record.receipt.revision,
                ),
            )
            if changed.rowcount != 1:
                raise ServiceConflictError("Admission changed while adopting recovery")
            return self.get(record.receipt.thread_id, record.receipt.request_id)
