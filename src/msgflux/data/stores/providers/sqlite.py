# Checkpoints are split into small run records and immutable message items.
# A run belongs to `(namespace, thread_id, run_id)` and stores the non-message
# state plus the ChatMessages container metadata and an ordered list of item
# references. The message items themselves are stored once per thread by a
# content hash, so continuing a conversation with a new run_id only writes a new
# run record that points at the existing items. Loading reverses that shape and
# returns the public state with `messages.items` restored. Forking to another
# thread copies only the referenced items needed by the fork; deleting a run
# removes message items when no remaining run in that thread references them.
#
# In SQLite this is represented by four tables. `checkpoints` is keyed by
# `(namespace, thread_id, run_id)` and stores the normalized JSON state plus the
# run status/timestamps. `checkpoint_message_items` is keyed by
# `(namespace, thread_id, item_ref)` and stores one frozen ChatMessages item as
# JSON text or a versioned MessagePack BLOB per content hash.
# `checkpoint_manifest_segments` stores immutable content-addressed manifest
# pages. Each page holds up to `MANIFEST_PAGE_SIZE` occurrence entries and
# links to its parent page.
# `checkpoint_events` keeps append-only events for a run and is removed by
# SQLite's FK cascade when the run is deleted.
#
# The normalized state stored in `checkpoints.state` replaces `messages.items`
# with `_messages = {"state": <messages without items>, ...}`. Manifests up to
# `MANIFEST_PAGE_SIZE` entries keep their ordered list inline as `item_entries`
# for compatibility with existing snapshots. Larger manifests store only
# `manifest = {"format": "segments_v1", "head": <page ref>, "count": <N>}` and
# leave the occurrence list in linked pages. Both layouts rebuild the exact
# public message order and occurrence ids while item payloads remain
# deduplicated.
#
# Replacing an existing run's segmented head (including a switch to inline or
# metadata-only state) collects pages no longer reachable from any retained run
# in the same thread, inside the same publication transaction. New runs and
# same-head updates skip that GC; root-reachability sharing keeps pages used by
# other retained runs alive.

from __future__ import annotations

import asyncio
import contextvars
import hashlib
import sqlite3
import sys
import time
from collections.abc import Collection, Mapping
from concurrent.futures import Future
from contextlib import contextmanager
from functools import partial, wraps
from itertools import islice
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Lock, RLock, Thread, current_thread
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Literal,
    NamedTuple,
)
from uuid import uuid4
from weakref import WeakKeyDictionary

import msgspec

from msgflux._private.chat_items import (
    item_payload,
    legacy_item_id,
    restore_item_occurrence,
    split_item_occurrence,
)
from msgflux._private.checkpoint_handoff import (
    _ENTRY_OVERHEAD,
    HistoryHandoff,
    current_handoff,
)
from msgflux._private.history_copy import StreamFormat, copy_history
from msgflux._private.sqlite import prepare_sqlite_file
from msgflux.data.stores._history_seek import HistoryPositions
from msgflux.data.stores._item_codec import (
    capture_indexed_items,
    decode_extended_item,
    decode_item_blob,
    decode_validated_frame,
    encode_msgpack_item,
    encode_msgpack_item_prepared,
    typed_item_decoder,
    validate_indexed_items,
    verified_item_frame,
)
from msgflux.data.stores._json import (
    _hash_item,
    _projected_payload,
    decode_json_text,
    encode_canonical_json,
    encode_item_bytes_prepared,
    encode_json_text,
    encode_json_text_prepared,
    extend_fingerprint,
    fingerprint_state,
    prepare_encoding_payload,
)
from msgflux.data.stores._manifest import (
    MANIFEST_PAGE_SIZE,
    _build_pages,
    append_manifest,
    appended_orphan_head,
    build_manifest,
    iter_manifest_pages,
    replacement_needs_segment_gc,
    resolve_manifest_layout,
)
from msgflux.data.stores.base import (
    CheckpointCommit,
    CheckpointConflictError,
    CheckpointStore,
)
from msgflux.data.stores.history import (
    HistoryPage,
    _supports_chatml,
    history_before,
    recent_history,
    validate_history_window,
)
from msgflux.data.stores.incremental import (
    CheckpointBase,
    CheckpointTail,
    append_control_state,
    compose_append_state,
    item_payload_ref,
    item_ref_from_bytes,
    migrate_inline_entries,
    optional_snapshot_base,
    recover_tail,
    same_payload_value,
    snapshot_base,
    validate_append_items,
    validate_tail_limit,
)
from msgflux.data.stores.observation import make_page, validate_read
from msgflux.data.stores.registry import register_store
from msgflux.data.stores.types import CheckpointStoreType

try:
    from msgspec_ext.sqlite_guard import install as _install_sqlite_guard
except ImportError:
    _install_sqlite_guard = None

try:
    from msgspec_ext.json_guard import distinct_strings as _distinct_strings
except ImportError:
    _distinct_strings = None

_UPSERT_STATE = """\
INSERT INTO checkpoints
    (namespace, thread_id, run_id, status, state, created_at, updated_at)
VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(namespace, thread_id, run_id) DO UPDATE SET
    status = excluded.status,
    state = excluded.state,
    updated_at = excluded.updated_at
"""

_UPSERT_MESSAGE_ITEM = """\
INSERT INTO checkpoint_message_items
    (namespace, thread_id, item_ref, item, created_at, updated_at)
VALUES (?, ?, ?, ?, ?, ?)
ON CONFLICT(namespace, thread_id, item_ref) DO NOTHING
"""

_INSERT_MANIFEST_SEGMENT = """\
INSERT INTO checkpoint_manifest_segments
    (namespace, thread_id, segment_ref, data, created_at)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(namespace, thread_id, segment_ref) DO NOTHING
"""

_INSERT_EVENT = """\
INSERT INTO checkpoint_events
    (namespace, thread_id, run_id, event_type, timestamp, data)
VALUES (?, ?, ?, ?, ?, ?)
"""

_SELECT_STATE = """\
SELECT state FROM checkpoints WHERE namespace=? AND thread_id=? AND run_id=?
"""

_SELECT_RUN_EXISTS = """\
SELECT 1 FROM checkpoints WHERE namespace=? AND thread_id=? AND run_id=? LIMIT 1
"""

_SELECT_LATEST_STATE = """\
SELECT state FROM checkpoints WHERE namespace=? AND thread_id=?
ORDER BY updated_at DESC LIMIT 1
"""

_SELECT_MESSAGE_ITEM = """\
SELECT item FROM checkpoint_message_items
WHERE namespace=? AND thread_id=? AND item_ref=?
"""

_ITEM_BATCH_FROM = """\
FROM json_each(?) AS refs
CROSS JOIN checkpoint_message_items AS m
WHERE m.namespace=? AND m.thread_id=? AND m.item_ref=refs.value
"""

# A left join preserves missing positions. Only unproven rows cross into
# Python. Keep the normal decoder's error precedence over missing references.
_SELECT_UNVERIFIED_ITEMS = """
SELECT refs.key, m.item FROM json_each(?) AS refs
LEFT JOIN checkpoint_message_items AS m
ON m.namespace=? AND m.thread_id=? AND m.item_ref=refs.value
WHERE NOT msgspec_map(m.item, 1)
"""

_SELECT_ITEM_BATCH = "SELECT refs.key, m.item " + _ITEM_BATCH_FROM

# SQLite can read a BLOB length without loading the payload. Large tool
# results are cheaper to fetch individually than through the JSON join.
_HISTORY_BATCH_BLOB_BYTES = 128 * 1024
_SELECT_HISTORY_BATCH = (
    "SELECT refs.key, CASE WHEN typeof(m.item)='blob' "
    f"AND length(m.item)>{_HISTORY_BATCH_BLOB_BYTES} THEN NULL ELSE m.item END "
    + _ITEM_BATCH_FROM
)

_SELECT_MISSING_REFS = """\
SELECT refs.value FROM json_each(?) AS refs
WHERE NOT EXISTS (
    SELECT 1 FROM checkpoint_message_items AS m
    WHERE m.namespace=? AND m.thread_id=? AND m.item_ref=refs.value
)
"""

_SELECT_MANIFEST_SEGMENT = """\
SELECT data FROM checkpoint_manifest_segments
WHERE namespace=? AND thread_id=? AND segment_ref=?
"""

_ITEM_BATCH_SIZE = 500
# For small pages individual lookups avoid JSON encoding and cursor setup.
_HISTORY_BATCH_THRESHOLD = 20
_BASE_CACHE_SIZE = 1024
_HEAD_CACHE_SIZE = 256
_MAX_APPEND_BATCH = 64
_READ_RETRY_SECONDS = 0.001


def _index_occurrence(entry, ref, item):
    """Keep projection hints identical for writes and prefix reconstruction."""
    entry["item_ref"] = ref
    if type(item.get("type")) is str and item["type"] == "turn":
        entry["turn"] = True
    return entry


def _payload_size(messages):
    # This hint can only decline a handoff. It never certifies stored data.
    size = messages.get("payload_size_hint")
    return size if type(size) is int and size >= 0 else 0


def _manifest_proof(manifest, digest):
    """Bind the occurrence fingerprint to the exact content-addressed chain."""
    return hashlib.sha256(encode_canonical_json(manifest) + digest.digest()).hexdigest()


def _record_manifest_proof(normalized, digest):
    messages = normalized.get("_messages")
    if digest is not None and isinstance(messages, dict) and "manifest" in messages:
        messages["history_proof"] = _manifest_proof(messages["manifest"], digest)


def _text_digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


class _CheckpointConnection(sqlite3.Connection):
    """Track writes that bypass both SQLite change counters."""

    opened_writable_blob = False

    def blobopen(self, *args, **kwargs):
        blob = super().blobopen(*args, **kwargs)
        if not kwargs.get("readonly", False):
            # A handle can outlive this call. The store itself never opens
            # writable blobs, so disable reuse for this connection thereafter.
            self.opened_writable_blob = True
        return blob


class _CommittedHistory(msgspec.Struct, frozen=True):
    """Proof for one segmented history. Never retain the timeline itself."""

    base: CheckpointBase
    manifest: dict[str, Any]
    hash_state: Any
    changes: int
    data_version: int
    stream_format: StreamFormat
    payload_size: int = 0


# Limit retention even if a caller uses arbitrary text as an occurrence ID.
_MAX_VERIFIED_ID_LENGTH = 128
_HISTORY_PROOF_LENGTH = hashlib.sha256().digest_size * 2


class _SnapshotPlan(msgspec.Struct, frozen=True):
    """Reuse a stored prefix or supply newly addressed entries, never both."""

    prefix: dict[str, Any] | None = None
    digest: Any = None
    window: tuple[str, str | None] | None = None
    entries: list[dict[str, str]] | None = None
    payload_size: int = 0


class _RestoreToken(msgspec.Struct, frozen=True, weakref=True, eq=False):
    """Opaque identity held only by the private timeline and its pending write."""


class _RestoredManifest(msgspec.Struct, frozen=True):
    """One completed private read, without retaining decoded messages."""

    namespace: str
    thread_id: str
    manifest: dict[str, Any]
    schema_version: int
    changes: int
    data_version: int
    proof: str | None
    payload_size: int = 0


class _VerifiedArchive(msgspec.Struct, frozen=True):
    """One fully validated segmented base, with no payloads or ID collection."""

    base: CheckpointBase
    lower: str
    upper: str | None
    schema_version: int
    changes: int
    data_version: int


class _AppendJob:
    """One append, frozen by the caller and published by the store writer."""

    __slots__ = (
        "base",
        "branch_id",
        "entries",
        "event",
        "extension_state",
        "future",
        "head_item_id",
        "items",
        "message_updates",
        "namespace",
        "payloads",
        "run_id",
        "state_updates",
        "thread_id",
    )

    def __init__(self, **fields: Any) -> None:
        self.future: Future | None = None
        for name, value in fields.items():
            setattr(self, name, value)


class _PublishedAppend(NamedTuple):
    tail: CheckpointTail
    archive: _VerifiedArchive | None
    history: _CommittedHistory | None
    cache_entry: tuple[tuple[str, str, str], str, CheckpointBase]


_SYNCHRONOUS_MODES = frozenset({"OFF", "NORMAL", "FULL", "EXTRA"})

_DELETE_RUN = "DELETE FROM checkpoints WHERE namespace=? AND thread_id=? AND run_id=?"

_SELECT_MESSAGE_ITEM_REFS = """\
SELECT item_ref FROM checkpoint_message_items
WHERE namespace=? AND thread_id=?
"""

_SELECT_MANIFEST_SEGMENT_REFS = """\
SELECT segment_ref FROM checkpoint_manifest_segments
WHERE namespace=? AND thread_id=?
"""

_DELETE_MESSAGE_ITEMS_BY_REF = """\
DELETE FROM checkpoint_message_items
WHERE namespace=? AND thread_id=?
AND item_ref IN ({placeholders})
"""

_DELETE_MANIFEST_SEGMENTS_BY_REF = """\
DELETE FROM checkpoint_manifest_segments
WHERE namespace=? AND thread_id=?
AND segment_ref IN ({placeholders})
"""

_DELETE_ALL_MESSAGE_ITEMS = """\
DELETE FROM checkpoint_message_items WHERE namespace=? AND thread_id=?
"""

_DELETE_ALL_MANIFEST_SEGMENTS = """\
DELETE FROM checkpoint_manifest_segments WHERE namespace=? AND thread_id=?
"""

_CREATE_TABLES = """\
CREATE TABLE IF NOT EXISTS checkpoint_store_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    namespace   TEXT NOT NULL,
    thread_id  TEXT NOT NULL,
    run_id      TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'running',
    state       TEXT NOT NULL,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    PRIMARY KEY (namespace, thread_id, run_id)
);

CREATE INDEX IF NOT EXISTS idx_checkpoints_thread
    ON checkpoints(namespace, thread_id, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_checkpoints_status
    ON checkpoints(namespace, thread_id, status);

CREATE TABLE IF NOT EXISTS checkpoint_message_items (
    namespace  TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    item_ref  TEXT NOT NULL,
    item      TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (namespace, thread_id, item_ref)
);

-- The primary key already indexes (namespace, thread_id, item_ref); an older
-- duplicate index only cost one extra B-tree write per item.
DROP INDEX IF EXISTS idx_checkpoint_message_items_thread;

CREATE TABLE IF NOT EXISTS checkpoint_manifest_segments (
    namespace   TEXT NOT NULL,
    thread_id  TEXT NOT NULL,
    segment_ref TEXT NOT NULL,
    data        BLOB NOT NULL,
    created_at  REAL NOT NULL,
    PRIMARY KEY (namespace, thread_id, segment_ref)
);

DROP INDEX IF EXISTS idx_checkpoint_manifest_segments_thread;

CREATE TABLE IF NOT EXISTS checkpoint_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace   TEXT NOT NULL,
    thread_id  TEXT NOT NULL,
    run_id      TEXT NOT NULL,
    event_type  TEXT NOT NULL,
    timestamp   REAL NOT NULL,
    data        TEXT,
    FOREIGN KEY (namespace, thread_id, run_id)
        REFERENCES checkpoints(namespace, thread_id, run_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_events_run
    ON checkpoint_events(namespace, thread_id, run_id);

CREATE TABLE IF NOT EXISTS checkpoint_commits (
    namespace TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    revision INTEGER NOT NULL,
    data TEXT NOT NULL,
    PRIMARY KEY (namespace, thread_id, run_id, stream_id, revision),
    FOREIGN KEY (namespace, thread_id, run_id)
        REFERENCES checkpoints(namespace, thread_id, run_id) ON DELETE CASCADE
) WITHOUT ROWID;
"""


def _locked(method):
    """Serialize operations that share the store's SQLite connection."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


def _missing_item_error(namespace, thread_id, item_ref):
    return ValueError(
        "Checkpoint message item is missing or corrupted: "
        f"{namespace}/{thread_id}/{item_ref!r}"
    )


@register_store()
class SQLiteCheckpointStore(CheckpointStore, CheckpointStoreType):
    """SQLite-backed checkpoint store."""

    provider = "sqlite"
    supports_atomic_commit = True
    supports_incremental = True

    @property
    def supports_agent_incremental(self) -> bool:
        return self._has_default_agent_commit(
            SQLiteCheckpointStore._agent_commit_implementation
        )

    def _can_transfer_history(self) -> bool:
        """Freshly decoded containers belong to the reader, even for repeated refs.

        A wrapper may cache or expose the state elsewhere. Only opt in for
        the original synchronous reads used by both Agent execution paths.
        """
        return (
            type(self) is SQLiteCheckpointStore
            and getattr(self.load_state, "__func__", None)
            is SQLiteCheckpointStore._agent_load_implementation
            and getattr(self.load_latest_run, "__func__", None)
            is SQLiteCheckpointStore._agent_latest_implementation
            and getattr(self.list_runs, "__func__", None)
            is SQLiteCheckpointStore._agent_list_implementation
            and self._owns_decoded_items()
            and getattr(self._denormalize_state, "__func__", None)
            is SQLiteCheckpointStore._native_denormalize
            and getattr(self._restore_steps, "__func__", None)
            is SQLiteCheckpointStore._native_restore_steps
            and getattr(self._iter_message_items, "__func__", None)
            is SQLiteCheckpointStore._native_items
            and getattr(self._take_admitted_items, "__func__", None)
            is SQLiteCheckpointStore._native_handoff
            and not hasattr(self, "aload_state")
            and not hasattr(self, "aload_latest_run")
        )

    def _write_manifest_page(
        self,
        namespace: str,
        thread_id: str,
        segment_ref: str,
        data: bytes,
        now: float,
        executor: Any | None = None,
    ) -> None:
        """Publish one shared page and never reuse differing corrupt bytes."""
        target = executor or self._conn
        target.execute(
            _INSERT_MANIFEST_SEGMENT,
            (namespace, thread_id, segment_ref, data, now),
        )
        row = target.execute(
            _SELECT_MANIFEST_SEGMENT,
            (namespace, thread_id, segment_ref),
        ).fetchone()
        if row is None or bytes(row[0]) != data:
            # A ref is the digest of its bytes. An existing row with the same
            # ref but different bytes means the shared page is corrupt; never
            # publish a run that would silently reuse it.
            raise ValueError(
                "Checkpoint manifest page is corrupted or could not be "
                f"published: {segment_ref!r}"
            )

    def _write_message_item(
        self,
        namespace: str,
        thread_id: str,
        item_ref: str,
        text: str | bytes,
        now: float,
        executor: Any | None = None,
    ) -> None:
        """Publish one new item payload and reject a colliding corrupt row.

        Encoding and mapping insertion order may differ across writers.
        Reuse a conflicting row only when both decode to the same payload.
        """
        target = executor or self._conn
        inserted = target.execute(
            _UPSERT_MESSAGE_ITEM,
            (namespace, thread_id, item_ref, text, now, now),
        ).rowcount
        if inserted == 1:
            # A fresh row holds exactly ``text``; only a conflict needs the
            # read-back comparison below.
            return
        row = target.execute(
            _SELECT_MESSAGE_ITEM,
            (namespace, thread_id, item_ref),
        ).fetchone()
        if row is not None and row[0] == text:
            # Identical bytes (the common case) need no decode-and-compare.
            return
        try:
            stored = None if row is None else self._deserialize_item(row[0])
            expected = self._deserialize_item(text)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Checkpoint message item is corrupted or could not be "
                f"published: {namespace}/{thread_id}/{item_ref!r}"
            ) from error
        if stored is None or not same_payload_value(stored, expected):
            raise ValueError(
                "Checkpoint message item is corrupted or could not be "
                f"published: {namespace}/{thread_id}/{item_ref!r}"
            )

    def _tail_from_state(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
        state_text: str,
        limit: int,
    ) -> CheckpointTail:
        state = self._deserialize(state_text)
        self._validate_checkpoint_envelope(state.get("_checkpoint"))
        normalized_messages = state.get("_messages")
        if not isinstance(normalized_messages, Mapping):
            raise ValueError(
                "Incremental checkpoints require a normalized message history"
            )
        if not isinstance(normalized_messages.get("state"), Mapping):
            raise ValueError("Checkpoint manifest is missing its message state")
        base = snapshot_base(self.routing_id, namespace, thread_id, run_id, state)
        return recover_tail(
            state,
            base,
            limit,
            lambda segment_ref: self._read_manifest_segment(
                namespace, thread_id, segment_ref
            ),
            lambda entries: self._iter_message_items(namespace, thread_id, entries),
        )

    @_locked
    def load_tail(
        self, namespace: str, thread_id: str, run_id: str, *, limit: int = 128
    ) -> CheckpointTail | None:
        # Validate the requested window even when the run does not exist.
        validate_tail_limit(limit)
        started = not self._conn.in_transaction
        try:
            if started:
                self._conn.execute("BEGIN")
            row = self._conn.execute(
                _SELECT_STATE,
                (namespace, thread_id, run_id),
            ).fetchone()
            tail = (
                None
                if row is None
                else self._tail_from_state(namespace, thread_id, run_id, row[0], limit)
            )
            if started:
                self._conn.commit()
            return tail
        except BaseException as error:
            if started:
                self._rollback_preserving_error(error)
            raise

    def _prepared_encoder(self):
        """Return one-prepare encoder only for the built-in codecs and ref."""
        native_ref = getattr(
            SQLiteCheckpointStore._native_item_ref,
            "__func__",
            SQLiteCheckpointStore._native_item_ref,
        )
        if getattr(self._item_ref, "__func__", self._item_ref) is not native_ref:
            return None
        if self._encode_item is encode_msgpack_item:
            return encode_msgpack_item_prepared
        if self._encode_item is encode_json_text:
            return encode_json_text_prepared
        return None

    @staticmethod
    def _encode_prepared_item(payload, encoder):
        prepared = prepare_encoding_payload(payload)
        item_ref = item_ref_from_bytes(encode_item_bytes_prepared(payload, prepared))
        return item_ref, encoder(payload, prepared)

    def _prepare_append_items(
        self,
        namespace: str,
        thread_id: str,
        items: List[Mapping[str, Any]],
        *,
        start_index: int,
    ) -> tuple[List[Dict[str, Any]], Dict[str, str | bytes]]:
        """Split only new occurrences and reject payload-ref collisions."""
        entries: List[Dict[str, Any]] = []
        payloads: Dict[str, str | bytes] = {}
        prepared_encoder = self._prepared_encoder()
        for offset, item in enumerate(items):
            payload, entry = split_item_occurrence(
                namespace=namespace,
                thread_id=thread_id,
                index=start_index + offset,
                item=item,
            )
            if prepared_encoder is not None:
                item_ref, text = self._encode_prepared_item(payload, prepared_encoder)
            else:
                item_ref = self._item_ref(payload)
                text = self._encode_item(payload)
            staged = payloads.get(item_ref)
            if staged is not None and not same_payload_value(
                self._deserialize_item(staged), self._deserialize_item(text)
            ):
                raise ValueError(
                    "Checkpoint message item payload reference collision: "
                    f"{namespace}/{thread_id}/{item_ref!r}"
                )
            payloads[item_ref] = text
            _index_occurrence(entry, item_ref, payload)
            entries.append(entry)
        return entries, payloads

    def append_state(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
        items: list[Mapping[str, Any]],
        *,
        base: CheckpointBase,
        state_updates: Mapping[str, Any] | None = None,
        message_updates: Mapping[str, Any] | None = None,
        event: Mapping[str, Any] | None = None,
        branch_id: str | None = None,
        head_item_id: str | None = None,
        extension_state: Mapping[str, Any] | None = None,
    ) -> CheckpointTail:
        job = self._prepare_append_job(
            namespace,
            thread_id,
            run_id,
            items,
            base=base,
            state_updates=state_updates,
            message_updates=message_updates,
            event=event,
            branch_id=branch_id,
            head_item_id=head_item_id,
            extension_state=extension_state,
        )
        if self._must_append_inline():
            return self._append_inline(job)
        return self._submit_append(job).result()

    async def aappend_state(self, *args: Any, **kwargs: Any) -> CheckpointTail:
        """Queue an append for the shared writer without holding a worker thread.

        Many concurrent agents await their own future while one writer thread
        publishes queued appends together, one SQLite commit per batch.
        """
        if (
            "append_state" in vars(self)
            or type(self).append_state is not SQLiteCheckpointStore.append_state
        ):
            # Honor wrapped or overridden synchronous appends.
            return await asyncio.to_thread(self.append_state, *args, **kwargs)
        job = self._prepare_append_job(*args, **kwargs)
        if self._must_append_inline():
            return await asyncio.to_thread(self._append_inline, job)
        return await asyncio.wrap_future(self._submit_append(job))

    def _prepare_append_job(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
        items: list[Mapping[str, Any]],
        *,
        base: CheckpointBase,
        state_updates: Mapping[str, Any] | None = None,
        message_updates: Mapping[str, Any] | None = None,
        event: Mapping[str, Any] | None = None,
        branch_id: str | None = None,
        head_item_id: str | None = None,
        extension_state: Mapping[str, Any] | None = None,
    ) -> _AppendJob:
        """Validate and freeze the delta outside the writer's critical section.

        Copying and encoding the new item payloads depends only on the caller's
        base, so it runs in the caller's thread; the writer only performs the
        CAS check and the inserts.
        """
        self._validate_incremental_base(
            base, namespace, thread_id, run_id, self.routing_id
        )
        validate_append_items(items)
        frozen = copy_history(items)
        entries, payloads = self._prepare_append_items(
            namespace, thread_id, frozen, start_index=base.item_count
        )
        return _AppendJob(
            namespace=namespace,
            thread_id=thread_id,
            run_id=run_id,
            items=frozen,
            entries=entries,
            payloads=payloads,
            base=base,
            state_updates=copy_history(dict(state_updates or {})),
            message_updates=copy_history(dict(message_updates or {})),
            event=copy_history(dict(event)) if event is not None else None,
            branch_id=branch_id,
            head_item_id=head_item_id,
            extension_state=copy_history(extension_state),
        )

    def _must_append_inline(self) -> bool:
        # A caller already inside the store lock (or the writer itself) would
        # deadlock waiting on the queue, so it publishes in its own transaction.
        return (
            not self._group_commit
            or self._lock._is_owned()
            or current_thread() is self._writer_thread
        )

    def _append_inline(self, job: _AppendJob) -> CheckpointTail:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN IMMEDIATE")
                published = self._append_in_transaction(cur, job)
                self._conn.commit()
            except BaseException as error:
                self._rollback_preserving_error(error)
                raise
            self._remember_append(published)
            return published.tail

    def _submit_append(self, job: _AppendJob) -> Future:
        future: Future = Future()
        job.future = future
        with self._writer_guard:
            if self._writer_closed:
                raise RuntimeError("SQLiteCheckpointStore is closed")
            if self._writer_thread is None:
                self._writer_thread = Thread(
                    target=self._writer_loop,
                    name=f"msgflux-checkpoint-writer:{self.path}",
                    daemon=True,
                )
                self._writer_thread.start()
            self._writer_queue.put(job)
        return future

    def _writer_loop(self) -> None:
        queue = self._writer_queue
        while True:
            job = queue.get()
            if job is None:
                return
            batch = [job]
            stop = False
            while len(batch) < _MAX_APPEND_BATCH:
                try:
                    queued = queue.get_nowait()
                except Empty:
                    break
                if queued is None:
                    stop = True
                    break
                batch.append(queued)
            self._publish_batch(
                [job for job in batch if job.future.set_running_or_notify_cancel()]
            )
            if stop:
                return

    def _publish_batch(self, jobs: list[_AppendJob]) -> None:
        """Publish many appends in one transaction, isolating each by savepoint.

        A failed append (stale base, invalid delta) rolls back only its own
        savepoint; the others still commit. A commit failure fails them all.
        """
        if not jobs:
            return
        published: list[tuple[_AppendJob, _PublishedAppend]] = []
        try:
            with self._lock:
                cur = self._conn.cursor()
                try:
                    cur.execute("BEGIN IMMEDIATE")
                    for job in jobs:
                        cur.execute("SAVEPOINT msgflux_append")
                        try:
                            result = self._append_in_transaction(cur, job)
                        except Exception as error:
                            cur.execute("ROLLBACK TO msgflux_append")
                            cur.execute("RELEASE msgflux_append")
                            job.future.set_exception(error)
                            continue
                        cur.execute("RELEASE msgflux_append")
                        published.append((job, result))
                    self._conn.commit()
                except BaseException as error:
                    self._rollback_preserving_error(error)
                    raise
                for _job, result in published:
                    self._remember_append(result)
        except BaseException as error:
            # The writer must survive any failure, or queued callers would hang.
            for job in jobs:
                if not job.future.done():
                    job.future.set_exception(error)
            return
        for job, result in published:
            job.future.set_result(result.tail)

    def _conn_can_reuse_history(self) -> bool:
        return (
            type(self._conn) is _CheckpointConnection
            and not self._conn.opened_writable_blob
        )

    def _schema_version(self) -> int:
        # Local DDL need not increment either data change counter.
        return self._conn.execute("PRAGMA schema_version").fetchone()[0]

    def _remember_append(self, published: _PublishedAppend) -> None:
        # Publish only after COMMIT, including for grouped writers.
        self._remember_base(*published.cache_entry)
        self._verified_archive = published.archive
        self._last_history = published.history

    def _history_is_current(self, history: _CommittedHistory) -> bool:
        return (
            self._conn_can_reuse_history()
            and history.changes == self._conn.total_changes
            and history.data_version == self._data_version()
        )

    def _extend_history_hash(self, base, items):
        # Check the old stamp before the first write changes total_changes.
        # Work on a copy so a failed transaction cannot advance the proof.
        history = self._last_history
        if (
            history is None
            or history.base != base
            or not self._history_is_current(history)
        ):
            return None
        digest = history.hash_state.copy()
        try:
            extend_fingerprint(digest, items)
        except (
            TypeError,
            ValueError,
            RecursionError,
            OverflowError,
            msgspec.EncodeError,
        ):
            return None
        return digest

    def _capture_archive(self, base, window):
        if window and all(len(key) <= _MAX_VERIFIED_ID_LENGTH for key in window if key):
            return _VerifiedArchive(
                base,
                *window,
                self._schema_version(),
                self._conn.total_changes,
                self._data_version(),
            )
        return None

    def _can_track_archive(self):
        # A trigger could mutate a previously verified row during publication.
        return (
            type(self) is SQLiteCheckpointStore
            and self._conn_can_reuse_history()
            # A temp database can hold triggers on main or shadow its tables.
            and all(
                row[1] == "main" for row in self._conn.execute("PRAGMA database_list")
            )
            and self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='trigger' LIMIT 1"
            ).fetchone()
            is None
        )

    def _committed_stream_window(self, base, digest):
        """Return ID bounds and a format cursor for the acknowledged history.

        Later database writes cannot change this snapshot. A future SQLite
        append still checks the archive counters inside its transaction.
        """
        archive = self._verified_archive
        history = self._last_history
        if (
            archive is not None
            and archive.base is base
            and history is not None
            and history.base is base
            and history.hash_state.hexdigest() == digest
        ):
            return (archive.lower, archive.upper), history.stream_format
        return None

    def _current_archive(self, base):
        """Check the receipt against the database snapshot pinned by the caller."""
        archive = self._verified_archive
        if (
            archive is not None
            and archive.base == base
            and archive.schema_version == self._schema_version()
            and archive.changes == self._conn.total_changes
            and archive.data_version == self._data_version()
        ):
            return archive
        return None

    def _verified_window(self, base, incoming_ids):
        # BEGIN IMMEDIATE pins the database while we compare both connection
        # counters. The caller already validated the envelope and exact base.
        # The delta already has unique IDs. Membership in a known empty
        # interval proves that none of them overlap the stored prefix.
        archive = self._current_archive(base)
        if archive is not None:
            lower = archive.lower
            for key in incoming_ids:
                if key <= archive.lower or (
                    archive.upper is not None and key >= archive.upper
                ):
                    return None
                lower = max(lower, key)
            return lower, archive.upper
        return None

    def _validate_append_prefix(
        self,
        previous: dict[str, Any],
        base: CheckpointBase,
        incoming_ids: list[str],
        *,
        segmented: bool,
    ) -> tuple[dict[str, Any], list[str], tuple[str, str | None] | None]:
        track_archive = (
            segmented
            and all(type(key) is str for key in incoming_ids)
            and self._can_track_archive()
        )
        if track_archive:
            window = self._verified_window(base, incoming_ids)
            if window is not None:
                return {"_checkpoint": previous["_checkpoint"]}, [], window

        old_item_ids: List[str] = []
        prior = self._commit_envelope_from_state(
            base.namespace,
            base.thread_id,
            previous,
            collect_item_ids=old_item_ids,
        )
        if len(old_item_ids) != base.item_count:
            raise ValueError("Checkpoint manifest occurrence count is corrupted")
        old_id_set = set(old_item_ids)
        if len(old_id_set) != len(old_item_ids):
            raise ValueError("Checkpoint archive contains duplicate item IDs")
        window = self._check_archive_ids(
            old_id_set, incoming_ids, track_archive=track_archive
        )
        if not track_archive:
            return prior, old_item_ids, None
        return prior, [], window

    @staticmethod
    def _check_archive_ids(old_ids, incoming_ids, *, track_archive=True):
        # A previous process may have generated IDs above the current
        # process's entire counter range. Keep the next occupied ID as
        # an exclusive upper bound, without retaining the full ID set.
        lower = None
        for item_id in incoming_ids:
            if item_id in old_ids:
                raise ValueError(f"Duplicate ChatMessages item_id `{item_id}`.")
            if track_archive and (lower is None or item_id > lower):
                lower = item_id
        if not track_archive:
            return None
        if lower is not None:
            upper = min((key for key in old_ids if key > lower), default=None)
        else:
            lower, upper = max(old_ids, default=""), None
        return lower, upper

    def _append_in_transaction(  # noqa: C901 - validation, staging and CAS
        self, cur: Any, job: _AppendJob
    ) -> _PublishedAppend:
        namespace, thread_id, run_id = job.namespace, job.thread_id, job.run_id
        base = job.base
        now = time.time()
        row = cur.execute(_SELECT_STATE, (namespace, thread_id, run_id)).fetchone()
        if row is None:
            raise CheckpointConflictError(
                f"Checkpoint run `{run_id}` not found in thread `{thread_id}`."
            )
        previous = self._deserialize(row[0])
        self._validate_checkpoint_envelope(previous.get("_checkpoint"))
        run_key = (namespace, thread_id, run_id)
        cached = self._base_cache.get(run_key)
        if cached is not None and cached[0] == _text_digest(row[0]):
            # The base is a pure function of the exact stored text, so the
            # one computed by the previous write can be reused safely.
            old_base = cached[1]
        else:
            old_base = snapshot_base(
                self.routing_id, namespace, thread_id, run_id, previous
            )
        if old_base != base:
            raise CheckpointConflictError(
                "Checkpoint base is stale or does not match the persisted snapshot"
            )
        previous_messages = previous.get("_messages")
        if not isinstance(previous_messages, Mapping):
            raise ValueError(
                "Incremental checkpoints require a normalized message history"
            )
        if not isinstance(previous_messages.get("state"), Mapping):
            raise ValueError("Checkpoint manifest is missing its message state")
        inline, manifest = resolve_manifest_layout(previous_messages)
        control_state = append_control_state(
            previous,
            job.items,
            job.state_updates,
            job.message_updates,
            owned=True,
        )
        # Freeze the delta before the potentially long strict archive scan.
        # A caller mutating its inputs cannot desynchronize the ack/payloads.
        new_items = control_state["messages"]["items"]

        incoming_ids = [item["item_id"] for item in new_items]
        prior, old_item_ids, window = self._validate_append_prefix(
            previous, old_base, incoming_ids, segmented=manifest is not None
        )

        hash_state = self._extend_history_hash(old_base, new_items) if window else None
        effective_head = (
            job.head_item_id
            if job.head_item_id is not None
            else (incoming_ids[-1] if incoming_ids else None)
        )
        committed, next_revision = self._prepare_revision_state(
            control_state,
            prior,
            expected_revision=base.revision,
            branch_id=job.branch_id,
            head_item_id=effective_head,
            extension_state=job.extension_state,
            copy_state=False,
        )
        prepared_event = job.event
        new_entries = [dict(entry) for entry in job.entries]
        payloads = job.payloads
        for item_ref, text in payloads.items():
            self._write_message_item(
                namespace,
                thread_id,
                item_ref,
                text,
                now,
                executor=cur,
            )

        def write_page(segment_ref: str, data: bytes) -> None:
            self._write_manifest_page(
                namespace,
                thread_id,
                segment_ref,
                data,
                now,
                executor=cur,
            )

        if inline is not None:
            prefix = (
                migrate_inline_entries(inline, old_item_ids)
                if new_entries
                else [dict(entry) for entry in inline]
            )
            combined = prefix + new_entries
            # A control-only update preserves even a large legacy inline
            # layout; no migration or page rewrite is needed without a delta.
            if not new_entries or len(combined) <= MANIFEST_PAGE_SIZE:
                normalized = compose_append_state(committed, item_entries=combined)
            else:
                normalized = compose_append_state(
                    committed,
                    manifest=build_manifest(combined, write_page),
                )
        else:
            updated_manifest = (
                self._append_manifest(
                    namespace,
                    thread_id,
                    manifest,
                    new_entries,
                    write_page,
                    verified=True,
                )
                if new_entries
                else dict(manifest)
            )
            normalized = compose_append_state(committed, manifest=updated_manifest)

        # The transfer retains each occurrence, including repeated refs.
        normalized["_messages"]["payload_size_hint"] = _payload_size(
            previous_messages
        ) + sum(len(payloads[entry["item_ref"]]) for entry in new_entries)
        _record_manifest_proof(normalized, hash_state)
        # Validate raw control metadata before SQLite's legacy default=str
        # serializer could erase a type distinction in the incremental API.
        new_base = snapshot_base(
            self.routing_id, namespace, thread_id, run_id, normalized
        )
        payload = self._serialize(normalized)
        orphan_head = (
            appended_orphan_head(manifest, normalized["_messages"]["manifest"])
            if inline is None and new_entries
            else None
        )
        cur.execute(
            _UPSERT_STATE,
            (
                namespace,
                thread_id,
                run_id,
                committed.get("status", "running"),
                payload,
                now,
                now,
            ),
        )
        if orphan_head is not None:
            # A pure append can orphan only the rewritten partial head
            # page; no item payload becomes unreachable. Drop just that
            # page when no other run still points at it, instead of a full
            # reachability sweep over every run in the thread.
            self._drop_unreferenced_head(cur, namespace, thread_id, orphan_head)
        if prepared_event is not None:
            cur.execute(
                _INSERT_EVENT,
                (
                    namespace,
                    thread_id,
                    run_id,
                    prepared_event.get("event_type", "unknown"),
                    now,
                    self._serialize(prepared_event),
                ),
            )
        cur.execute(
            "INSERT INTO checkpoint_commits VALUES (?, ?, ?, ?, ?, ?)",
            (
                namespace,
                thread_id,
                run_id,
                committed["_checkpoint"]["stream_id"],
                next_revision,
                self._serialize(
                    prepared_event
                    if prepared_event is not None
                    else {
                        "event_type": "checkpoint",
                        "status": committed.get("status"),
                    }
                ),
            ),
        )
        # Sample before releasing the write lock. A commit on another
        # connection immediately after ours must invalidate this receipt.
        archive = self._capture_archive(new_base, window)
        history = None
        if archive is not None and hash_state is not None:
            previous = self._last_history
            history = _CommittedHistory(
                new_base,
                normalized["_messages"]["manifest"],
                hash_state,
                archive.changes,
                archive.data_version,
                # A resumable hash requires the exact previous history.
                # Copy the count so a late reader cannot certify a sibling.
                StreamFormat(
                    previous.stream_format.counts
                    if previous is not None and previous.base == old_base
                    else (0, 0)
                ),
                payload_size=_payload_size(normalized["_messages"]),
            )
        return _PublishedAppend(
            CheckpointTail(new_base, old_base.item_count, committed),
            archive,
            history,
            (run_key, payload, new_base),
        )

    def _remember_base(
        self, run_key: tuple[str, str, str], text: str, base: CheckpointBase
    ) -> None:
        cache = self._base_cache
        cache.pop(run_key, None)
        cache[run_key] = (_text_digest(text), base)
        while len(cache) > _BASE_CACHE_SIZE:
            cache.pop(next(iter(cache)))

    @staticmethod
    def _drop_unreferenced_head(
        cur: Any, namespace: str, thread_id: str, segment_ref: str
    ) -> None:
        referenced = cur.execute(
            "SELECT 1 FROM checkpoints WHERE namespace=? AND thread_id=? "
            "AND json_extract(state, '$._messages.manifest.head') = ? LIMIT 1",
            (namespace, thread_id, segment_ref),
        ).fetchone()
        if referenced is None:
            cur.execute(
                _DELETE_MANIFEST_SEGMENTS_BY_REF.format(placeholders="?"),
                (namespace, thread_id, segment_ref),
            )

    @_locked
    def read_commits(self, namespace, thread_id, run_id, *, after=None, limit=100):
        try:
            self._conn.execute("BEGIN")
            if after is None:
                state = self.load_state(namespace, thread_id, run_id)
            else:
                # The normalized row holds the stream identity and revision.
                # Never hydrate manifest pages or message bodies for a cursor.
                row = self._conn.execute(
                    _SELECT_STATE, (namespace, thread_id, run_id)
                ).fetchone()
                state = self._deserialize(row[0]) if row else None
            latest = validate_read(state, namespace, thread_id, run_id, after, limit)
            records = ()
            if after is not None and after.revision < latest.revision:
                rows = self._conn.execute(
                    "SELECT revision, data FROM checkpoint_commits "
                    "WHERE namespace=? AND thread_id=? AND run_id=? AND stream_id=? "
                    "AND revision>? ORDER BY revision LIMIT ?",
                    (
                        namespace,
                        thread_id,
                        run_id,
                        latest.stream_id,
                        after.revision,
                        limit,
                    ),
                )
                records = (
                    (revision, self._deserialize(data)) for revision, data in rows
                )
            page = make_page(state, latest, after, records)
            self._conn.commit()
            return page
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    def __init__(
        self,
        path: str = ".msgflux/checkpoints.sqlite3",
        *,
        synchronous: str = "FULL",
        group_commit: bool = True,
        item_codec: Literal["msgpack", "json"] = "msgpack",
    ) -> None:
        """Open (or create) a WAL-mode SQLite checkpoint database.

        ``synchronous`` is the SQLite ``PRAGMA synchronous`` level. The default
        ``FULL`` preserves SQLite's per-commit synchronization for OS crashes
        and power loss. Explicitly choose ``"NORMAL"`` to skip per-commit fsync
        while retaining WAL recovery across process crashes; recent commits
        may then be lost after OS crashes or power loss.

        With ``group_commit`` (default) appends from concurrent agents are
        queued to one writer thread that publishes each queued batch in a
        single transaction, so dozens of subagents share one commit instead
        of contending for the connection lock.

        New message payloads use MessagePack by default. Set ``item_codec="json"``
        for JSON text. Both modes read mixed histories and leave existing
        rows unchanged. Run records and events always use JSON.
        """
        if item_codec not in ("json", "msgpack"):
            raise ValueError("item_codec must be 'json' or 'msgpack'")
        self._encode_item = (
            encode_msgpack_item if item_codec == "msgpack" else encode_json_text
        )
        mode = synchronous.upper() if isinstance(synchronous, str) else None
        if mode not in _SYNCHRONOUS_MODES:
            raise ValueError(
                f"synchronous must be one of {sorted(_SYNCHRONOUS_MODES)}, "
                f"given {synchronous!r}"
            )
        self.path = path
        self._lock = RLock()
        self._base_cache: Dict[tuple[str, str, str], tuple[bytes, CheckpointBase]] = {}
        self._history_positions = HistoryPositions()
        self._head_cache: Dict[str, Dict[str, Any]] = {}
        self._restore_tokens: WeakKeyDictionary[_RestoreToken, _RestoredManifest] = (
            WeakKeyDictionary()
        )
        self._restored_manifest: _RestoredManifest | None = None
        self._last_history: _CommittedHistory | None = None
        self._verified_archive: _VerifiedArchive | None = None
        self._group_commit = bool(group_commit)
        self._writer_guard = Lock()
        self._writer_queue: SimpleQueue = SimpleQueue()
        self._writer_thread: Thread | None = None
        self._writer_closed = False
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        prepare_sqlite_file(path)
        self._conn = sqlite3.connect(
            path, check_same_thread=False, factory=_CheckpointConnection
        )
        self._has_json_each = True
        self._conn.has_frame_guard = (
            _install_sqlite_guard is not None and _install_sqlite_guard(self._conn)
        )
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(f"PRAGMA synchronous={mode}")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_CREATE_TABLES)
        self._conn.execute(
            "INSERT OR IGNORE INTO checkpoint_store_meta (key, value) VALUES (?, ?)",
            ("routing_id", uuid4().hex),
        )
        self._routing_id = self._conn.execute(
            "SELECT value FROM checkpoint_store_meta WHERE key = ?",
            ("routing_id",),
        ).fetchone()[0]
        self._conn.commit()

    @property
    def routing_id(self) -> str:
        return f"sqlite:{self._routing_id}"

    def _rollback_preserving_error(self, error: BaseException) -> None:
        try:
            if self._conn.in_transaction:
                self._conn.rollback()
        except BaseException as rollback_error:
            error.add_note(
                "SQLite checkpoint rollback also failed "
                f"({type(rollback_error).__name__})."
            )

    @staticmethod
    def _serialize(obj: Mapping[str, Any]) -> str:
        return encode_json_text(obj)

    @staticmethod
    def _deserialize(text: str) -> Dict[str, Any]:
        return decode_json_text(text)

    def _deserialize_item(self, data: str | bytes) -> Dict[str, Any]:
        if isinstance(data, bytes):
            return decode_item_blob(data)
        return self._deserialize(data)

    def _committed_history_digest(
        self, base: CheckpointBase, *, owner=None
    ) -> str | None:
        # The Agent may receive its acknowledgement after another commit.
        # Only reuse the digest for this exact immutable base object.
        history = self._last_history
        if history is not None and history.base is base:
            if owner is not None:
                owner.saved = (base.item_count, history.hash_state.copy())
            return history.hash_state.hexdigest()
        return None

    def _history_for_thread(self, namespace, thread_id):
        # A write to another conversation occupies the single history slot,
        # but must not suppress verification of this thread's restored prefix.
        history = self._last_history
        if (
            history is not None
            and history.base.namespace == namespace
            and history.base.thread_id == thread_id
        ):
            return history
        return None

    def _take_restored_manifest(self, namespace, thread_id, restore_token):
        # The last descriptor also supports detached callers. If another
        # conversation restored in between, recover this read by identity.
        restored = self._restored_manifest
        self._restored_manifest = None
        private = (
            self._restore_tokens.pop(restore_token, None)
            if type(restore_token) is _RestoreToken
            else None
        )
        if (
            restored is None
            or restored.namespace != namespace
            or restored.thread_id != thread_id
        ):
            restored = private
        return restored, restored is not None and restored is private

    def _plan_history_reuse(
        self, namespace, thread_id, state, *, saved=None, restore_token=None
    ):
        """Qualify a fresh run against the last durable segmented prefix."""
        messages = state.get("messages")
        if type(self) is not SQLiteCheckpointStore or type(messages) is not dict:
            return _SnapshotPlan()
        items = messages.get("items")
        if type(items) is not list or len(items) <= MANIFEST_PAGE_SIZE:
            return _SnapshotPlan()

        previous = self._history_for_thread(namespace, thread_id)
        count = previous.base.item_count if previous is not None else 0
        restored, private = self._take_restored_manifest(
            namespace, thread_id, restore_token
        )
        candidate = previous is not None and count <= len(items)
        # A private restore can prove the old bytes. Recheck the database
        # under BEGIN IMMEDIATE before extending that digest with the suffix.
        trusted = (
            candidate
            and saved is not None
            and saved[0] == count
            and saved[1].digest() == previous.hash_state.digest()
        )
        # The matching private prefix was already validated when committed.
        # Index the list directly: islice would still traverse the prefix.
        incoming = items[count:] if trusted else items
        if any(
            type(item) is not dict
            or type(item.get("item_id")) is not str
            or not item["item_id"]
            for item in incoming
        ):
            return _SnapshotPlan()
        if trusted:
            extended = self._extend_history_hash(previous.base, incoming)
            if extended is not None:
                return _SnapshotPlan(
                    previous.manifest,
                    extended,
                    self._reused_archive_window(previous.manifest, state),
                    payload_size=previous.payload_size,
                )

        # Public histories are mutable, including nested tool arguments. IDs
        # alone cannot prove the old payloads are still correct.
        try:
            if previous is None and restored is not None:
                plan = self._plan_restored_snapshot(
                    restored, namespace, thread_id, items, private=private
                )
                if plan is not None:
                    return plan
            prefix, hash_state = fingerprint_state(items, count)
        except (
            TypeError,
            ValueError,
            RecursionError,
            OverflowError,
            msgspec.EncodeError,
        ):
            return _SnapshotPlan()
        if (
            candidate
            and previous.hash_state.hexdigest() == prefix
            and self._history_is_current(previous)
        ):
            return _SnapshotPlan(
                previous.manifest,
                hash_state,
                self._reused_archive_window(previous.manifest, state),
                payload_size=previous.payload_size,
            )
        return _SnapshotPlan(digest=hash_state)

    def _plan_restored_snapshot(
        self, restored, namespace, thread_id, items, *, private
    ):
        plan = self._plan_restored_prefix(
            restored, namespace, thread_id, items, private=private
        )
        if plan is not None:
            return _SnapshotPlan(*plan, payload_size=restored.payload_size)
        if not (
            private
            and self._item_ref is SQLiteCheckpointStore._native_item_ref
            and self._owns_snapshot_write()
            and self._can_track_archive()
        ):
            return None

        # The stale receipt proves nothing. Rebuild every reference and
        # check all IDs while computing the new history fingerprint.
        digest = hashlib.sha256()
        ids = set()
        entries = list(self._fingerprinted_entries(items, digest, ids))
        if len(ids) != len(entries):
            # Let the ordinary writer report the first duplicate.
            return _SnapshotPlan()
        return _SnapshotPlan(digest=digest, entries=entries)

    @staticmethod
    def _fingerprinted_entries(items, digest, ids):
        # One private buffer per traversal. Only immutable refs escape.
        scratch = bytearray()
        for item in items:
            ref = item_ref_from_bytes(_projected_payload(digest, item, scratch))
            key = item["item_id"]
            ids.add(key)
            yield _index_occurrence({"item_id": key}, ref, item)

    def _plan_restored_prefix(self, restored, namespace, thread_id, items, *, private):
        """Reproduce the restored descriptor before the first write."""
        count = restored.manifest["count"]
        if (
            restored.namespace != namespace
            or restored.thread_id != thread_id
            or count > len(items)
            or not self._owns_snapshot_write()
            or not self._can_track_archive()
            or restored.schema_version != self._schema_version()
            or restored.changes != self._conn.total_changes
            or restored.data_version != self._data_version()
        ):
            return None

        digest = hashlib.sha256()
        ids = set()

        # Only an unchanged private read may use the persisted proof. A
        # detached caller could have repaired a damaged payload in memory.
        if private and restored.proof is not None:
            manifest = restored.manifest
            for item in islice(items, count):
                _hash_item(digest, item)
                ids.add(item["item_id"])
            if _manifest_proof(manifest, digest) != restored.proof:
                return None
        else:
            entries = self._fingerprinted_entries(islice(items, count), digest, ids)
            manifest = _build_pages(entries, None)
        if manifest != restored.manifest or len(ids) != count:
            return None
        extend_fingerprint(digest, (items[i] for i in range(count, len(items))))
        suffix = (items[i]["item_id"] for i in range(count, len(items)))
        return manifest, digest, self._check_archive_ids(ids, suffix)

    def _reused_archive_window(self, prefix, committed):
        # A matching hash alone says nothing about the stored payloads.
        # Only extend a previously verified archive before the first write.
        history = self._last_history
        if (
            history is None
            or history.manifest is not prefix
            or self._verified_archive is None
            or not self._owns_snapshot_write()
            or not self._can_track_archive()
        ):
            return None
        # _plan_history_reuse already checked exact string IDs.
        items = committed["messages"]["items"]
        ids = (items[i]["item_id"] for i in range(prefix["count"], len(items)))
        return self._verified_window(history.base, ids)

    def _data_version(self) -> int:
        return self._conn.execute("PRAGMA data_version").fetchone()[0]

    def _insert_missing_items(self, target, namespace, thread_id, items, entries, now):
        """Skip conflict-only inserts after a private restore lost its proof."""
        for batch in self._item_batches(enumerate(entries), MANIFEST_PAGE_SIZE):
            pending = {}
            for index, entry in batch:
                pending.setdefault(entry["item_ref"], index)
            rows = self._json_batch_rows(
                target, _SELECT_MISSING_REFS, namespace, thread_id, list(pending)
            )
            if rows is not None:
                # Exhaust the lookup before writing through the same cursor.
                pending = {ref: pending[ref] for (ref,) in rows}
            else:
                placeholders = ",".join("?" * len(pending))
                rows = target.execute(
                    "SELECT item_ref FROM checkpoint_message_items "  # noqa: S608 - bound keys
                    "WHERE namespace=? AND thread_id=? "
                    f"AND item_ref IN ({placeholders})",
                    (namespace, thread_id, *pending),
                )
                for (ref,) in rows:
                    del pending[ref]
            for ref, index in pending.items():
                data = self._encode_item(item_payload(items[index]))
                self._write_message_item(
                    namespace, thread_id, ref, data, now, executor=target
                )

    def _store_message_entries(
        self,
        namespace,
        thread_id,
        items,
        start,
        now,
        target,
        *,
        verified_ids=False,
        defer_inserts=False,
    ):
        """Build occurrence entries, deferring inserts for a batched lookup."""
        item_entries = []
        payload_size = 0
        item_ids: set[str] = set()
        incoming = (items[i] for i in range(start, len(items))) if start else items
        prepared_encoder = None if defer_inserts else self._prepared_encoder()
        for index, item in enumerate(incoming, start):
            payload, entry = split_item_occurrence(
                namespace=namespace,
                thread_id=thread_id,
                index=index,
                item=item,
            )
            item_id = entry["item_id"]
            if item_id in item_ids:
                raise ValueError(f"Duplicate ChatMessages item_id `{item_id}`.")
            item_ids.add(item_id)
            if prepared_encoder is not None:
                item_ref, encoded = self._encode_prepared_item(
                    payload, prepared_encoder
                )
            else:
                item_ref = self._item_ref(payload)
                encoded = None
            _index_occurrence(entry, item_ref, payload)
            item_entries.append(entry)
            if not start and defer_inserts:
                continue
            if encoded is None:
                encoded = self._encode_item(payload)
            # Exact for BLOBs, conservative for non-ASCII JSON text.
            payload_size += len(encoded)
            if start:
                # A reused archive can certify the new run only if a colliding
                # suffix row also contains the payload we intended to write.
                self._write_message_item(
                    namespace,
                    thread_id,
                    item_ref,
                    encoded,
                    now,
                    executor=target,
                )
            else:
                target.execute(
                    _UPSERT_MESSAGE_ITEM,
                    (
                        namespace,
                        thread_id,
                        item_ref,
                        encoded,
                        now,
                        now,
                    ),
                )

            del encoded
        # A verified window excludes collisions with the prefix. The suffix
        # itself always goes through the duplicate check above.
        if start and item_ids and not verified_ids:
            for item in islice(items, start):
                if item["item_id"] in item_ids:
                    raise ValueError(
                        f"Duplicate ChatMessages item_id `{item['item_id']}`."
                    )

        return item_entries, payload_size

    def _append_manifest(
        self, namespace, thread_id, prefix, entries, write_page, *, verified
    ):
        # Incremental writes validate the prior archive. A fresh run may use
        # the same partial page only with an unchanged archive receipt.
        cache = self._head_cache if verified else None
        manifest = append_manifest(
            prefix,
            entries,
            lambda ref: self._read_manifest_segment(namespace, thread_id, ref),
            write_page,
            head_cache=cache,
        )
        if cache is not None:
            old_head = prefix.get("head")
            if old_head != manifest["head"]:
                cache.pop(old_head, None)
            while len(cache) > _HEAD_CACHE_SIZE:
                cache.pop(next(iter(cache)))
        return manifest

    def _normalize_state(
        self,
        namespace: str,
        thread_id: str,
        state: Mapping[str, Any],
        now: float,
        executor: Any | None = None,
        *,
        prefix: Mapping[str, Any] | None = None,
        verified_ids: bool = False,
        check_existing: bool = False,
        prepared_entries=None,
        prefix_size=0,
    ) -> Dict[str, Any]:
        normalized = dict(state)
        messages = normalized.pop("messages", None)
        if not isinstance(messages, Mapping):
            return normalized

        items = messages.get("items")
        if not isinstance(items, list):
            return normalized

        target = executor or self._conn
        start = prefix["count"] if prefix is not None else 0
        item_entries = prepared_entries
        payload_size = 0
        if item_entries is None:
            item_entries, payload_size = self._store_message_entries(
                namespace,
                thread_id,
                items,
                start,
                now,
                target,
                **({"verified_ids": True} if verified_ids else {}),
                **({"defer_inserts": True} if check_existing else {}),
            )
        if check_existing or prepared_entries is not None:
            self._insert_missing_items(
                target, namespace, thread_id, items, item_entries, now
            )
        message_state = dict(messages)
        message_state.pop("items", None)
        if prefix is None and len(item_entries) <= MANIFEST_PAGE_SIZE:
            normalized["_messages"] = {
                "state": message_state,
                "item_entries": item_entries,
                "payload_size_hint": payload_size,
            }
            return normalized

        def write_page(segment_ref: str, data: bytes) -> None:
            self._write_manifest_page(
                namespace,
                thread_id,
                segment_ref,
                data,
                now,
                executor=target,
            )

        if prepared_entries is not None:
            # _fingerprinted_entries owns these validated string pairs.
            # Keep the normal page writer and its corruption check.
            manifest = _build_pages(prepared_entries, write_page)
        elif prefix is None:
            manifest = build_manifest(item_entries, write_page)
        else:
            manifest = self._append_manifest(
                namespace,
                thread_id,
                prefix,
                item_entries,
                write_page,
                verified=verified_ids,
            )
        normalized["_messages"] = {
            "state": message_state,
            "manifest": manifest,
            "payload_size_hint": prefix_size + payload_size,
        }
        return normalized

    def _history_stamp(self, namespace, thread_id, state_text):
        # Called inside the transaction that selected the state. total_changes
        # covers this connection, data_version covers other connections.
        return (
            self._conn,
            namespace,
            thread_id,
            _text_digest(state_text),
            self._conn.total_changes,
            self._data_version(),
        )

    def _take_admitted_items(self, namespace, thread_id, state_text):
        handoff = current_handoff.get()
        if handoff is None or not handoff.rows:
            return None
        rows, stamp = handoff.rows, handoff.stamp
        handoff.clear()
        if (
            not rows
            or not self._conn_can_reuse_history()
            or stamp != self._history_stamp(namespace, thread_id, state_text)
        ):
            return None

        # The same payload may occur more than once. Decode each occurrence into
        # its own mutable item and release the raw rows as we go.
        restored = []
        native = self._owns_decoded_items()
        while rows:
            text, item_id, validated = rows.pop()
            item = (
                decode_validated_frame(text).payload
                if native and validated and type(text) is bytes
                else self._deserialize_item(text)
            )
            item["item_id"] = item_id
            restored.append(item)
        return restored

    _native_handoff = _take_admitted_items

    def _denormalize_state(
        self,
        namespace: str,
        thread_id: str,
        state_text: str,
        *,
        needs_messages: Callable[[Mapping[str, Any]], bool] | None = None,
        capture: HistoryHandoff | None = None,
        prefix=None,
    ) -> Dict[str, Any]:
        steps = self._restore_steps(
            namespace,
            thread_id,
            state_text,
            needs_messages=needs_messages,
            capture=capture,
            **({"prefix": prefix} if prefix is not None else {}),
        )
        return next(state for state in steps if state is not None)

    def _verified_admission(self, namespace, thread_id, messages):
        """Reuse a completed writer's checks only inside this read snapshot."""
        history = self._history_for_thread(namespace, thread_id)
        return (
            history is not None
            and "item_entries" not in messages
            and messages.get("manifest") == history.manifest
            and self._owns_snapshot_write()
            and self._can_transfer_history()
            and self._can_track_archive()
            and self._current_archive(history.base) is not None
        )

    def _restore_steps(
        self,
        namespace,
        thread_id,
        state_text,
        *,
        needs_messages=None,
        capture=None,
        prefix=None,
        prevalidating=False,
    ) -> Iterator[dict[str, Any] | None]:
        """Yield after each decoded page, then return the reconstructed state."""
        state = self._deserialize(state_text)
        self._validate_checkpoint_envelope(state.get("_checkpoint"))

        normalized_messages = state.pop("_messages", None)
        if not isinstance(normalized_messages, Mapping):
            yield state
            return

        message_state = normalized_messages.get("state")
        if not isinstance(message_state, Mapping):
            raise ValueError("Checkpoint manifest is missing its message state")

        discard = needs_messages is not None and not needs_messages(state)
        if discard:
            yield from self._validate_admission(
                namespace,
                thread_id,
                state_text,
                capture,
                normalized_messages,
                state.get("status"),
                prevalidating,
            )
            yield state
            return

        restored = (
            self._take_admitted_items(namespace, thread_id, state_text)
            if needs_messages is None
            else None
        )
        if restored is None:
            # Walk parent links once and restore chronological order in place.
            entries = self._reverse_history_entries(
                namespace, thread_id, normalized_messages
            )
            items = iter(
                self._iter_message_items(
                    namespace, thread_id, entries, batch_size=MANIFEST_PAGE_SIZE
                )
            )
            restored = []
            while True:
                start = len(restored)
                restored.extend(islice(items, MANIFEST_PAGE_SIZE))
                if len(restored) - start < MANIFEST_PAGE_SIZE:
                    break
                yield None
            restored.reverse()
        # Only publish after the last page. A restarted read must never
        # inherit a digest from a discarded partial timeline.
        history = self._history_for_thread(namespace, thread_id)
        if (
            prefix is not None
            and history is not None
            and history.base.item_count == len(restored)
            and history.manifest == normalized_messages.get("manifest")
            and self._history_is_current(history)
        ):
            self._committed_history_digest(history.base, owner=prefix)
            archive = self._verified_archive
            prefix.restored_counts = (
                history.stream_format.counts
                if archive is not None and archive.base is history.base
                else None
            )
        elif prefix is not None and history is None:
            prefix.restore_token = self._remember_restored_manifest(
                namespace, thread_id, normalized_messages
            )
        state["messages"] = {**message_state, "items": restored}
        yield state

    _native_denormalize = _denormalize_state
    _native_restore_steps = _restore_steps

    def _remember_restored_manifest(self, namespace, thread_id, messages):
        manifest = messages.get("manifest")
        if (
            manifest is not None
            and manifest["count"] > MANIFEST_PAGE_SIZE
            and manifest.keys() == {"format", "count", "head"}
            and self._owns_snapshot_write()
            and self._can_track_archive()
        ):
            proof = messages.get("history_proof")
            if type(proof) is not str or len(proof) != _HISTORY_PROOF_LENGTH:
                proof = None
            self._restored_manifest = _RestoredManifest(
                namespace,
                thread_id,
                manifest,
                self._schema_version(),
                self._conn.total_changes,
                self._data_version(),
                proof,
                payload_size=_payload_size(messages),
            )
            token = _RestoreToken()
            self._restore_tokens[token] = self._restored_manifest
            return token
        return None

    def _validate_admission(
        self,
        namespace,
        thread_id,
        state_text,
        capture,
        messages,
        status,
        prevalidating,
    ) -> Iterator[None]:
        """Finish each validation query before yielding to the async reader."""
        if status not in {"completed", "interrupted"}:
            capture = None
        elif (capture is not None or prevalidating) and self._verified_admission(
            namespace, thread_id, messages
        ):
            # The Agent reads the payloads once, cooperatively, after admission.
            return
        if capture is not None and _payload_size(messages) >= capture.remaining:
            # Skip an impossible transfer, never the archive validation.
            capture.clear()
            capture = None
        entries = self._reverse_history_entries(namespace, thread_id, messages)
        for batch in self._item_batches(entries, MANIFEST_PAGE_SIZE):
            refs = self._batch_item_refs(namespace, thread_id, batch)
            self._validate_item_batch(namespace, thread_id, batch, refs, capture)
            if len(batch) == MANIFEST_PAGE_SIZE:
                yield None
        if capture is not None and capture.rows:
            capture.stamp = self._history_stamp(namespace, thread_id, state_text)

    def _needs_prevalidation(self, text, needs_messages):
        state = self._deserialize(text)
        messages = state.get("_messages")
        manifest = messages.get("manifest") if isinstance(messages, Mapping) else None
        count = manifest.get("count") if isinstance(manifest, Mapping) else None
        # Leave short histories on the bounded one-shot handoff path.
        return (
            type(count) is int
            and not HistoryHandoff.could_fit(count)
            and not needs_messages(state)
        )

    def _read_stamp(self, namespace, thread_id, text):
        return (self._history_stamp(namespace, thread_id, text), self._schema_version())

    @staticmethod
    def _checkpoint_query(namespace, thread_id, run_id):
        return (
            (_SELECT_LATEST_STATE, (namespace, thread_id))
            if run_id is None
            else (_SELECT_STATE, (namespace, thread_id, run_id))
        )

    @_locked
    def _load_agent_checkpoint(self, namespace, thread_id, run_id, prefix):
        """Capture the same private restore proof as the cooperative reader."""
        query, args = self._checkpoint_query(namespace, thread_id, run_id)
        if self._conn.in_transaction or not self._conn_can_reuse_history():
            prefix = None
        with self._read_snapshot():
            row = self._conn.execute(query, args).fetchone()
            if row is None:
                return None
            return self._denormalize_state(namespace, thread_id, row[0], prefix=prefix)

    async def _aload_checkpoint(  # noqa: C901 - transactional page loop
        self, namespace, thread_id, run_id=None, *, prevalidate=None, prefix=None
    ):
        """Release SQLite and the loop between pages."""
        query, args = self._checkpoint_query(namespace, thread_id, run_id)
        steps = stamp = None
        borrowed = self._lock._is_owned()
        try:
            while True:
                # A full commit may be running on an executor thread.
                if not self._lock.acquire(blocking=False):
                    await asyncio.sleep(_READ_RETRY_SECONDS)
                    continue
                try:
                    can_yield = (
                        not borrowed
                        and not self._conn.in_transaction
                        and self._conn_can_reuse_history()
                    )
                    with self._read_snapshot():
                        row = self._conn.execute(query, args).fetchone()
                        if row is None:
                            return None
                        current = (
                            self._read_stamp(namespace, thread_id, row[0])
                            if can_yield
                            else None
                        )
                        if current is None or (steps is not None and current != stamp):
                            # Discard partial progress before one regular read.
                            if steps is not None:
                                steps.close()
                            if prevalidate is not None:
                                return None
                            return self._denormalize_state(namespace, thread_id, row[0])
                        if steps is None:
                            stamp = current
                            if (
                                prevalidate is not None
                                and not self._needs_prevalidation(row[0], prevalidate)
                            ):
                                return None
                            steps = self._restore_steps(
                                namespace,
                                thread_id,
                                row[0],
                                needs_messages=prevalidate,
                                prefix=prefix,
                                prevalidating=prevalidate is not None,
                            )
                        result = next(steps)
                        if result is not None:
                            return stamp if prevalidate is not None else result
                finally:
                    self._lock.release()
                await asyncio.sleep(0)

        except BaseException:
            if steps is not None:
                steps.close()
            raise

    def _read_manifest_segment(
        self,
        namespace: str,
        thread_id: str,
        segment_ref: str,
    ) -> bytes:
        row = self._conn.execute(
            _SELECT_MANIFEST_SEGMENT,
            (namespace, thread_id, segment_ref),
        ).fetchone()
        if row is None:
            raise KeyError(segment_ref)
        return bytes(row[0])

    @staticmethod
    def _item_batches(entries, batch_size):
        iterator = iter(entries)
        while batch := list(islice(iterator, batch_size)):
            yield batch

    def _iter_message_items(
        self,
        namespace: str,
        thread_id: str,
        item_entries: Iterable[Any],
        *,
        batch_size: int = _ITEM_BATCH_SIZE,
    ) -> Iterator[Dict[str, Any]]:
        """Yield restored items while validating payloads in bounded batches.

        Fetch distinct payloads with one indexed query per batch. Decode
        each occurrence independently in manifest order so malformed data
        and wrong payload shapes fail as in the unbatched path. No full old
        timeline is accumulated.
        """
        owned = self._owns_decoded_items()
        decode_frame = None
        for batch in self._item_batches(item_entries, batch_size):
            refs = self._batch_item_refs(namespace, thread_id, batch)
            indexed = (
                self._indexed_texts(namespace, thread_id, refs)
                if len(refs) == len(batch) and len(refs) > 1
                else None
            )
            if indexed is None:
                item_text = self._fetch_item_texts(namespace, thread_id, refs)
                self._ensure_batch_refs_present(namespace, thread_id, refs, item_text)
                indexed = [item_text[entry["item_ref"]] for entry in batch]
                del item_text
            for index, entry in enumerate(batch):
                data = indexed[index]
                if owned and type(data) is bytes:
                    # The typed frame guarantees a fresh mapping. Bind lazily
                    # so JSON-only reads never build the MessagePack schema.
                    if decode_frame is None:
                        decode_frame = typed_item_decoder().decode
                    try:
                        payload = decode_frame(data).payload
                    except msgspec.ValidationError:
                        payload = decode_extended_item(data)
                else:
                    payload = self._decode_item_payload(
                        namespace, thread_id, entry["item_ref"], data
                    )
                indexed[index] = None
                del data
                yield restore_item_occurrence(payload, entry, owned=owned)

    def _indexed_texts(self, namespace, thread_id, refs):
        rows = self._item_rows(namespace, thread_id, refs, indexed=True)
        if rows is None:
            return None
        # SQL rows can arrive out of order. Check for gaps before decoding.
        texts = [None] * len(refs)
        for index, data in rows:
            texts[index] = data
        if None in texts:
            present = {ref for ref, data in zip(refs, texts) if data is not None}
            self._ensure_batch_refs_present(namespace, thread_id, refs, present)
        return texts

    _native_items = _iter_message_items

    @staticmethod
    def _entry_ref(namespace: str, thread_id: str, entry: Any) -> str:
        if type(entry) is not dict and not isinstance(entry, Mapping):
            raise ValueError("Checkpoint message entry is corrupted")
        item_ref = entry.get("item_ref")
        if not isinstance(item_ref, str) or not item_ref:
            raise _missing_item_error(namespace, thread_id, item_ref)
        return item_ref

    _native_entry_ref = _entry_ref

    def _batch_item_refs(
        self,
        namespace: str,
        thread_id: str,
        batch: List[Any],
    ) -> List[str]:
        # Deduplicate in first occurrence order before materializing the list.
        entry_ref = self._entry_ref
        if (
            _distinct_strings is not None
            and entry_ref is SQLiteCheckpointStore._native_entry_ref
        ):
            refs = _distinct_strings(batch, "item_ref")
            if refs is not None:
                return refs
        return list({entry_ref(namespace, thread_id, entry): None for entry in batch})

    def _fetch_item_texts(
        self,
        namespace: str,
        thread_id: str,
        refs: List[str],
    ) -> Dict[str, str | bytes]:
        return dict(self._item_rows(namespace, thread_id, refs))

    def _json_batch_rows(self, target, query, namespace, thread_id, refs):
        # Drive indexed lookups from the supplied positions. IN builds
        # another temporary index for multiple bound parameters.
        if len(refs) > 1 and self._has_json_each:
            keys = msgspec.json.encode(refs).decode()
            # Older SQLite JSON readers can truncate strings at embedded NULs.
            if r"\u0000" not in keys:
                try:
                    return target.execute(query, (keys, namespace, thread_id))
                except sqlite3.OperationalError as exc:
                    if str(exc) != "no such table: json_each":
                        raise
                    self._has_json_each = False
        return None

    def _item_rows(
        self, namespace: str, thread_id: str, refs: List[str], *, indexed=False
    ):
        rows = self._json_batch_rows(
            self._conn, _SELECT_ITEM_BATCH, namespace, thread_id, refs
        )
        if indexed:
            return rows
        if rows is not None:
            # json_each returns the original array index even across missing
            # rows. Reuse the manifest string instead of decoding it again.
            return ((refs[index], data) for index, data in rows)
        placeholders = ",".join("?" * len(refs))
        return self._conn.execute(
            "SELECT item_ref, item FROM checkpoint_message_items "  # noqa: S608 - only `?` placeholders
            f"WHERE namespace=? AND thread_id=? AND item_ref IN ({placeholders})",
            (namespace, thread_id, *refs),
        )

    _native_item_rows = _item_rows

    def _validate_guarded_rows(self, namespace, thread_id, refs):
        rows = self._json_batch_rows(
            self._conn, _SELECT_UNVERIFIED_ITEMS, namespace, thread_id, refs
        )
        if rows is None:
            return False
        missing = None
        for index, data in rows:
            if data is None:
                if missing is None or index < missing:
                    missing = index
            else:
                self._decode_item_payload(namespace, thread_id, refs[index], data)
        if missing is not None:
            raise _missing_item_error(namespace, thread_id, refs[missing])
        return True

    def _validate_indexed_batch(self, namespace, thread_id, refs, batch, capture):
        if (
            validate_indexed_items is None
            or (
                capture is not None
                and (
                    capture_indexed_items is None
                    or len(batch) != len(refs)
                    or type(batch) is not list
                )
            )
            or self._conn.row_factory is not None
            or getattr(self._item_rows, "__func__", None)
            is not SQLiteCheckpointStore._native_item_rows
        ):
            return False
        if capture is None and getattr(self._conn, "has_frame_guard", False):
            return self._validate_guarded_rows(namespace, thread_id, refs)
        rows = self._item_rows(namespace, thread_id, refs, indexed=True)
        if rows is None:
            return False

        def validate(index, data):
            self._decode_item_payload(namespace, thread_id, refs[index], data)
            return True

        if capture is None:
            missing = validate_indexed_items(rows, len(refs), validate)
        else:
            # Distinct references map one-to-one to manifest positions.
            missing, remaining, items = capture_indexed_items(
                rows, batch, validate, capture.remaining, _ENTRY_OVERHEAD
            )
            if not remaining:
                capture.clear()
            else:
                capture.remaining = remaining
                if capture.rows:
                    capture.rows.extend(items)
                else:
                    capture.rows = items
        if missing is not None:
            raise _missing_item_error(namespace, thread_id, refs[missing])
        return True

    @staticmethod
    def _ensure_batch_refs_present(
        namespace: str,
        thread_id: str,
        refs: List[str],
        item_text: Collection[str],
    ) -> None:
        # The scoped query returns only requested keys, once per primary key.
        if len(item_text) == len(refs):
            return
        for item_ref in refs:
            if item_ref not in item_text:
                raise _missing_item_error(namespace, thread_id, item_ref)

    def _decode_item_payload(
        self,
        namespace: str,
        thread_id: str,
        item_ref: str,
        text: str | bytes | None,
    ) -> Dict[str, Any]:
        payload = self._deserialize_item(text) if text is not None else None
        if type(payload) is not dict and not isinstance(payload, Mapping):
            raise _missing_item_error(namespace, thread_id, item_ref)
        return payload

    _native_payload = _decode_item_payload
    _native_deserializer = _deserialize_item
    _native_json = _deserialize

    def _owns_decoded_items(self):
        # The native decoder allocates a new dictionary for every occurrence,
        # including repeated references to the same payload within a page.
        return (
            type(self) is SQLiteCheckpointStore
            and getattr(self._decode_item_payload, "__func__", None)
            is SQLiteCheckpointStore._native_payload
            and getattr(self._deserialize_item, "__func__", None)
            is SQLiteCheckpointStore._native_deserializer
            and self._deserialize is SQLiteCheckpointStore._native_json
        )

    def _validate_item_batch(
        self, namespace, thread_id, batch, refs, capture: HistoryHandoff | None = None
    ) -> None:
        """Check each distinct payload once without rebuilding occurrences."""
        native = self._owns_decoded_items()
        remaining = capture.remaining if capture is not None else 0
        if native and self._validate_indexed_batch(
            namespace, thread_id, refs, batch, capture if remaining else None
        ):
            return
        found = set()
        pending = {}
        direct_limit = len(refs) if remaining and len(refs) == len(batch) else 0
        captured = 0
        # Let the loop replace text on the next fetch. Dropping it sooner can
        # make glibc release and reacquire the same large pages on every row.
        for ref, text in self._item_rows(namespace, thread_id, refs):
            # Validation discards the decoded object. Keep the regular decoder
            # for custom readers and any row the native guard cannot prove.
            if not native or not verified_item_frame(text):
                self._decode_item_payload(namespace, thread_id, ref, text)
            if remaining:
                # Transfer a unique, ordered prefix immediately. Only the
                # suffix after the first mismatch needs a second pass.
                if captured < direct_limit and ref == refs[captured]:
                    capture.add(text, batch[captured].get("item_id"), validated=native)
                    captured += 1
                    remaining = capture.remaining
                    continue
                direct_limit = 0
                # SQL order can differ from the manifest. Bound temporary rows
                # by payload size before charging every occurrence in add().
                remaining -= sys.getsizeof(text)
                if remaining <= 0:
                    pending.clear()
                    capture.clear()
                    remaining = 0
                else:
                    pending[ref] = text
            found.add(ref)
        self._ensure_batch_refs_present(
            namespace, thread_id, refs[captured:] if captured else refs, found
        )
        if capture is not None and pending:
            for entry in islice(batch, captured, None):
                capture.add(
                    pending[entry["item_ref"]], entry.get("item_id"), validated=native
                )
                if not capture.remaining:
                    break

    def _stored_manifest_entries(self, namespace, thread_id, messages):
        """Validate one batch at a time, yielding segmented entries newest first."""
        segmented = "manifest" in messages
        if segmented:
            entries = self._reverse_history_entries(namespace, thread_id, messages)
        else:
            # Legacy inline IDs depend on the original occurrence position.
            entries, _ = resolve_manifest_layout(messages)
        for batch in self._item_batches(entries, _ITEM_BATCH_SIZE):
            if segmented:
                # Fetch in chronological order within the batch. This avoids
                # keeping newer payload references live while decoding older rows.
                batch.reverse()
            refs = self._batch_item_refs(namespace, thread_id, batch)
            if not segmented and any(
                type(item.get("item_id")) is not str or not item["item_id"]
                for item in batch
            ):
                yield from self._iter_message_items(namespace, thread_id, batch)
                continue
            self._validate_item_batch(namespace, thread_id, batch, refs)
            yield from reversed(batch) if segmented else batch

    def _load_commit_envelope(
        self,
        namespace: str,
        thread_id: str,
        state_text: str,
    ) -> Dict[str, Any]:
        """Return only the previous envelope needed by a revision commit.

        ``_prepare_revision_state`` reads ``_checkpoint`` from the current state
        and inherits its branch, head and extensions. Hydrating the prior
        timeline into a full ``messages`` mapping is unnecessary, but its
        payloads are still validated in bounded batches so corruption cannot be
        published.
        """
        return self._commit_envelope_from_state(
            namespace,
            thread_id,
            self._deserialize(state_text),
        )

    def _commit_envelope_from_state(
        self,
        namespace: str,
        thread_id: str,
        state: Mapping[str, Any],
        *,
        collect_item_ids: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Validate prior payloads once and optionally collect occurrence ids."""
        self._validate_checkpoint_envelope(state.get("_checkpoint"))
        normalized_messages = state.get("_messages")
        if isinstance(normalized_messages, Mapping):
            item_entries = self._stored_manifest_entries(
                namespace, thread_id, normalized_messages
            )
            if not isinstance(normalized_messages.get("state"), Mapping):
                raise ValueError("Checkpoint manifest is missing its message state")
            for index, item in enumerate(item_entries):
                if collect_item_ids is not None:
                    item_id = item.get("item_id")
                    if not isinstance(item_id, str) or not item_id:
                        item_id = legacy_item_id(
                            namespace=namespace,
                            thread_id=thread_id,
                            index=index,
                            item=item,
                        )
                    collect_item_ids.append(item_id)
            if collect_item_ids is not None and "manifest" in normalized_messages:
                # Segments require explicit IDs. Reverse the collected IDs once
                # instead of fetching and decoding every page a second time.
                collect_item_ids.reverse()
        if "_checkpoint" not in state:
            return {}
        return {"_checkpoint": state["_checkpoint"]}

    @staticmethod
    def _item_ref(item: Any) -> str:
        return item_payload_ref(item)

    _native_item_ref = _item_ref

    def _list_live_refs(
        self, namespace: str, thread_id: str
    ) -> tuple[set[str], set[str]]:
        rows = self._conn.execute(
            "SELECT state FROM checkpoints WHERE namespace=? AND thread_id=?",
            (namespace, thread_id),
        ).fetchall()
        live_items: set[str] = set()
        live_segments: set[str] = set()
        seen_segments: set[str] = set()
        for row in rows:
            state = self._deserialize(row[0])
            messages = state.get("_messages")
            if not isinstance(messages, Mapping):
                continue
            item_entries, manifest = resolve_manifest_layout(messages)
            if not isinstance(messages.get("state"), Mapping):
                raise ValueError("Checkpoint manifest is missing its message state")
            if item_entries is not None:
                live_items.update(self._collect_entry_refs(item_entries))
            if manifest is None:
                continue
            for segment_ref, entries in iter_manifest_pages(
                manifest,
                lambda ref: self._read_manifest_segment(namespace, thread_id, ref),
            ):
                if segment_ref in seen_segments:
                    # The chain is content-addressed: a seen page implies all of
                    # its ancestors were already collected for another run.
                    break
                seen_segments.add(segment_ref)
                live_segments.add(segment_ref)
                live_items.update(self._collect_entry_refs(entries))
        return live_items, live_segments

    @staticmethod
    def _collect_entry_refs(entries: Iterable[Any]) -> set[str]:
        refs: set[str] = set()
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"Checkpoint message entry {index} is corrupted")
            item_ref = entry.get("item_ref")
            if not isinstance(item_ref, str) or not item_ref:
                raise ValueError(
                    f"Checkpoint message entry {index} is missing or corrupted"
                )
            refs.add(item_ref)
        return refs

    def _cleanup_orphaned_items(self, namespace: str, thread_id: str) -> None:
        live_items, live_segments = self._list_live_refs(namespace, thread_id)
        self._delete_unreachable(
            live_items,
            select_query=_SELECT_MESSAGE_ITEM_REFS,
            delete_query=_DELETE_MESSAGE_ITEMS_BY_REF,
            delete_all_query=_DELETE_ALL_MESSAGE_ITEMS,
            namespace=namespace,
            thread_id=thread_id,
        )
        self._delete_unreachable(
            live_segments,
            select_query=_SELECT_MANIFEST_SEGMENT_REFS,
            delete_query=_DELETE_MANIFEST_SEGMENTS_BY_REF,
            delete_all_query=_DELETE_ALL_MANIFEST_SEGMENTS,
            namespace=namespace,
            thread_id=thread_id,
        )

    def _delete_unreachable(
        self,
        live: set[str],
        *,
        select_query: str,
        delete_query: str,
        delete_all_query: str,
        namespace: str,
        thread_id: str,
    ) -> None:
        if not live:
            self._conn.execute(delete_all_query, (namespace, thread_id))
            return
        # Reachability has already been validated across every retained root.
        # Read only stored keys and finish the cursor before deleting from its
        # source table. Retain only garbage, rather than inserting the complete
        # live archive into a temporary table on every changed-head append.
        cursor = self._conn.execute(select_query, (namespace, thread_id))
        try:
            orphan_refs = [ref for (ref,) in cursor if ref not in live]
        finally:
            cursor.close()
        orphan_iterator = iter(orphan_refs)
        while batch := list(islice(orphan_iterator, _ITEM_BATCH_SIZE)):
            # Both query templates are fixed; only bound placeholders vary.
            placeholders = ",".join("?" for _ in batch)
            self._conn.execute(
                delete_query.format(placeholders=placeholders),
                (namespace, thread_id, *batch),
            )

    @staticmethod
    def _clear_queries(
        *,
        namespace: str | None,
        thread_id: str | None,
        older_than: float | None,
    ) -> tuple[str, str, List[Any]]:
        params: List[Any] = []
        if namespace is not None and thread_id is not None and older_than is not None:
            params.extend([namespace, thread_id, time.time() - older_than])
            return (
                "SELECT namespace, thread_id FROM checkpoints "
                "WHERE namespace=? AND thread_id=? AND updated_at < ?",
                "DELETE FROM checkpoints "
                "WHERE namespace=? AND thread_id=? AND updated_at < ?",
                params,
            )
        if namespace is not None and thread_id is not None:
            params.extend([namespace, thread_id])
            return (
                "SELECT namespace, thread_id FROM checkpoints "
                "WHERE namespace=? AND thread_id=?",
                "DELETE FROM checkpoints WHERE namespace=? AND thread_id=?",
                params,
            )
        if namespace is not None and older_than is not None:
            params.extend([namespace, time.time() - older_than])
            return (
                "SELECT namespace, thread_id FROM checkpoints "
                "WHERE namespace=? AND updated_at < ?",
                "DELETE FROM checkpoints WHERE namespace=? AND updated_at < ?",
                params,
            )
        if namespace is not None:
            params.append(namespace)
            return (
                "SELECT namespace, thread_id FROM checkpoints WHERE namespace=?",
                "DELETE FROM checkpoints WHERE namespace=?",
                params,
            )
        if thread_id is not None and older_than is not None:
            params.extend([thread_id, time.time() - older_than])
            return (
                "SELECT namespace, thread_id FROM checkpoints "
                "WHERE thread_id=? AND updated_at < ?",
                "DELETE FROM checkpoints WHERE thread_id=? AND updated_at < ?",
                params,
            )
        if thread_id is not None:
            params.append(thread_id)
            return (
                "SELECT namespace, thread_id FROM checkpoints WHERE thread_id=?",
                "DELETE FROM checkpoints WHERE thread_id=?",
                params,
            )
        if older_than is not None:
            params.append(time.time() - older_than)
            return (
                "SELECT namespace, thread_id FROM checkpoints WHERE updated_at < ?",
                "DELETE FROM checkpoints WHERE updated_at < ?",
                params,
            )
        return (
            "SELECT namespace, thread_id FROM checkpoints",
            "DELETE FROM checkpoints",
            params,
        )

    @_locked
    def save_state(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
        state: Mapping[str, Any],
    ) -> None:
        now = time.time()
        self._validate_checkpoint_envelope(state.get("_checkpoint"))
        cur = self._conn.cursor()
        try:
            # Reserve the writer before reading the old head so an independent
            # connection cannot replace that head while this snapshot is built.
            cur.execute("BEGIN IMMEDIATE")
            old_row = cur.execute(
                _SELECT_STATE, (namespace, thread_id, run_id)
            ).fetchone()
            normalized = self._normalize_state(
                namespace, thread_id, state, now, executor=cur
            )
            gc_segments = old_row is not None and replacement_needs_segment_gc(
                self._deserialize(old_row[0]), normalized
            )
            payload = self._serialize(normalized)
            status = state.get("status", "running")
            cur.execute(
                _UPSERT_STATE,
                (namespace, thread_id, run_id, status, payload, now, now),
            )
            if gc_segments:
                # Snapshot replacement: release segment heads that only the
                # replaced state referenced. New runs never take this path.
                self._cleanup_orphaned_items(namespace, thread_id)
            self._conn.commit()
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    @contextmanager
    def _read_snapshot(self) -> Iterator[None]:
        # State and item rows must come from one snapshot. Never commit or
        # roll back a transaction owned by the caller.
        started = not self._conn.in_transaction
        try:
            if started:
                self._conn.execute("BEGIN")
            yield
            if started:
                self._conn.commit()
        except BaseException as error:
            if started:
                self._rollback_preserving_error(error)
            raise

    @_locked
    def load_state(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
    ) -> Mapping[str, Any] | None:
        with self._read_snapshot():
            row = self._conn.execute(
                _SELECT_STATE,
                (namespace, thread_id, run_id),
            ).fetchone()
            return (
                None
                if row is None
                else self._denormalize_state(namespace, thread_id, row[0])
            )

    @_locked
    def has_run(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
    ) -> bool:
        row = self._conn.execute(
            _SELECT_RUN_EXISTS,
            (namespace, thread_id, run_id),
        ).fetchone()
        return row is not None

    @_locked
    def _load_latest_for_validation(
        self,
        namespace: str,
        thread_id: str,
        *,
        needs_messages: Callable[[Mapping[str, Any]], bool],
        capture: HistoryHandoff | None = None,
        proof=None,
    ) -> Mapping[str, Any] | None:
        """Validate admission and restore items only when run metadata requires them."""
        if self._conn.in_transaction:
            capture = proof = None
        with self._read_snapshot():
            row = self._conn.execute(
                _SELECT_LATEST_STATE, (namespace, thread_id)
            ).fetchone()
            if row is None:
                return None
            if (
                proof is not None
                and self._conn_can_reuse_history()
                and self._read_stamp(namespace, thread_id, row[0]) == proof
            ):
                state = self._deserialize(row[0])
                if not needs_messages(state):
                    state.pop("_messages", None)
                    return state
            return self._denormalize_state(
                namespace,
                thread_id,
                row[0],
                needs_messages=needs_messages,
                capture=capture,
            )

    @_locked
    def append_event(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
        event: Mapping[str, Any],
    ) -> None:
        now = time.time()
        event_type = event.get("event_type", "unknown")
        data = self._serialize(event)
        try:
            self._conn.execute(
                _INSERT_EVENT,
                (namespace, thread_id, run_id, event_type, now, data),
            )
            self._conn.commit()
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    @_locked
    def load_events(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
    ) -> List[Mapping[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT data FROM checkpoint_events
            WHERE namespace=? AND thread_id=? AND run_id=?
            ORDER BY id ASC
            """,
            (namespace, thread_id, run_id),
        ).fetchall()
        return [self._deserialize(r[0]) for r in rows if r[0]]

    async def _acommit_snapshot(self, *args, **kwargs) -> CheckpointCommit:
        """Join a detached Agent snapshot before allowing cancellation to escape."""
        # Once dispatched, COMMIT can succeed even after task cancellation.
        # Keep the caller alive until it can apply the revision and inbox ACKs.
        loop = asyncio.get_running_loop()
        work = loop.run_in_executor(
            None,
            contextvars.copy_context().run,
            partial(self._commit_snapshot, *args, copy_state=False, **kwargs),
        )
        return await self._join_write(work)

    @staticmethod
    async def _join_write(work):
        """Finish a dispatched write and let the caller publish its revision."""
        task = asyncio.current_task()
        cancelled = None
        while not work.done():
            try:
                await asyncio.wait((work,))
            except asyncio.CancelledError as exc:
                cancelled = exc
        result = work.result()
        if cancelled is not None and task is not None:
            task.cancel(*cancelled.args)
        return result

    def commit_state(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
        state: Mapping[str, Any],
        *,
        expected_revision: int | None = None,
        event: Mapping[str, Any] | None = None,
        branch_id: str | None = None,
        head_item_id: str | None = None,
        extension_state: Mapping[str, Any] | None = None,
    ) -> CheckpointCommit:
        return self._commit_snapshot(
            namespace,
            thread_id,
            run_id,
            state,
            expected_revision=expected_revision,
            event=event,
            branch_id=branch_id,
            head_item_id=head_item_id,
            extension_state=extension_state,
            copy_state=True,
        )

    @_locked
    def _commit_snapshot(
        self,
        namespace,
        thread_id,
        run_id,
        state,
        *,
        expected_revision,
        event,
        branch_id,
        head_item_id,
        extension_state,
        copy_state: bool,
        saved=None,
        restore_token=None,
    ) -> CheckpointCommit:
        now = time.time()
        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            row = cur.execute(_SELECT_STATE, (namespace, thread_id, run_id)).fetchone()
            current = (
                self._load_commit_envelope(namespace, thread_id, row[0]) if row else {}
            )
            committed, next_revision = self._prepare_revision_state(
                state,
                current,
                expected_revision=expected_revision,
                branch_id=branch_id,
                head_item_id=head_item_id,
                copy_state=copy_state,
                extension_state=extension_state,
            )
            plan = (
                self._plan_history_reuse(
                    namespace,
                    thread_id,
                    committed,
                    saved=saved,
                    restore_token=restore_token,
                )
                if row is None
                else _SnapshotPlan()
            )
            prefix, hash_state, window = plan.prefix, plan.digest, plan.window
            # A stale restore must rebuild the manifest and check every ID.
            # Existing payloads would only hit ON CONFLICT DO NOTHING.
            check_existing = (
                prefix is None
                and plan.entries is None
                and hash_state is not None
                and type(restore_token) is _RestoreToken
                and self._owns_snapshot_write()
                and self._can_track_archive()
            )
            normalized = self._normalize_state(
                namespace,
                thread_id,
                committed,
                now,
                executor=cur,
                **(
                    {"prefix": prefix, "prefix_size": plan.payload_size}
                    if prefix is not None
                    else {}
                ),
                **({"verified_ids": True} if window is not None else {}),
                **(
                    {"prepared_entries": plan.entries}
                    if plan.entries is not None
                    else {}
                ),
                **({"check_existing": True} if check_existing else {}),
            )
            del plan  # Release full manifest entries before writing the run record.
            _record_manifest_proof(normalized, hash_state)
            gc_segments = row is not None and replacement_needs_segment_gc(
                self._deserialize(row[0]), normalized
            )
            cur.execute(
                _UPSERT_STATE,
                (
                    namespace,
                    thread_id,
                    run_id,
                    committed.get("status", "running"),
                    self._serialize(normalized),
                    now,
                    now,
                ),
            )
            if gc_segments:
                self._cleanup_orphaned_items(namespace, thread_id)
            if event is not None:
                cur.execute(
                    _INSERT_EVENT,
                    (
                        namespace,
                        thread_id,
                        run_id,
                        event.get("event_type", "unknown"),
                        now,
                        self._serialize(event),
                    ),
                )
            cur.execute(
                "INSERT INTO checkpoint_commits VALUES (?, ?, ?, ?, ?, ?)",
                (
                    namespace,
                    thread_id,
                    run_id,
                    committed["_checkpoint"]["stream_id"],
                    next_revision,
                    self._serialize(
                        event
                        if event is not None
                        else {
                            "event_type": "checkpoint",
                            "status": committed.get("status"),
                        }
                    ),
                ),
            )
            commit_base = optional_snapshot_base(
                self.routing_id, namespace, thread_id, run_id, normalized
            )
            # Sample both counters while BEGIN IMMEDIATE still excludes other
            # writers. A failed commit must never publish its manifest.
            previous = self._last_history
            history = (
                _CommittedHistory(
                    commit_base,
                    normalized["_messages"]["manifest"],
                    hash_state,
                    self._conn.total_changes,
                    self._data_version(),
                    StreamFormat(
                        previous.stream_format.counts
                        if previous is not None and previous.manifest is prefix
                        else (0, 0)
                    ),
                    payload_size=_payload_size(normalized["_messages"]),
                )
                if hash_state is not None and commit_base is not None
                else None
            )
            archive = (
                self._capture_archive(commit_base, window)
                if history is not None
                else None
            )
            self._conn.commit()
            self._verified_archive = archive
            self._last_history = history
            return CheckpointCommit(
                next_revision,
                committed,
                committed["_checkpoint"]["branch_id"],
                committed["_checkpoint"]["head_item_id"],
                base=commit_base,
            )
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    # Freeze the original identity so a later class-level wrapper is honored.
    _agent_commit_implementation = commit_state
    _agent_async_snapshot = _acommit_snapshot
    _agent_snapshot_writer = _commit_snapshot
    _agent_normalizer = _normalize_state
    _agent_entry_writer = _store_message_entries

    def _owns_snapshot_write(self):
        """Only native snapshot writers guarantee an unmodified item list."""
        return (
            type(self) is SQLiteCheckpointStore
            and self.supports_agent_incremental
            and getattr(self._acommit_snapshot, "__func__", None)
            is SQLiteCheckpointStore._agent_async_snapshot
            and getattr(self._commit_snapshot, "__func__", None)
            is SQLiteCheckpointStore._agent_snapshot_writer
            and getattr(self._normalize_state, "__func__", None)
            is SQLiteCheckpointStore._agent_normalizer
            and getattr(self._store_message_entries, "__func__", None)
            is SQLiteCheckpointStore._agent_entry_writer
        )

    @_locked
    def fork_run(
        self,
        namespace: str,
        source_thread_id: str,
        source_run_id: str,
        *,
        target_thread_id: str,
        target_run_id: str,
        status: str | None = None,
        at_item_id: str | None = None,
        position: Literal["before", "at"] = "at",
    ) -> Mapping[str, Any]:
        cur = self._conn.cursor()
        try:
            # Keep source hydration and target publication in one transaction.
            cur.execute("BEGIN IMMEDIATE")
            row = cur.execute(
                _SELECT_STATE,
                (namespace, source_thread_id, source_run_id),
            ).fetchone()
            if row is None:
                raise ValueError(
                    f"Checkpoint run `{source_run_id}` not found in thread "
                    f"`{source_thread_id}`."
                )

            source_state = self._denormalize_state(
                namespace,
                source_thread_id,
                row[0],
            )
            target_row = cur.execute(
                _SELECT_STATE,
                (namespace, target_thread_id, target_run_id),
            ).fetchone()
            # Only the native reader supplies a private tree. Wrapped readers
            # can expose the source and still need the defensive copies.
            owned = (
                self._can_transfer_history()
                and getattr(self._denormalize_state, "__func__", None)
                is SQLiteCheckpointStore._native_denormalize
                and getattr(self._restore_steps, "__func__", None)
                is SQLiteCheckpointStore._native_restore_steps
            )
            state = self._prepare_fork_state(
                source_state,
                at_item_id=at_item_id,
                position=position,
                **({"_owned": True} if owned else {}),
            )
            if status is not None:
                state["status"] = status
            self._set_fork_metadata(
                state,
                namespace=namespace,
                source_thread_id=source_thread_id,
                source_run_id=source_run_id,
                target_thread_id=target_thread_id,
                target_run_id=target_run_id,
                at_item_id=at_item_id,
            )
            messages = state.get("messages")
            if isinstance(messages, dict):
                messages["thread_id"] = target_thread_id
            now = time.time()
            normalized = self._normalize_state(
                namespace,
                target_thread_id,
                state,
                now,
                executor=cur,
            )
            payload = self._serialize(normalized)
            gc_segments = target_row is not None and replacement_needs_segment_gc(
                self._deserialize(target_row[0]), normalized
            )
            cur.execute(
                _UPSERT_STATE,
                (
                    namespace,
                    target_thread_id,
                    target_run_id,
                    state.get("status", "running"),
                    payload,
                    now,
                    now,
                ),
            )
            if gc_segments:
                self._cleanup_orphaned_items(namespace, target_thread_id)
            self._conn.commit()
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

        loaded = self.load_state(namespace, target_thread_id, target_run_id)
        if loaded is None:
            raise ValueError(
                f"Forked checkpoint `{target_run_id}` could not be loaded."
            )
        return loaded

    @_locked
    def save_with_event(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
        state: Mapping[str, Any],
        event: Mapping[str, Any],
    ) -> None:
        now = time.time()
        status = state.get("status", "running")
        event_type = event.get("event_type", "unknown")
        event_data = self._serialize(event)

        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN IMMEDIATE")
            old_row = cur.execute(
                _SELECT_STATE, (namespace, thread_id, run_id)
            ).fetchone()
            normalized = self._normalize_state(
                namespace, thread_id, state, now, executor=cur
            )
            gc_segments = old_row is not None and replacement_needs_segment_gc(
                self._deserialize(old_row[0]), normalized
            )
            payload = self._serialize(normalized)
            cur.execute(
                _UPSERT_STATE,
                (namespace, thread_id, run_id, status, payload, now, now),
            )
            if gc_segments:
                self._cleanup_orphaned_items(namespace, thread_id)
            cur.execute(
                _INSERT_EVENT,
                (namespace, thread_id, run_id, event_type, now, event_data),
            )
            self._conn.commit()
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    @_locked
    def load_latest_run(
        self,
        namespace: str,
        thread_id: str,
    ) -> Mapping[str, Any] | None:
        with self._read_snapshot():
            return super().load_latest_run(namespace, thread_id)

    # As with commits, honor class-level wrappers installed after import.
    _agent_load_implementation = load_state
    _agent_latest_implementation = load_latest_run

    @_supports_chatml
    @_locked
    def load_history_page(
        self,
        namespace: str,
        thread_id: str,
        *,
        limit: int,
        at_item_id: str | None = None,
        _chatml: bool = False,
    ) -> HistoryPage:
        validate_history_window(limit, at_item_id)
        # Caller-owned transactions can roll back without changing the
        # connection's total_changes. Never use or publish positions there.
        reusable = (
            not self._conn.in_transaction
            and self._conn_can_reuse_history()
            and all(
                type(key) is str and len(key) <= _MAX_VERIFIED_ID_LENGTH
                for key in (namespace, thread_id, at_item_id)
                if key is not None
            )
        )
        with self._read_snapshot():
            return self._load_history_page(
                namespace, thread_id, limit, at_item_id, reusable, _chatml
            )

    def _load_history_page(
        self, namespace, thread_id, limit, at_item_id, reusable, chatml
    ):
        row = self._conn.execute(
            _SELECT_LATEST_STATE, (namespace, thread_id)
        ).fetchone()
        if row is None:
            return recent_history(history_before(iter(()), at_item_id), limit)
        state = self._deserialize(row[0])
        self._validate_checkpoint_envelope(state.get("_checkpoint"))
        messages = state.get("_messages")
        if not isinstance(messages, Mapping):
            return super().load_history_page(
                namespace, thread_id, limit=limit, at_item_id=at_item_id
            )
        restore = partial(self._restore_history_item, namespace, thread_id)
        restore_batch = None
        native = (
            self._conn.row_factory is None
            and self._owns_decoded_items()
            and getattr(self._restore_history_item, "__func__", None)
            is SQLiteCheckpointStore._native_history_item
            and self._entry_ref is SQLiteCheckpointStore._native_entry_ref
        )
        if native and limit >= _HISTORY_BATCH_THRESHOLD and self._has_json_each:
            restore_batch = partial(self._restore_history_batch, namespace, thread_id)
        if reusable and "manifest" in messages:
            _, manifest = resolve_manifest_layout(messages)
            return self._history_positions.read(
                self._read_stamp(namespace, thread_id, row[0]),
                manifest,
                partial(self._read_manifest_segment, namespace, thread_id),
                restore,
                limit,
                at_item_id,
                restore_batch=restore_batch,
                skip_turns=chatml and native,
                reuse_segments=(
                    native
                    and getattr(self._restore_history_batch, "__func__", None)
                    is SQLiteCheckpointStore._native_history_batch
                ),
            )
        refs = self._reverse_history_entries(namespace, thread_id, messages)
        return recent_history(
            history_before(refs, at_item_id),
            limit,
            restore=restore,
            restore_batch=restore_batch,
            skip_turns=chatml and native,
        )

    def _restore_history_batch(self, namespace, thread_id, batch):
        # Preserve occurrences, including repeated references. Consume the
        # cursor directly instead of buffering all the raw payloads.
        refs = [self._entry_ref(namespace, thread_id, entry) for entry in batch]
        rows = self._json_batch_rows(
            self._conn, _SELECT_HISTORY_BATCH, namespace, thread_id, refs
        )
        decode_frame = None
        for index, entry in enumerate(batch):
            if rows is not None:
                position, data = next(rows, (None, None))
                if position != index:
                    # A gap or different query order requires individual
                    # lookups from this point, in manifest order.
                    rows = None
                elif data is not None:
                    # Batch admission requires the unmodified native decoder.
                    # Bind once per cursor, and only for binary rows.
                    if type(data) is bytes:
                        if decode_frame is None:
                            decode_frame = typed_item_decoder().decode
                        try:
                            payload = decode_frame(data).payload
                        except msgspec.ValidationError:
                            payload = decode_extended_item(data)
                    else:
                        payload = self._decode_item_payload(
                            namespace, thread_id, refs[index], data
                        )
                    del data
                    yield restore_item_occurrence(payload, entry, owned=True)
                    continue
            yield self._restore_history_item(namespace, thread_id, entry)

    _native_history_batch = _restore_history_batch

    def _restore_history_item(self, namespace, thread_id, entry):
        # A turn may contain one item or many large tool results. Look up
        # only requested occurrences within the surrounding read snapshot.
        ref = self._entry_ref(namespace, thread_id, entry)
        row = self._conn.execute(
            _SELECT_MESSAGE_ITEM, (namespace, thread_id, ref)
        ).fetchone()
        payload = self._decode_item_payload(
            namespace, thread_id, ref, row[0] if row is not None else None
        )
        return restore_item_occurrence(payload, entry)

    _native_history_item = _restore_history_item

    def _reverse_history_entries(self, namespace, thread_id, messages):
        inline, manifest = resolve_manifest_layout(messages)
        if inline is not None:
            yield from reversed(inline)
            return
        for _, entries in iter_manifest_pages(
            manifest, lambda ref: self._read_manifest_segment(namespace, thread_id, ref)
        ):
            yield from reversed(entries)

    @_locked
    def load_latest_runtime(self, namespace: str, thread_id: str) -> Mapping[str, Any]:
        row = self._conn.execute(
            _SELECT_LATEST_STATE, (namespace, thread_id)
        ).fetchone()
        if row is None:
            return {}
        state = self._deserialize(row[0])
        self._validate_checkpoint_envelope(state.get("_checkpoint"))
        return state.get("runtime", {})

    @_locked
    def list_runs(
        self,
        namespace: str,
        thread_id: str,
        *,
        status: str | None = None,
        limit: int | None = None,
    ) -> List[Mapping[str, Any]]:
        query = (
            "SELECT run_id, status, updated_at FROM checkpoints "
            "WHERE namespace=? AND thread_id=?"
        )
        params: List[Any] = [namespace, thread_id]
        if status is not None:
            query += " AND status=?"
            params.append(status)
        query += " ORDER BY updated_at DESC"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)

        rows = self._conn.execute(query, tuple(params)).fetchall()
        return [{"run_id": r[0], "status": r[1], "updated_at": r[2]} for r in rows]

    _agent_list_implementation = list_runs

    @_locked
    def delete_run(
        self,
        namespace: str,
        thread_id: str,
        run_id: str,
    ) -> bool:
        try:
            deleted = self._conn.execute(
                _DELETE_RUN,
                (namespace, thread_id, run_id),
            ).rowcount
            self._cleanup_orphaned_items(namespace, thread_id)
            self._conn.commit()
            return bool(deleted)
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    @_locked
    def collect_garbage(self, namespace: str, thread_id: str) -> None:
        """Delete payloads and pages unreachable from any run in the thread.

        Appends only drop the partial head page they rewrite,
        so a full reachability sweep is never paid per checkpoint. Garbage left
        by crashes or external writes is reclaimed here, by full replacements,
        ``delete_run`` and ``clear``. The sweep is atomic.
        """
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            self._cleanup_orphaned_items(namespace, thread_id)
            self._conn.commit()
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    @_locked
    def clear(
        self,
        namespace: str | None = None,
        thread_id: str | None = None,
        *,
        older_than: float | None = None,
    ) -> int:
        select_query, delete_query, params = self._clear_queries(
            namespace=namespace,
            thread_id=thread_id,
            older_than=older_than,
        )

        try:
            affected_threads = self._conn.execute(
                select_query, tuple(params)
            ).fetchall()
            deleted = self._conn.execute(delete_query, tuple(params)).rowcount
            for ns, tid in set(affected_threads):
                self._cleanup_orphaned_items(ns, tid)
            self._conn.commit()
            return deleted or 0
        except BaseException as error:
            self._rollback_preserving_error(error)
            raise

    def close(self) -> None:
        """Drain accepted appends before closing, without holding their lock."""
        with self._writer_guard:
            writer = self._writer_thread
            if writer is current_thread():
                raise RuntimeError("Cannot close SQLiteCheckpointStore from its writer")
            if writer is not None and writer.is_alive() and self._lock._is_owned():
                raise RuntimeError(
                    "Cannot drain SQLiteCheckpointStore while holding its lock"
                )
            if not self._writer_closed:
                self._writer_closed = True
                if writer is not None:
                    self._writer_queue.put(None)
        # The writer needs _lock to publish accepted jobs. Joining it while
        # owning that lock would deadlock shutdown against the pending append.
        if writer is not None:
            writer.join()
        with self._lock:
            self._history_positions = HistoryPositions()
            self._conn.close()
