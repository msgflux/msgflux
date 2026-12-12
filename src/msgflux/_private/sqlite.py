"""Shared SQLite file and statement helpers."""

import os
import sqlite3
from contextlib import suppress
from pathlib import Path

_MAX_CACHED_PAYLOAD_CHARS = 32 * 1024


def execute_guarded_write(
    connection: sqlite3.Connection, sql: str, params: tuple, *, payload_chars: int
) -> int:
    """Execute a write that affects zero rows when all parameters are NULL.

    INSERT callers must guard their SELECT with WHERE ?1 IS NOT NULL.
    UPDATE callers must match the key by equality with a bound parameter.
    """
    try:
        return connection.execute(sql, params).rowcount
    finally:
        # A cached statement can retain its last bindings even after a failed
        # write. Rebind large payloads without masking errors or opening a
        # new transaction if SQLite already rolled back.
        if payload_chars > _MAX_CACHED_PAYLOAD_CHARS and connection.in_transaction:
            with suppress(sqlite3.Error):
                connection.execute(sql, (None,) * len(params))


def prepare_sqlite_file(path: str | os.PathLike[str]) -> None:
    """Create a missing database privately, preserving existing file permissions."""
    filename = os.fspath(path)
    if filename in ("", ":memory:"):
        return
    # SQLite accepts a trailing separator on a database filename. Strip it
    # without resolving symlinks or parent components before precreation.
    filename = os.fspath(Path(filename))
    try:
        try:
            descriptor = os.open(filename, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return
        try:
            # Restore owner access if umask removed it, so SQLite can reopen
            # the file we just created. Existing files never reach this step.
            if hasattr(os, "fchmod"):
                os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)
    except OSError as error:
        # Keep the adapters' SQLite error contract and retain the OS cause.
        failure = sqlite3.OperationalError("unable to open database file")
        failure.sqlite_errorcode = sqlite3.SQLITE_CANTOPEN
        failure.sqlite_errorname = "SQLITE_CANTOPEN"
        raise failure from error
