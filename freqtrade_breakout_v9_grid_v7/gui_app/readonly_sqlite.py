"""Close read-only SQLite connections promptly after GUI ledger queries."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Iterator


@contextmanager
def open_readonly_sqlite(path: Path, *, timeout: float = 2.0) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(
        f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=timeout
    )
    try:
        yield connection
    finally:
        # sqlite3.Connection.__exit__ only commits or rolls back. It does not
        # close the connection, and GUI refreshes otherwise retain file handles
        # until cyclic garbage collection happens.
        connection.close()
