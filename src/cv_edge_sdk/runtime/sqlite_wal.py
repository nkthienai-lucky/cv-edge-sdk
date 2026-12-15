"""Thread-safe SQLite WAL connection wrapper for edge runtime storage."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from cv_edge_sdk.observability.errors import AppError, ErrorRegistry


class SQLiteWalConnection:
    """Thread-safe SQLite wrapper configuring WAL mode, busy_timeout, and RLock transactions."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        busy_timeout_ms: int = 5000,
        synchronous: str = "NORMAL",
        foreign_keys: bool = False,
        temp_store: str = "MEMORY",
        mmap_size_bytes: int = 67_108_864,
        cache_size_kib: int = 16_384,
        wal_autocheckpoint: int = 1000,
        row_factory: Any = None,
        registry: ErrorRegistry | None = None,
    ) -> None:
        self._raw_path = str(db_path)
        self._is_uri = self._raw_path.startswith("file:")
        self._is_memory = (
            self._raw_path == ":memory:"
            or self._raw_path.startswith("file::memory:")
            or "mode=memory" in self._raw_path
        )
        self._registry = registry
        self._lock = threading.RLock()
        self._tx_depth = 0
        self._closed = False

        if not self._is_memory and not self._is_uri:
            Path(self._raw_path).parent.mkdir(parents=True, exist_ok=True)

        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(
                self._raw_path,
                isolation_level=None,
                check_same_thread=False,
                uri=self._is_uri,
            )
            if row_factory is not None:
                conn.row_factory = row_factory
            if not self._is_memory:
                conn.execute("PRAGMA journal_mode=WAL")
                if int(mmap_size_bytes) > 0:
                    conn.execute(f"PRAGMA mmap_size={int(mmap_size_bytes)}")
                conn.execute(f"PRAGMA wal_autocheckpoint={int(wal_autocheckpoint)}")
            conn.execute(f"PRAGMA synchronous={synchronous}")
            conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
            conn.execute(f"PRAGMA temp_store={temp_store}")
            if int(cache_size_kib) > 0:
                conn.execute(f"PRAGMA cache_size=-{int(cache_size_kib)}")
            conn.execute(f"PRAGMA foreign_keys={'ON' if foreign_keys else 'OFF'}")
            self._conn = conn
        except sqlite3.Error as exc:
            if conn is not None:
                conn.close()
            raise AppError(
                "CV_API_001",
                f"Failed to initialize SQLite connection ({self._raw_path}): {exc}",
                registry=self._registry,
            ) from exc

    @property
    def connection(self) -> sqlite3.Connection:
        """Return underlying sqlite3 Connection."""
        return self._conn

    @property
    def lock(self) -> threading.RLock:
        """Return synchronization RLock."""
        return self._lock

    def _ensure_open(self) -> sqlite3.Connection:
        if self._closed:
            raise AppError(
                "CV_API_001",
                "SQLiteWalConnection is closed",
                registry=self._registry,
            )
        return self._conn

    def query_journal_mode(self) -> str:
        """Return active SQLite journal_mode pragma."""
        row = self.fetchone("PRAGMA journal_mode")
        return str(row[0]).lower() if row else ""

    def checkpoint(
        self, mode: Literal["PASSIVE", "FULL", "RESTART", "TRUNCATE"] = "PASSIVE"
    ) -> tuple[int, int, int]:
        """Trigger a WAL checkpoint returning (busy, log_frames, checkpointed_frames)."""
        mode_u = str(mode).upper()
        if mode_u not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            raise AppError(
                "CV_API_001",
                f"Invalid WAL checkpoint mode: {mode!r}",
                registry=self._registry,
            )
        row = self.fetchone(f"PRAGMA wal_checkpoint({mode_u})")
        if not row or len(row) < 3:
            return (0, 0, 0)
        return (int(row[0]), int(row[1]), int(row[2]))

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            conn = self._ensure_open()
            try:
                return conn.execute(sql, params)
            except sqlite3.Error as exc:
                raise AppError(
                    "CV_API_001",
                    f"SQLite execute failed: {exc}",
                    registry=self._registry,
                ) from exc

    def executemany(self, sql: str, seq_of_params: Sequence[Sequence[Any]]) -> sqlite3.Cursor:
        with self._lock:
            conn = self._ensure_open()
            try:
                return conn.executemany(sql, seq_of_params)
            except sqlite3.Error as exc:
                raise AppError(
                    "CV_API_001",
                    f"SQLite executemany failed: {exc}",
                    registry=self._registry,
                ) from exc

    def executescript(self, sql_script: str) -> sqlite3.Cursor:
        with self._lock:
            conn = self._ensure_open()
            try:
                return conn.executescript(sql_script)
            except sqlite3.Error as exc:
                raise AppError(
                    "CV_API_001",
                    f"SQLite executescript failed: {exc}",
                    registry=self._registry,
                ) from exc

    def fetchall(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            cur = self.execute(sql, params)
            return list(cur.fetchall())

    def fetchone(self, sql: str, params: Sequence[Any] = ()) -> tuple[Any, ...] | None:
        with self._lock:
            cur = self.execute(sql, params)
            row = cur.fetchone()
            return tuple(row) if row is not None else None

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Execute block inside an atomic IMMEDIATE transaction or nested SAVEPOINT."""
        with self._lock:
            conn = self._ensure_open()
            depth = self._tx_depth
            self._tx_depth += 1
            sp_name = f"sp_{depth}"
            try:
                if depth == 0:
                    conn.execute("BEGIN IMMEDIATE")
                else:
                    conn.execute(f"SAVEPOINT {sp_name}")
            except sqlite3.Error as exc:
                self._tx_depth -= 1
                raise AppError(
                    "CV_API_001",
                    f"SQLite transaction begin failed: {exc}",
                    registry=self._registry,
                ) from exc

            try:
                yield
            except BaseException:
                try:
                    if depth == 0:
                        conn.execute("ROLLBACK")
                    else:
                        conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                        conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                except sqlite3.Error:
                    pass
                self._tx_depth -= 1
                raise

            try:
                if depth == 0:
                    conn.execute("COMMIT")
                else:
                    conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            except sqlite3.Error as exc:
                raise AppError(
                    "CV_API_001",
                    f"SQLite transaction commit failed: {exc}",
                    registry=self._registry,
                ) from exc
            finally:
                self._tx_depth -= 1

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
