"""Local SQLite checkpoint for migration resume, retries, and stale recovery.

The checkpoint is intentionally local-only. It never touches the read-only
source SQLite database and never adds staging/audit tables to PostgreSQL.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

STATUS_PENDING = "PENDING"
STATUS_PROCESSING = "PROCESSING"
STATUS_MIGRATED = "MIGRATED"
STATUS_NO_MATCH = "NO_MATCH"
STATUS_FAILED = "FAILED"

CHECKPOINT_STATUSES = (
    STATUS_PENDING,
    STATUS_PROCESSING,
    STATUS_MIGRATED,
    STATUS_NO_MATCH,
    STATUS_FAILED,
)
TERMINAL_STATUSES = frozenset({STATUS_MIGRATED, STATUS_NO_MATCH})

_LEGACY_STATUS_MAP = {
    "migrated": STATUS_MIGRATED,
    "no_match": STATUS_NO_MATCH,
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS migration_checkpoint (
    navidrome_track_id    TEXT PRIMARY KEY,
    local_track_id        INTEGER,
    status                TEXT NOT NULL CHECK (
        status IN ('PENDING', 'PROCESSING', 'MIGRATED', 'NO_MATCH', 'FAILED')
    ),
    processing_attempts   INTEGER NOT NULL DEFAULT 0,
    processing_started_at TEXT,
    last_processed_at     TEXT,
    next_retry_at         TEXT,
    primary_mbid          TEXT,
    reason                TEXT,
    error_code            TEXT,
    error_message         TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_migration_checkpoint_status
    ON migration_checkpoint (status, next_retry_at);
"""


class CheckpointError(RuntimeError):
    """Raised when the local checkpoint cannot be opened or updated."""


@dataclass(frozen=True)
class CheckpointSelection:
    """Checkpoint state relevant to the next ordered selection pass."""

    excluded_ids: tuple[str, ...]
    terminal: int
    retry_exhausted: int
    cooldown: int
    processing: int
    retryable: int = 0

    @property
    def total_skipped(self) -> int:
        return len(self.excluded_ids)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _now_iso(now: datetime | None = None) -> str:
    return (now or _utc_now()).isoformat()


def _looks_like_sqlite(path: Path) -> bool:
    if not path.is_file():
        return True
    try:
        if path.stat().st_size == 0:
            return True
        with path.open("rb") as handle:
            return handle.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


class CheckpointStore:
    """SQLite-backed migration state for one worker process."""

    def __init__(
        self,
        path: str | Path,
        *,
        legacy_jsonl_path: str | Path | None = None,
    ) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if not _looks_like_sqlite(self.path):
            raise CheckpointError(
                f"Checkpoint path is not a SQLite database: {self.path}. "
                "Use a .sqlite3 path; legacy JSONL checkpoints are imported "
                "from the default <temp>/migration_checkpoint.jsonl file."
            )

        try:
            self._conn = sqlite3.connect(str(self.path), timeout=30.0)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA busy_timeout = 30000")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
        except sqlite3.Error as exc:
            raise CheckpointError(f"Unable to open checkpoint {self.path}: {exc}") from exc

        if legacy_jsonl_path is not None:
            self.import_legacy_jsonl(legacy_jsonl_path)

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "CheckpointStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def get(self, navidrome_track_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM migration_checkpoint WHERE navidrome_track_id = ?",
            (str(navidrome_track_id),),
        ).fetchone()
        return dict(row) if row is not None else None

    def import_legacy_jsonl(self, path: str | Path) -> int:
        """Import terminal statuses from the old append-only JSONL file."""
        legacy_path = Path(path).expanduser()
        if not legacy_path.is_file():
            return 0

        latest: dict[str, dict[str, Any]] = {}
        try:
            lines = legacy_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise CheckpointError(f"Unable to read legacy checkpoint {legacy_path}: {exc}") from exc

        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            track_id = record.get("navidrome_track_id")
            status = _LEGACY_STATUS_MAP.get(str(record.get("status")))
            if track_id and status:
                latest[str(track_id)] = {
                    "status": status,
                    "local_track_id": record.get("local_id"),
                    "primary_mbid": record.get("primary_mbid"),
                }

        now = _now_iso()
        imported = 0
        with self._conn:
            for track_id, record in latest.items():
                cursor = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO migration_checkpoint (
                        navidrome_track_id, local_track_id, status,
                        processing_attempts, primary_mbid, created_at, updated_at
                    ) VALUES (?, ?, ?, 0, ?, ?, ?)
                    """,
                    (
                        track_id,
                        record["local_track_id"],
                        record["status"],
                        record["primary_mbid"],
                        now,
                        now,
                    ),
                )
                imported += cursor.rowcount
        return imported

    def recover_stale_processing(
        self,
        max_age_seconds: int,
        *,
        now: datetime | None = None,
    ) -> int:
        if max_age_seconds <= 0:
            raise CheckpointError("max_age_seconds must be positive")

        moment = now or _utc_now()
        cutoff = (moment - timedelta(seconds=max_age_seconds)).isoformat()
        now_iso = moment.isoformat()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE migration_checkpoint
                SET status = 'PENDING',
                    processing_started_at = NULL,
                    updated_at = ?
                WHERE status = 'PROCESSING'
                  AND processing_started_at IS NOT NULL
                  AND processing_started_at <= ?
                """,
                (now_iso, cutoff),
            )
            return cursor.rowcount

    def selection_state(
        self,
        *,
        max_retries: int,
        now: datetime | None = None,
    ) -> CheckpointSelection:
        if max_retries < 0:
            raise CheckpointError("max_retries must be >= 0")

        now_iso = _now_iso(now)
        rows = self._conn.execute(
            """
            SELECT navidrome_track_id, status, processing_attempts, next_retry_at
            FROM migration_checkpoint
            """
        ).fetchall()

        excluded: list[str] = []
        terminal = 0
        retry_exhausted = 0
        cooldown = 0
        processing = 0
        retryable = 0

        for row in rows:
            track_id = str(row["navidrome_track_id"])
            status = str(row["status"])
            attempts = int(row["processing_attempts"] or 0)
            next_retry_at = row["next_retry_at"]

            if status in TERMINAL_STATUSES:
                excluded.append(track_id)
                terminal += 1
            elif status == STATUS_PROCESSING:
                excluded.append(track_id)
                processing += 1
            elif status == STATUS_FAILED:
                if attempts >= max_retries:
                    excluded.append(track_id)
                    retry_exhausted += 1
                else:
                    retryable += 1
                    if next_retry_at and str(next_retry_at) > now_iso:
                        excluded.append(track_id)
                        cooldown += 1

        return CheckpointSelection(
            excluded_ids=tuple(excluded),
            terminal=terminal,
            retry_exhausted=retry_exhausted,
            cooldown=cooldown,
            processing=processing,
            retryable=retryable,
        )

    def mark_processing(
        self,
        navidrome_track_id: str,
        local_track_id: int | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        now_iso = _now_iso(now)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO migration_checkpoint (
                    navidrome_track_id, local_track_id, status,
                    processing_attempts, processing_started_at,
                    created_at, updated_at
                ) VALUES (?, ?, 'PROCESSING', 0, ?, ?, ?)
                ON CONFLICT (navidrome_track_id) DO UPDATE SET
                    local_track_id = EXCLUDED.local_track_id,
                    status = 'PROCESSING',
                    processing_started_at = EXCLUDED.processing_started_at,
                    last_processed_at = NULL,
                    next_retry_at = NULL,
                    primary_mbid = NULL,
                    reason = NULL,
                    error_code = NULL,
                    error_message = NULL,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    str(navidrome_track_id),
                    local_track_id,
                    now_iso,
                    now_iso,
                    now_iso,
                ),
            )

    def mark_migrated(
        self,
        navidrome_track_id: str,
        primary_mbid: str | None = None,
        local_track_id: int | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        now_iso = _now_iso(now)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO migration_checkpoint (
                    navidrome_track_id, local_track_id, status,
                    processing_attempts, last_processed_at, primary_mbid,
                    created_at, updated_at
                ) VALUES (?, ?, 'MIGRATED', 0, ?, ?, ?, ?)
                ON CONFLICT (navidrome_track_id) DO UPDATE SET
                    local_track_id = EXCLUDED.local_track_id,
                    status = 'MIGRATED',
                    processing_started_at = NULL,
                    last_processed_at = EXCLUDED.last_processed_at,
                    next_retry_at = NULL,
                    primary_mbid = EXCLUDED.primary_mbid,
                    reason = NULL,
                    error_code = NULL,
                    error_message = NULL,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    str(navidrome_track_id),
                    local_track_id,
                    now_iso,
                    primary_mbid,
                    now_iso,
                    now_iso,
                ),
            )

    def mark_no_match(
        self,
        navidrome_track_id: str,
        reason: str | None = None,
        local_track_id: int | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        now_iso = _now_iso(now)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO migration_checkpoint (
                    navidrome_track_id, local_track_id, status,
                    processing_attempts, last_processed_at, reason,
                    created_at, updated_at
                ) VALUES (?, ?, 'NO_MATCH', 0, ?, ?, ?, ?)
                ON CONFLICT (navidrome_track_id) DO UPDATE SET
                    local_track_id = EXCLUDED.local_track_id,
                    status = 'NO_MATCH',
                    processing_started_at = NULL,
                    last_processed_at = EXCLUDED.last_processed_at,
                    next_retry_at = NULL,
                    primary_mbid = NULL,
                    reason = EXCLUDED.reason,
                    error_code = NULL,
                    error_message = NULL,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    str(navidrome_track_id),
                    local_track_id,
                    now_iso,
                    reason,
                    now_iso,
                    now_iso,
                ),
            )

    def mark_failed(
        self,
        navidrome_track_id: str,
        error_message: str,
        retry_after_seconds: int,
        *,
        error_code: str | None = None,
        local_track_id: int | None = None,
        now: datetime | None = None,
    ) -> None:
        if retry_after_seconds < 0:
            raise CheckpointError("retry_after_seconds must be >= 0")

        moment = now or _utc_now()
        now_iso = moment.isoformat()
        retry_at = (moment + timedelta(seconds=retry_after_seconds)).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO migration_checkpoint (
                    navidrome_track_id, local_track_id, status,
                    processing_attempts, processing_started_at,
                    next_retry_at, error_code, error_message,
                    created_at, updated_at
                ) VALUES (?, ?, 'FAILED', 1, NULL, ?, ?, ?, ?, ?)
                ON CONFLICT (navidrome_track_id) DO UPDATE SET
                    local_track_id = EXCLUDED.local_track_id,
                    status = 'FAILED',
                    processing_attempts = migration_checkpoint.processing_attempts + 1,
                    processing_started_at = NULL,
                    next_retry_at = EXCLUDED.next_retry_at,
                    primary_mbid = NULL,
                    reason = NULL,
                    error_code = EXCLUDED.error_code,
                    error_message = EXCLUDED.error_message,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    str(navidrome_track_id),
                    local_track_id,
                    retry_at,
                    error_code,
                    error_message,
                    now_iso,
                    now_iso,
                ),
            )

    def reset_pending(
        self,
        navidrome_track_id: str,
        *,
        now: datetime | None = None,
    ) -> None:
        now_iso = _now_iso(now)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO migration_checkpoint (
                    navidrome_track_id, status, processing_attempts,
                    created_at, updated_at
                ) VALUES (?, 'PENDING', 0, ?, ?)
                ON CONFLICT (navidrome_track_id) DO UPDATE SET
                    status = 'PENDING',
                    processing_started_at = NULL,
                    last_processed_at = NULL,
                    next_retry_at = NULL,
                    primary_mbid = NULL,
                    reason = NULL,
                    error_code = NULL,
                    error_message = NULL,
                    updated_at = EXCLUDED.updated_at
                """,
                (str(navidrome_track_id), now_iso, now_iso),
            )


def open_checkpoint(
    path: str | Path,
    *,
    legacy_jsonl_path: str | Path | None = None,
) -> CheckpointStore:
    """Open or create a SQLite checkpoint store."""
    return CheckpointStore(path, legacy_jsonl_path=legacy_jsonl_path)


__all__ = [
    "CHECKPOINT_STATUSES",
    "CheckpointError",
    "CheckpointSelection",
    "CheckpointStore",
    "STATUS_FAILED",
    "STATUS_MIGRATED",
    "STATUS_NO_MATCH",
    "STATUS_PENDING",
    "STATUS_PROCESSING",
    "TERMINAL_STATUSES",
    "open_checkpoint",
]
