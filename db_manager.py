from __future__ import annotations

import json
import sqlite3
import struct
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Generator, Iterable, Sequence


class TrackStatus(str, Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def serialize_float32_vector(values: Sequence[float]) -> tuple[bytes, int]:
    if len(values) == 0:
        raise ValueError("values must not be empty")
    packed = struct.pack(f"<{len(values)}f", *[float(v) for v in values])
    return packed, len(values)


def deserialize_float32_vector(blob: bytes, dim: int) -> list[float]:
    if dim <= 0:
        raise ValueError("dim must be positive")
    expected = dim * 4
    if len(blob) != expected:
        raise ValueError(f"blob size mismatch: expected {expected} bytes, got {len(blob)}")
    return list(struct.unpack(f"<{dim}f", blob))


def serialize_float32_matrix(values: Sequence[Sequence[float]]) -> tuple[bytes, int, int]:
    if len(values) == 0:
        raise ValueError("values must not be empty")

    frames = len(values)
    frame_dim = len(values[0])
    if frame_dim == 0:
        raise ValueError("frame vectors must not be empty")

    flat: list[float] = []
    for row in values:
        if len(row) != frame_dim:
            raise ValueError("matrix rows must have a consistent length")
        flat.extend(float(v) for v in row)

    packed = struct.pack(f"<{len(flat)}f", *flat)
    return packed, frames, frame_dim


def deserialize_float32_matrix(blob: bytes, frames: int, frame_dim: int) -> list[list[float]]:
    if frames <= 0 or frame_dim <= 0:
        raise ValueError("frames and frame_dim must be positive")

    total = frames * frame_dim
    expected = total * 4
    if len(blob) != expected:
        raise ValueError(f"blob size mismatch: expected {expected} bytes, got {len(blob)}")

    flat = struct.unpack(f"<{total}f", blob)
    matrix: list[list[float]] = []
    for i in range(frames):
        start = i * frame_dim
        matrix.append(list(flat[start : start + frame_dim]))
    return matrix


class DatabaseManager:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.conn: sqlite3.Connection | None = None

    def __enter__(self) -> DatabaseManager:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def connect(self) -> None:
        if self.conn is not None:
            return

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def _get_conn(self) -> sqlite3.Connection:
        if self.conn is None:
            self.connect()
        if self.conn is None:
            raise RuntimeError("Failed to open sqlite connection")
        return self.conn

    @contextmanager
    def transaction(self) -> Generator[sqlite3.Connection, None, None]:
        conn = self._get_conn()
        try:
            conn.execute("BEGIN")
            yield conn
        except Exception:
            conn.rollback()
            raise
        else:
            conn.commit()

    def initialize(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_version (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            conn.execute(
                """
                INSERT INTO schema_version (id, version, updated_at)
                VALUES (1, 2, ?)
                ON CONFLICT(id) DO UPDATE SET
                    version = excluded.version,
                    updated_at = excluded.updated_at
                """,
                (_utc_now_iso(),),
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS albums (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    navidrome_album_id TEXT NOT NULL UNIQUE,
                    name TEXT,
                    artist TEXT,
                    artist_id TEXT,
                    year INTEGER,
                    song_count INTEGER,
                    raw_metadata_json TEXT NOT NULL,
                    last_synced_at TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tracks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    navidrome_track_id TEXT NOT NULL UNIQUE,
                    album_id INTEGER NOT NULL,
                    title TEXT,
                    artist TEXT,
                    artist_id TEXT,
                    album_name TEXT,
                    duration_seconds REAL,
                    year INTEGER,
                    suffix TEXT,
                    path TEXT,
                    raw_metadata_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING' CHECK (
                        status IN ('PENDING', 'PROCESSING', 'COMPLETED', 'FAILED')
                    ),
                    status_updated_at TEXT NOT NULL,
                    processing_started_at TEXT,
                    last_processed_at TEXT,
                    processing_attempts INTEGER NOT NULL DEFAULT 0,
                    error_code TEXT,
                    error_message TEXT,
                    next_retry_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (album_id) REFERENCES albums(id) ON DELETE CASCADE
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS track_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    embedding_kind TEXT NOT NULL CHECK (embedding_kind IN ('pooled', 'frame')),
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dtype TEXT NOT NULL,
                    dim INTEGER,
                    frames INTEGER,
                    frame_dim INTEGER,
                    pooling TEXT,
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (track_id) REFERENCES tracks(id) ON DELETE CASCADE,
                    UNIQUE (track_id, embedding_kind, model_name, model_version, pooling)
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS genre_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    labels_json TEXT NOT NULL,
                    scores_blob BLOB NOT NULL,
                    scores_dtype TEXT NOT NULL,
                    scores_len INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (track_id) REFERENCES tracks(id) ON DELETE CASCADE,
                    UNIQUE (track_id, model_name, model_version)
                )
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tag_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    labels_json TEXT NOT NULL,
                    scores_blob BLOB NOT NULL,
                    scores_dtype TEXT NOT NULL,
                    scores_len INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (track_id) REFERENCES tracks(id) ON DELETE CASCADE,
                    UNIQUE (track_id, model_name, model_version)
                )
                """
            )

            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tracks_status_queue
                ON tracks(status, next_retry_at, processing_started_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_track_embeddings_track_kind
                ON track_embeddings(track_id, embedding_kind)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_genre_predictions_track
                ON genre_predictions(track_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_tag_predictions_track
                ON tag_predictions(track_id)
                """
            )

            # NULL values are distinct in SQLite UNIQUE constraints, so frame
            # rows (pooling IS NULL) can accumulate duplicates. Collapse any
            # existing duplicates, keeping the most recent write per key.
            conn.execute(
                """
                DELETE FROM track_embeddings
                WHERE id NOT IN (
                    SELECT MAX(id)
                    FROM track_embeddings
                    GROUP BY
                        track_id,
                        embedding_kind,
                        model_name,
                        model_version,
                        IFNULL(pooling, '')
                )
                """
            )

    def _row_to_dict(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        return {key: row[key] for key in row.keys()}

    def upsert_album(self, album: dict[str, Any]) -> int:
        navidrome_album_id = str(album.get("id") or "").strip()
        if not navidrome_album_id:
            raise ValueError("album must contain a non-empty id")

        now = _utc_now_iso()
        payload = json.dumps(album, sort_keys=True)

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO albums (
                    navidrome_album_id, name, artist, artist_id, year, song_count,
                    raw_metadata_json, last_synced_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(navidrome_album_id) DO UPDATE SET
                    name = excluded.name,
                    artist = excluded.artist,
                    artist_id = excluded.artist_id,
                    year = excluded.year,
                    song_count = excluded.song_count,
                    raw_metadata_json = excluded.raw_metadata_json,
                    last_synced_at = excluded.last_synced_at,
                    updated_at = excluded.updated_at
                """,
                (
                    navidrome_album_id,
                    album.get("name"),
                    album.get("artist"),
                    album.get("artist_id"),
                    album.get("year"),
                    album.get("song_count"),
                    payload,
                    now,
                    now,
                    now,
                ),
            )

            row = conn.execute(
                "SELECT id FROM albums WHERE navidrome_album_id = ?",
                (navidrome_album_id,),
            ).fetchone()

        if row is None:
            raise RuntimeError("Failed to fetch upserted album")
        return int(row["id"])

    def _get_or_create_album_id_for_track(self, conn: sqlite3.Connection, track: dict[str, Any]) -> int:
        album_navidrome_id = str(track.get("album_id") or "").strip()
        if not album_navidrome_id:
            raise ValueError("track must contain album_id")

        row = conn.execute(
            "SELECT id FROM albums WHERE navidrome_album_id = ?",
            (album_navidrome_id,),
        ).fetchone()
        if row is not None:
            return int(row["id"])

        now = _utc_now_iso()
        placeholder = {
            "id": album_navidrome_id,
            "name": track.get("album") or track.get("album_name") or "Unknown Album",
            "artist": track.get("artist"),
            "artist_id": track.get("artist_id"),
            "year": track.get("year"),
            "song_count": None,
        }

        conn.execute(
            """
            INSERT INTO albums (
                navidrome_album_id, name, artist, artist_id, year, song_count,
                raw_metadata_json, last_synced_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(navidrome_album_id) DO UPDATE SET
                updated_at = excluded.updated_at,
                last_synced_at = excluded.last_synced_at
            """,
            (
                album_navidrome_id,
                placeholder["name"],
                placeholder["artist"],
                placeholder["artist_id"],
                placeholder["year"],
                placeholder["song_count"],
                json.dumps(placeholder, sort_keys=True),
                now,
                now,
                now,
            ),
        )

        row = conn.execute(
            "SELECT id FROM albums WHERE navidrome_album_id = ?",
            (album_navidrome_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Failed to create album for track")
        return int(row["id"])

    def upsert_track(self, track: dict[str, Any]) -> int:
        navidrome_track_id = str(track.get("id") or "").strip()
        if not navidrome_track_id:
            raise ValueError("track must contain a non-empty id")

        now = _utc_now_iso()
        payload = json.dumps(track, sort_keys=True)

        with self.transaction() as conn:
            album_id = self._get_or_create_album_id_for_track(conn, track)
            conn.execute(
                """
                INSERT INTO tracks (
                    navidrome_track_id, album_id, title, artist, artist_id, album_name,
                    duration_seconds, year, suffix, path, raw_metadata_json,
                    status, status_updated_at, processing_started_at, last_processed_at,
                    processing_attempts, error_code, error_message, next_retry_at,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(navidrome_track_id) DO UPDATE SET
                    album_id = excluded.album_id,
                    title = excluded.title,
                    artist = excluded.artist,
                    artist_id = excluded.artist_id,
                    album_name = excluded.album_name,
                    duration_seconds = excluded.duration_seconds,
                    year = excluded.year,
                    suffix = excluded.suffix,
                    path = excluded.path,
                    raw_metadata_json = excluded.raw_metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    navidrome_track_id,
                    album_id,
                    track.get("title"),
                    track.get("artist"),
                    track.get("artist_id"),
                    track.get("album") or track.get("album_name"),
                    track.get("duration"),
                    track.get("year"),
                    track.get("suffix"),
                    track.get("path"),
                    payload,
                    TrackStatus.PENDING.value,
                    now,
                    None,
                    None,
                    0,
                    None,
                    None,
                    None,
                    now,
                    now,
                ),
            )

            row = conn.execute(
                "SELECT id FROM tracks WHERE navidrome_track_id = ?",
                (navidrome_track_id,),
            ).fetchone()

        if row is None:
            raise RuntimeError("Failed to fetch upserted track")
        return int(row["id"])

    def upsert_tracks_bulk(self, tracks: Iterable[dict[str, Any]]) -> int:
        count = 0
        for track in tracks:
            self.upsert_track(track)
            count += 1
        return count

    def get_track_by_navidrome_id(self, navidrome_track_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT
                t.*,
                a.navidrome_album_id,
                a.name AS album_title
            FROM tracks t
            JOIN albums a ON a.id = t.album_id
            WHERE t.navidrome_track_id = ?
            """,
            (navidrome_track_id,),
        ).fetchone()
        return self._row_to_dict(row)

    def get_unprocessed_tracks(self, limit: int = 100, now_ts: str | None = None) -> list[dict[str, Any]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        now = now_ts or _utc_now_iso()
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT t.*
            FROM tracks t
            WHERE
                t.status = ?
                OR (
                    t.status = ?
                    AND t.next_retry_at IS NOT NULL
                    AND t.next_retry_at <= ?
                )
            ORDER BY t.created_at ASC
            LIMIT ?
            """,
            (TrackStatus.PENDING.value, TrackStatus.FAILED.value, now, limit),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows if r is not None]

    def get_tracks_missing_embedding(
        self,
        *,
        model_name: str,
        model_version: str,
        embedding_kind: str = "frame",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if embedding_kind not in {"pooled", "frame"}:
            raise ValueError("embedding_kind must be 'pooled' or 'frame'")

        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT t.*
            FROM tracks t
            LEFT JOIN track_embeddings te
                ON te.track_id = t.id
                AND te.model_name = ?
                AND te.model_version = ?
                AND te.embedding_kind = ?
            WHERE
                te.id IS NULL
                AND t.status != ?
            ORDER BY t.updated_at ASC
            LIMIT ?
            """,
            (
                model_name,
                model_version,
                embedding_kind,
                TrackStatus.PROCESSING.value,
                limit,
            ),
        ).fetchall()
        return [self._row_to_dict(r) for r in rows if r is not None]

    def update_processing_status(
        self,
        track_id: int,
        status: TrackStatus,
        *,
        error_code: str | None = None,
        error_message: str | None = None,
        next_retry_at: str | None = None,
        increment_attempts: bool = False,
    ) -> None:
        now = _utc_now_iso()
        processing_started_at: str | None = None
        last_processed_at: str | None = None

        if status == TrackStatus.PROCESSING:
            processing_started_at = now
        elif status == TrackStatus.COMPLETED:
            last_processed_at = now

        with self.transaction() as conn:
            if increment_attempts:
                conn.execute(
                    """
                    UPDATE tracks
                    SET
                        status = ?,
                        status_updated_at = ?,
                        processing_started_at = ?,
                        last_processed_at = ?,
                        error_code = ?,
                        error_message = ?,
                        next_retry_at = ?,
                        processing_attempts = processing_attempts + 1,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        status.value,
                        now,
                        processing_started_at,
                        last_processed_at,
                        error_code,
                        error_message,
                        next_retry_at,
                        now,
                        track_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE tracks
                    SET
                        status = ?,
                        status_updated_at = ?,
                        processing_started_at = ?,
                        last_processed_at = ?,
                        error_code = ?,
                        error_message = ?,
                        next_retry_at = ?,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        status.value,
                        now,
                        processing_started_at,
                        last_processed_at,
                        error_code,
                        error_message,
                        next_retry_at,
                        now,
                        track_id,
                    ),
                )

    def mark_track_processing(self, track_id: int) -> None:
        self.update_processing_status(track_id, TrackStatus.PROCESSING)

    def mark_track_completed(self, track_id: int) -> None:
        self.update_processing_status(
            track_id,
            TrackStatus.COMPLETED,
            error_code=None,
            error_message=None,
            next_retry_at=None,
        )

    def mark_track_failed(
        self,
        track_id: int,
        error_message: str,
        retry_after_seconds: int,
        error_code: str | None = None,
    ) -> None:
        if retry_after_seconds < 0:
            raise ValueError("retry_after_seconds must be >= 0")
        retry_time = (datetime.now(timezone.utc) + timedelta(seconds=retry_after_seconds)).isoformat()
        self.update_processing_status(
            track_id,
            TrackStatus.FAILED,
            error_code=error_code,
            error_message=error_message,
            next_retry_at=retry_time,
            increment_attempts=True,
        )

    def recover_stale_processing(self, max_age_seconds: int) -> int:
        if max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive")

        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=max_age_seconds)).isoformat()
        now = _utc_now_iso()

        with self.transaction() as conn:
            result = conn.execute(
                """
                UPDATE tracks
                SET
                    status = ?,
                    status_updated_at = ?,
                    processing_started_at = NULL,
                    updated_at = ?
                WHERE
                    status = ?
                    AND processing_started_at IS NOT NULL
                    AND processing_started_at <= ?
                """,
                (
                    TrackStatus.PENDING.value,
                    now,
                    now,
                    TrackStatus.PROCESSING.value,
                    cutoff,
                ),
            )
        return int(result.rowcount)

    def _get_track_local_id(self, conn: sqlite3.Connection, navidrome_track_id: str) -> int:
        row = conn.execute(
            "SELECT id FROM tracks WHERE navidrome_track_id = ?",
            (navidrome_track_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown track navidrome id: {navidrome_track_id}")
        return int(row["id"])

    def save_embedding(
        self,
        *,
        track_id: int,
        embedding_kind: str,
        model_name: str,
        model_version: str,
        values: Sequence[float] | Sequence[Sequence[float]],
        pooling: str | None = None,
        dtype: str = "float32",
    ) -> None:
        if embedding_kind not in {"pooled", "frame"}:
            raise ValueError("embedding_kind must be 'pooled' or 'frame'")

        dim: int | None = None
        frames: int | None = None
        frame_dim: int | None = None

        if embedding_kind == "pooled":
            if not isinstance(values, Sequence) or len(values) == 0:
                raise ValueError("pooled values must be a non-empty 1D sequence")
            blob, dim = serialize_float32_vector(values)  # type: ignore[arg-type]
        else:
            if not isinstance(values, Sequence) or len(values) == 0:
                raise ValueError("frame values must be a non-empty 2D sequence")
            blob, frames, frame_dim = serialize_float32_matrix(values)  # type: ignore[arg-type]

        now = _utc_now_iso()
        with self.transaction() as conn:
            # Explicit update-then-insert keeps writes idempotent even though
            # SQLite treats NULL pooling values as distinct in the UNIQUE
            # constraint (frame-level embeddings use pooling=NULL).
            updated = conn.execute(
                """
                UPDATE track_embeddings
                SET
                    dtype = ?,
                    dim = ?,
                    frames = ?,
                    frame_dim = ?,
                    embedding_blob = ?,
                    created_at = ?
                WHERE
                    track_id = ?
                    AND embedding_kind = ?
                    AND model_name = ?
                    AND model_version = ?
                    AND pooling IS ?
                """,
                (
                    dtype,
                    dim,
                    frames,
                    frame_dim,
                    blob,
                    now,
                    track_id,
                    embedding_kind,
                    model_name,
                    model_version,
                    pooling,
                ),
            )

            if updated.rowcount == 0:
                conn.execute(
                    """
                    INSERT INTO track_embeddings (
                        track_id, embedding_kind, model_name, model_version, dtype,
                        dim, frames, frame_dim, pooling, embedding_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        track_id,
                        embedding_kind,
                        model_name,
                        model_version,
                        dtype,
                        dim,
                        frames,
                        frame_dim,
                        pooling,
                        blob,
                        now,
                    ),
                )

    def get_embedding(
        self,
        *,
        track_id: int,
        embedding_kind: str,
        model_name: str,
        model_version: str,
        pooling: str | None = None,
    ) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT *
            FROM track_embeddings
            WHERE
                track_id = ?
                AND embedding_kind = ?
                AND model_name = ?
                AND model_version = ?
                AND (
                    (pooling IS NULL AND ? IS NULL)
                    OR pooling = ?
                )
            """,
            (track_id, embedding_kind, model_name, model_version, pooling, pooling),
        ).fetchone()
        return self._row_to_dict(row)

    def iter_embeddings(
        self,
        *,
        model_name: str,
        model_version: str,
        embedding_kind: str = "pooled",
        batch_size: int = 256,
    ) -> Generator[dict[str, Any], None, None]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        conn = self._get_conn()
        cursor = conn.execute(
            """
            SELECT *
            FROM track_embeddings
            WHERE model_name = ? AND model_version = ? AND embedding_kind = ?
            ORDER BY track_id ASC
            """,
            (model_name, model_version, embedding_kind),
        )
        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                break
            for row in rows:
                item = self._row_to_dict(row)
                if item is not None:
                    yield item

    def save_genre_predictions(
        self,
        *,
        track_id: int,
        labels: Sequence[str],
        scores: Sequence[float],
        model_name: str,
        model_version: str,
        scores_dtype: str = "float32",
    ) -> None:
        if len(labels) == 0:
            raise ValueError("labels must not be empty")
        if len(labels) != len(scores):
            raise ValueError("labels and scores must have same length")

        score_blob, score_len = serialize_float32_vector(scores)
        labels_json = json.dumps(list(labels), sort_keys=False)
        now = _utc_now_iso()

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO genre_predictions (
                    track_id, model_name, model_version, labels_json,
                    scores_blob, scores_dtype, scores_len, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_id, model_name, model_version)
                DO UPDATE SET
                    labels_json = excluded.labels_json,
                    scores_blob = excluded.scores_blob,
                    scores_dtype = excluded.scores_dtype,
                    scores_len = excluded.scores_len,
                    created_at = excluded.created_at
                """,
                (
                    track_id,
                    model_name,
                    model_version,
                    labels_json,
                    score_blob,
                    scores_dtype,
                    score_len,
                    now,
                ),
            )

    def get_genre_predictions(
        self,
        *,
        track_id: int,
        model_name: str,
        model_version: str,
    ) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT *
            FROM genre_predictions
            WHERE track_id = ? AND model_name = ? AND model_version = ?
            """,
            (track_id, model_name, model_version),
        ).fetchone()
        return self._row_to_dict(row)

    def save_tag_predictions(
        self,
        *,
        track_id: int,
        labels: Sequence[str],
        scores: Sequence[float],
        model_name: str,
        model_version: str,
        scores_dtype: str = "float32",
    ) -> None:
        if len(labels) == 0:
            raise ValueError("labels must not be empty")
        if len(labels) != len(scores):
            raise ValueError("labels and scores must have same length")

        score_blob, score_len = serialize_float32_vector(scores)
        labels_json = json.dumps(list(labels), sort_keys=False)
        now = _utc_now_iso()

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO tag_predictions (
                    track_id, model_name, model_version, labels_json,
                    scores_blob, scores_dtype, scores_len, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_id, model_name, model_version)
                DO UPDATE SET
                    labels_json = excluded.labels_json,
                    scores_blob = excluded.scores_blob,
                    scores_dtype = excluded.scores_dtype,
                    scores_len = excluded.scores_len,
                    created_at = excluded.created_at
                """,
                (
                    track_id,
                    model_name,
                    model_version,
                    labels_json,
                    score_blob,
                    scores_dtype,
                    score_len,
                    now,
                ),
            )

    def get_tag_predictions(
        self,
        *,
        track_id: int,
        model_name: str,
        model_version: str,
    ) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT *
            FROM tag_predictions
            WHERE track_id = ? AND model_name = ? AND model_version = ?
            """,
            (track_id, model_name, model_version),
        ).fetchone()
        return self._row_to_dict(row)

    def get_processing_stats(self) -> dict[str, int]:
        conn = self._get_conn()
        status_counts = conn.execute(
            """
            SELECT status, COUNT(*) AS cnt
            FROM tracks
            GROUP BY status
            """
        ).fetchall()

        now = _utc_now_iso()
        retryable_failed_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM tracks
            WHERE status = ? AND next_retry_at IS NOT NULL AND next_retry_at <= ?
            """,
            (TrackStatus.FAILED.value, now),
        ).fetchone()

        stale_processing_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM tracks
            WHERE status = ? AND processing_started_at IS NOT NULL
            """,
            (TrackStatus.PROCESSING.value,),
        ).fetchone()

        stats = {
            "pending": 0,
            "processing": 0,
            "completed": 0,
            "failed": 0,
            "retryable_failed": int(retryable_failed_row["cnt"]) if retryable_failed_row else 0,
            "processing_total": int(stale_processing_row["cnt"]) if stale_processing_row else 0,
        }

        for row in status_counts:
            status = str(row["status"]).lower()
            stats[status] = int(row["cnt"])

        return stats


__all__ = [
    "DatabaseManager",
    "TrackStatus",
    "serialize_float32_vector",
    "deserialize_float32_vector",
    "serialize_float32_matrix",
    "deserialize_float32_matrix",
]
