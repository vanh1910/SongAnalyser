"""Read-only selection of tracks from the existing SongAnalyser SQLite DB.

Selection is intentionally separate from downloading, fingerprinting, and
external API calls. This module never writes to SQLite.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
from urllib.parse import quote

from .config import (
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL_NAME,
    DEFAULT_EMBEDDING_MODEL_VERSION,
)
from .models import SelectedTrack


REQUIRED_COLUMNS = {
    "id",
    "navidrome_track_id",
    "title",
    "artist",
    "artist_id",
    "album_name",
    "duration_seconds",
    "year",
    "suffix",
    "path",
    "status",
}

REQUIRED_EMBEDDING_COLUMNS = {
    "track_id",
    "embedding_kind",
    "model_name",
    "model_version",
    "pooling",
    "dim",
    "embedding_blob",
}

_SELECT_COLUMNS = """
    t.id,
    t.navidrome_track_id,
    t.title,
    t.artist,
    t.artist_id,
    t.album_name,
    t.duration_seconds,
    t.year,
    t.suffix,
    t.path,
    t.status,
    te.embedding_blob,
    te.dim AS embedding_dim
"""

_ELIGIBLE_FROM = """
    FROM tracks t
    JOIN track_embeddings te
      ON te.track_id = t.id
     AND te.embedding_kind = 'pooled'
     AND te.model_name = ?
     AND te.model_version = ?
     AND te.pooling = 'mean'
     AND te.dim = ?
"""


class TrackSelectionError(RuntimeError):
    """Raised when tracks cannot be selected from the source database."""


def open_read_only(db_path: str | Path) -> sqlite3.Connection:
    """Open the source SQLite database in read-only mode."""
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise TrackSelectionError(f"Source database does not exist: {path}")

    uri = f"file:{quote(str(path.resolve()), safe='/')}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise TrackSelectionError(f"Unable to open source database read-only: {path}") from exc

    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA query_only = ON")
        _validate_schema(conn)
    except Exception:
        conn.close()
        raise
    return conn


def _validate_schema(conn: sqlite3.Connection) -> None:
    _validate_columns(conn, "tracks", REQUIRED_COLUMNS)
    _validate_columns(conn, "track_embeddings", REQUIRED_EMBEDDING_COLUMNS)


def _validate_columns(
    conn: sqlite3.Connection, table: str, required: set[str]
) -> None:
    columns = {str(row["name"]) for row in conn.execute(f"PRAGMA table_info({table})")}
    missing = sorted(required - columns)
    if missing:
        raise TrackSelectionError(
            f"Source {table} table is missing required columns: " + ", ".join(missing)
        )


def _row_to_selected_track(row: sqlite3.Row) -> SelectedTrack:
    blob = row["embedding_blob"]
    return SelectedTrack(
        local_id=int(row["id"]),
        navidrome_id=str(row["navidrome_track_id"]),
        title=str(row["title"] or ""),
        artist=_optional_str(row["artist"]),
        artist_id=_optional_str(row["artist_id"]),
        album=_optional_str(row["album_name"]),
        duration_seconds=_optional_float(row["duration_seconds"]),
        year=_optional_int(row["year"]),
        suffix=_optional_str(row["suffix"]),
        path=_optional_str(row["path"]),
        status=_optional_str(row["status"]),
        embedding_blob=bytes(blob) if blob is not None else None,
        embedding_dim=_optional_int(row["embedding_dim"]),
    )


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def iter_tracks(
    db_path: str | Path,
    *,
    limit: int = 0,
    track_ids: Sequence[str] | None = None,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME,
    embedding_model_version: str = DEFAULT_EMBEDDING_MODEL_VERSION,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    exclude_navidrome_ids: Sequence[str] | None = None,
    batch_size: int = 100,
) -> Iterator[SelectedTrack]:
    """Yield tracks with a qualifying pooled EffNet embedding in stable order.

    Ordered runs select tracks by ``t.id``. Explicit ``track_ids`` preserve the
    caller's order. Eligible embedding blobs are read batch-by-batch so a
    full-library run does not hold every vector in memory at once.
    ``exclude_navidrome_ids`` is ignored for explicit selection.
    """
    if limit < 0:
        raise TrackSelectionError("limit must be >= 0")
    if batch_size <= 0:
        raise TrackSelectionError("batch_size must be > 0")

    model_name = str(embedding_model_name).strip()
    model_version = str(embedding_model_version).strip()
    if not model_name or not model_version:
        raise TrackSelectionError("embedding model name and version must not be empty")
    if embedding_dim <= 0:
        raise TrackSelectionError("embedding_dim must be > 0")

    filters = (model_name, model_version, int(embedding_dim))
    conn = open_read_only(db_path)
    try:
        if track_ids is not None:
            yield from _select_explicit(conn, track_ids, filters)
            return

        exclude_ids = {
            str(value).strip()
            for value in (exclude_navidrome_ids or ())
            if str(value).strip()
        }
        selected_count = 0
        for id_batch in _iter_eligible_track_id_batches(
            conn, filters, batch_size=batch_size
        ):
            selected_ids = [
                local_id
                for local_id, navidrome_id in id_batch
                if navidrome_id not in exclude_ids
            ]
            if limit > 0:
                remaining = limit - selected_count
                if remaining <= 0:
                    break
                selected_ids = selected_ids[:remaining]
            if not selected_ids:
                continue

            by_id = _select_by_local_ids(conn, selected_ids, filters)
            for local_id in selected_ids:
                track = by_id.get(local_id)
                if track is not None:
                    selected_count += 1
                    yield track
            if limit > 0 and selected_count >= limit:
                break
    finally:
        conn.close()


def select_tracks(
    db_path: str | Path,
    *,
    limit: int = 0,
    track_ids: Sequence[str] | None = None,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME,
    embedding_model_version: str = DEFAULT_EMBEDDING_MODEL_VERSION,
    embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    exclude_navidrome_ids: Sequence[str] | None = None,
    batch_size: int = 100,
) -> list[SelectedTrack]:
    """Return selected tracks in stable ``t.id`` order."""
    return list(
        iter_tracks(
            db_path,
            limit=limit,
            track_ids=track_ids,
            embedding_model_name=embedding_model_name,
            embedding_model_version=embedding_model_version,
            embedding_dim=embedding_dim,
            exclude_navidrome_ids=exclude_navidrome_ids,
            batch_size=batch_size,
        )
    )


def _iter_eligible_track_id_batches(
    conn: sqlite3.Connection,
    filters: tuple[str, str, int],
    *,
    batch_size: int,
) -> Iterator[list[tuple[int, str]]]:
    """Page through eligible IDs without materializing the full library."""
    last_id: int | None = None
    while True:
        sql = f"SELECT DISTINCT t.id, t.navidrome_track_id {_ELIGIBLE_FROM}"
        params: list[Any] = list(filters)
        if last_id is not None:
            sql += " WHERE t.id > ?"
            params.append(last_id)
        sql += " ORDER BY t.id LIMIT ?"
        params.append(batch_size)
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            return
        batch = [
            (int(row["id"]), str(row["navidrome_track_id"]))
            for row in rows
        ]
        yield batch
        last_id = batch[-1][0]


def _eligible_track_ids(
    conn: sqlite3.Connection,
    filters: tuple[str, str, int],
) -> list[tuple[int, str]]:
    """Compatibility helper returning all IDs in deterministic order."""
    return [
        item
        for batch in _iter_eligible_track_id_batches(
            conn, filters, batch_size=1000
        )
        for item in batch
    ]


def _select_by_local_ids(
    conn: sqlite3.Connection,
    local_ids: Sequence[int],
    filters: tuple[str, str, int],
) -> dict[int, SelectedTrack]:
    placeholders = ",".join("?" for _ in local_ids)
    rows = conn.execute(
        f"SELECT {_SELECT_COLUMNS} {_ELIGIBLE_FROM} AND t.id IN ({placeholders})",
        (*filters, *local_ids),
    ).fetchall()
    return {int(row["id"]): _row_to_selected_track(row) for row in rows}


def _select_explicit(
    conn: sqlite3.Connection,
    track_ids: Iterable[str],
    filters: tuple[str, str, int],
) -> list[SelectedTrack]:
    ids = list(dict.fromkeys(str(value).strip() for value in track_ids if str(value).strip()))
    if not ids:
        raise TrackSelectionError("track_ids must contain at least one Navidrome ID")

    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT {_SELECT_COLUMNS} {_ELIGIBLE_FROM} "
        f"AND t.navidrome_track_id IN ({placeholders})",
        (*filters, *ids),
    ).fetchall()
    by_id = {str(row["navidrome_track_id"]): _row_to_selected_track(row) for row in rows}

    missing = [track_id for track_id in ids if track_id not in by_id]
    if missing:
        _raise_missing_or_ineligible(conn, missing, filters)
    return [by_id[track_id] for track_id in ids]


def _raise_missing_or_ineligible(
    conn: sqlite3.Connection,
    missing: Sequence[str],
    filters: tuple[str, str, int],
) -> None:
    placeholders = ",".join("?" for _ in missing)
    rows = conn.execute(
        f"SELECT navidrome_track_id FROM tracks WHERE navidrome_track_id IN ({placeholders})",
        missing,
    ).fetchall()
    existing = {str(row["navidrome_track_id"]) for row in rows}
    not_found = [track_id for track_id in missing if track_id not in existing]
    ineligible = [track_id for track_id in missing if track_id in existing]

    messages: list[str] = []
    if not_found:
        messages.append(
            "Navidrome track IDs not found in source database: " + ", ".join(not_found)
        )
    if ineligible:
        model_name, model_version, dim = filters
        messages.append(
            f"Navidrome track IDs have no eligible pooled {model_name} "
            f"v{model_version} {dim}-d embedding: " + ", ".join(ineligible)
        )
    raise TrackSelectionError("; ".join(messages))


__all__ = ["TrackSelectionError", "iter_tracks", "open_read_only", "select_tracks"]
