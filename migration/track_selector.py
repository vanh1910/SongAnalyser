"""Read-only selection of tracks from the existing SongAnalyser SQLite DB.

Selection is intentionally separate from downloading, fingerprinting, and
external API calls. This module never writes to SQLite.
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import quote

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

_SELECT_COLUMNS = """
    id,
    navidrome_track_id,
    title,
    artist,
    artist_id,
    album_name,
    duration_seconds,
    year,
    suffix,
    path,
    status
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
    columns = {str(row["name"]) for row in conn.execute("PRAGMA table_info(tracks)")}
    missing = sorted(REQUIRED_COLUMNS - columns)
    if missing:
        raise TrackSelectionError(
            "Source tracks table is missing required columns: " + ", ".join(missing)
        )


def _row_to_selected_track(row: sqlite3.Row) -> SelectedTrack:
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
    )


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def select_tracks(
    db_path: str | Path,
    *,
    limit: int = 5,
    track_ids: Sequence[str] | None = None,
    seed: int | str | None = None,
) -> list[SelectedTrack]:
    """Select tracks by explicit Navidrome IDs or by deterministic random sample."""
    if limit < 0:
        raise TrackSelectionError("limit must be >= 0")

    conn = open_read_only(db_path)
    try:
        if track_ids is not None:
            return _select_explicit(conn, track_ids)

        rows = conn.execute(
            f"SELECT {_SELECT_COLUMNS} FROM tracks ORDER BY id"
        ).fetchall()
        count = min(limit, len(rows))
        if count == 0:
            return []
        rng = random.Random(seed)
        return [_row_to_selected_track(row) for row in rng.sample(list(rows), count)]
    finally:
        conn.close()


def _select_explicit(
    conn: sqlite3.Connection, track_ids: Iterable[str]
) -> list[SelectedTrack]:
    ids = list(dict.fromkeys(str(value).strip() for value in track_ids if str(value).strip()))
    if not ids:
        raise TrackSelectionError("track_ids must contain at least one Navidrome ID")

    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"SELECT {_SELECT_COLUMNS} FROM tracks WHERE navidrome_track_id IN ({placeholders})",
        ids,
    ).fetchall()
    by_id = {str(row["navidrome_track_id"]): _row_to_selected_track(row) for row in rows}

    missing = [track_id for track_id in ids if track_id not in by_id]
    if missing:
        raise TrackSelectionError(
            "Navidrome track IDs not found in source database: " + ", ".join(missing)
        )
    return [by_id[track_id] for track_id in ids]


__all__ = ["TrackSelectionError", "open_read_only", "select_tracks"]
