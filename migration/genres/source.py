"""Read-only access to stored genre predictions in the source SQLite DB."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence
from urllib.parse import quote


GENRE_COLUMNS = {
    "track_id",
    "model_name",
    "model_version",
    "labels_json",
    "scores_blob",
    "scores_dtype",
    "scores_len",
}
TRACK_COLUMNS = {"id", "navidrome_track_id"}

_SELECT_GENRES = """
    SELECT gp.track_id AS local_track_id,
           t.navidrome_track_id,
           gp.model_name,
           gp.model_version,
           gp.labels_json,
           gp.scores_blob,
           gp.scores_dtype,
           gp.scores_len
    FROM genre_predictions gp
    JOIN tracks t ON t.id = gp.track_id
    WHERE gp.model_name = ?
      AND gp.model_version = ?
    ORDER BY gp.track_id
"""


class GenreSourceError(RuntimeError):
    """Raised when the source SQLite database cannot be read."""


@dataclass(frozen=True)
class GenrePredictionRow:
    """One stored all-label genre prediction row."""

    local_track_id: int
    navidrome_track_id: str
    model_name: str
    model_version: str
    labels_json: str
    scores_blob: bytes
    scores_dtype: str
    scores_len: int


def open_read_only(db_path: str | Path) -> sqlite3.Connection:
    """Open the source SQLite database with query-only enforcement."""
    path = Path(db_path).expanduser()
    if not path.is_file():
        raise GenreSourceError(f"Source database does not exist: {path}")

    uri = f"file:{quote(str(path.resolve()), safe='/')}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise GenreSourceError(
            f"Unable to open source database read-only: {path}"
        ) from exc

    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        _validate_columns(connection, "tracks", TRACK_COLUMNS)
        _validate_columns(connection, "genre_predictions", GENRE_COLUMNS)
    except Exception:
        connection.close()
        raise
    return connection


def read_source_track_ids(db_path: str | Path) -> dict[str, int]:
    """Return ``navidrome_track_id -> tracks.id`` from the source database."""
    connection = open_read_only(db_path)
    try:
        rows = connection.execute(
            "SELECT id, navidrome_track_id FROM tracks ORDER BY id"
        ).fetchall()
    except sqlite3.Error as exc:
        raise GenreSourceError(f"Unable to read source tracks: {exc}") from exc
    finally:
        connection.close()

    mapping: dict[str, int] = {}
    for row in rows:
        navidrome_id = row["navidrome_track_id"]
        if navidrome_id is None:
            continue
        key = str(navidrome_id)
        if key in mapping:
            raise GenreSourceError(
                f"Source tracks contain duplicate navidrome_track_id {key!r}"
            )
        mapping[key] = int(row["id"])
    return mapping


def iter_genre_predictions(
    db_path: str | Path,
    *,
    model_name: str,
    model_version: str,
    navidrome_ids: Sequence[str] | set[str] | None = None,
    batch_size: int = 500,
) -> Iterator[GenrePredictionRow]:
    """Yield stored predictions for one model in stable ``tracks.id`` order.

    Rows are paged with ``fetchmany`` so the pipeline never materializes every
    JSON label list and float32 blob at once. When ``navidrome_ids`` is given,
    the filter is applied in Python to avoid SQLite's parameter-count limit.
    """
    model = str(model_name).strip()
    version = str(model_version).strip()
    if not model or not version:
        raise GenreSourceError("genre model name and version must not be empty")
    if batch_size <= 0:
        raise GenreSourceError("batch_size must be > 0")

    wanted = (
        {str(value) for value in navidrome_ids} if navidrome_ids is not None else None
    )
    connection = open_read_only(db_path)
    try:
        try:
            cursor = connection.execute(_SELECT_GENRES, (model, version))
        except sqlite3.Error as exc:
            raise GenreSourceError(f"Unable to query genre_predictions: {exc}") from exc

        while True:
            rows = cursor.fetchmany(batch_size)
            if not rows:
                return
            for row in rows:
                navidrome_id = row["navidrome_track_id"]
                if navidrome_id is None:
                    continue
                navidrome_id = str(navidrome_id)
                if wanted is not None and navidrome_id not in wanted:
                    continue
                yield GenrePredictionRow(
                    local_track_id=int(row["local_track_id"]),
                    navidrome_track_id=navidrome_id,
                    model_name=str(row["model_name"]),
                    model_version=str(row["model_version"]),
                    labels_json=str(row["labels_json"]),
                    scores_blob=(
                        bytes(row["scores_blob"])
                        if row["scores_blob"] is not None
                        else b""
                    ),
                    scores_dtype=str(row["scores_dtype"] or ""),
                    scores_len=(
                        int(row["scores_len"])
                        if row["scores_len"] is not None
                        else 0
                    ),
                )
    except sqlite3.Error as exc:
        raise GenreSourceError(f"Unable to read genre_predictions: {exc}") from exc
    finally:
        connection.close()


def _validate_columns(
    connection: sqlite3.Connection, table: str, required: set[str]
) -> None:
    columns = {
        str(row["name"])
        for row in connection.execute(f"PRAGMA table_info({table})")
    }
    if not columns:
        raise GenreSourceError(f"Source table is missing: {table}")
    missing = sorted(required - columns)
    if missing:
        raise GenreSourceError(
            f"Source {table} table is missing required columns: "
            + ", ".join(missing)
        )


__all__ = [
    "GENRE_COLUMNS",
    "GenrePredictionRow",
    "GenreSourceError",
    "TRACK_COLUMNS",
    "iter_genre_predictions",
    "open_read_only",
    "read_source_track_ids",
]
