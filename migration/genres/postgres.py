"""PostgreSQL persistence for the genre-prediction migration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from ..postgres import MigrationDatabaseError, connect_database
from .transform import GenrePrediction


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "0002_track_genres.sql"
TABLE_NAME = "track_genres"
TRACKS_TABLE = "tracks"


class GenreDatabaseError(RuntimeError):
    """Raised when genre schema setup or persistence fails."""


def connect_genre_database(database_url: str) -> Any:
    """Open a PostgreSQL connection and normalize driver errors."""
    try:
        return connect_database(database_url)
    except MigrationDatabaseError as exc:
        raise GenreDatabaseError(str(exc)) from exc


def connect_read_only(database_url: str) -> Any:
    """Open a genuinely read-only connection for dry-run mapping."""
    connection = connect_genre_database(database_url)
    try:
        connection.read_only = True
    except Exception as exc:
        connection.close()
        raise GenreDatabaseError(
            f"Unable to open PostgreSQL in read-only mode: {exc}"
        ) from exc
    return connection


def table_exists(connection: Any) -> bool:
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT to_regclass(%s)", (TABLE_NAME,))
            row = cursor.fetchone()
        finally:
            cursor.close()
    except GenreDatabaseError:
        raise
    except Exception as exc:
        raise GenreDatabaseError(f"Unable to inspect PostgreSQL schema: {exc}") from exc
    return bool(row and row[0] is not None)


def tracks_table_exists(connection: Any) -> bool:
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT to_regclass(%s)", (TRACKS_TABLE,))
            row = cursor.fetchone()
        finally:
            cursor.close()
    except GenreDatabaseError:
        raise
    except Exception as exc:
        raise GenreDatabaseError(f"Unable to inspect PostgreSQL schema: {exc}") from exc
    return bool(row and row[0] is not None)


def ensure_tracks_table(connection: Any) -> None:
    if not tracks_table_exists(connection):
        raise GenreDatabaseError(
            "Target tracks table is missing; run `python -m migration --init-db` first."
        )


def ensure_genre_schema(connection: Any) -> None:
    """Raise a clear error when ``--init-db`` has not created the genre table."""
    if not table_exists(connection):
        raise GenreDatabaseError(
            "PostgreSQL table track_genres is missing; run "
            "`python -m migration.genres --init-db` first."
        )


def apply_genre_schema(
    connection: Any, schema_path: str | Path = SCHEMA_PATH
) -> None:
    """Execute the additive genre DDL in one transaction."""
    sql = Path(schema_path).read_text(encoding="utf-8")
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(sql)
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
    except GenreDatabaseError:
        raise
    except Exception as exc:
        raise GenreDatabaseError(f"Unable to apply genre schema: {exc}") from exc


def initialize_genre_database(
    database_url: str, schema_path: str | Path = SCHEMA_PATH
) -> bool:
    """Create ``track_genres`` when needed.

    Returns ``True`` when the DDL ran and ``False`` when the table already
    existed. The base ``tracks`` table must already be present.
    """
    connection = connect_genre_database(database_url)
    try:
        ensure_tracks_table(connection)
        if table_exists(connection):
            return False
        apply_genre_schema(connection, schema_path)
        return True
    except GenreDatabaseError:
        raise
    except Exception as exc:
        raise GenreDatabaseError(
            f"Unable to initialize genre schema: {exc}"
        ) from exc
    finally:
        connection.close()


def load_target_track_ids(connection: Any) -> dict[str, int]:
    """Return lowercase ``primary_mbid -> tracks.id`` for the target DB."""
    ensure_tracks_table(connection)
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT id, primary_mbid::text FROM tracks")
            rows = cursor.fetchall()
        finally:
            cursor.close()
    except GenreDatabaseError:
        raise
    except Exception as exc:
        raise GenreDatabaseError(
            f"Unable to read target tracks: {exc}"
        ) from exc

    mapping: dict[str, int] = {}
    for track_id, mbid in rows:
        if mbid is None:
            continue
        mapping[str(mbid).strip().lower()] = int(track_id)
    return mapping


def persist_track_genres(
    connection: Any,
    track_id: int,
    model_version: int,
    predictions: Sequence[GenrePrediction],
) -> int:
    """Replace one track's predicted genres in a short transaction."""
    if int(track_id) <= 0:
        raise GenreDatabaseError("track_id must be > 0")
    if not 1 <= int(model_version) <= 32767:
        raise GenreDatabaseError("model_version must be between 1 and 32767")
    if not predictions:
        raise GenreDatabaseError("predictions must not be empty")

    _validate_predictions(predictions)
    rows = [
        (
            int(track_id),
            int(model_version),
            prediction.rank,
            prediction.genre,
            prediction.score,
        )
        for prediction in predictions
    ]

    cursor = connection.cursor()
    try:
        cursor.execute(
            "DELETE FROM track_genres WHERE track_id = %s AND model_version = %s",
            (int(track_id), int(model_version)),
        )
        cursor.executemany(
            """
            INSERT INTO track_genres (
                track_id, model_version, rank, genre, score
            ) VALUES (%s, %s, %s, %s, %s)
            """,
            rows,
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
    return len(rows)


def replace_all_genres(connection: Any) -> int:
    """Delete every stored genre prediction (used by ``--replace-all``)."""
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("DELETE FROM track_genres")
            deleted = int(cursor.rowcount) if cursor.rowcount >= 0 else 0
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
    except GenreDatabaseError:
        raise
    except Exception as exc:
        raise GenreDatabaseError(
            f"Unable to clear track_genres: {exc}"
        ) from exc
    return deleted


def _validate_predictions(predictions: Sequence[GenrePrediction]) -> None:
    ranks: set[int] = set()
    genres: set[str] = set()
    for prediction in predictions:
        if not 1 <= int(prediction.rank) <= 10:
            raise GenreDatabaseError(
                f"prediction rank must be between 1 and 10, got {prediction.rank}"
            )
        if prediction.rank in ranks:
            raise GenreDatabaseError(f"duplicate prediction rank {prediction.rank}")
        ranks.add(prediction.rank)

        genre = str(prediction.genre).strip()
        if not genre:
            raise GenreDatabaseError("prediction genre must not be empty")
        if genre in genres:
            raise GenreDatabaseError(f"duplicate predicted genre {genre!r}")
        genres.add(genre)

        score = float(prediction.score)
        if not 0.0 <= score <= 1.0:
            raise GenreDatabaseError(
                f"prediction score must be between 0 and 1, got {score}"
            )


__all__ = [
    "GenreDatabaseError",
    "SCHEMA_PATH",
    "TABLE_NAME",
    "apply_genre_schema",
    "connect_genre_database",
    "connect_read_only",
    "ensure_genre_schema",
    "ensure_tracks_table",
    "initialize_genre_database",
    "load_target_track_ids",
    "persist_track_genres",
    "replace_all_genres",
    "table_exists",
    "tracks_table_exists",
]
