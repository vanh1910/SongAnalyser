"""PostgreSQL persistence for the Cover Art Archive migration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from ..postgres import MigrationDatabaseError, connect_database
from .transform import CoverArtRecord


SCHEMA_PATH = (
    Path(__file__).resolve().parent.parent
    / "sql"
    / "0003_track_release_cover_art.sql"
)
TABLE_NAME = "track_release_cover_art"
TRACKS_TABLE = "tracks"


class CoverArtDatabaseError(RuntimeError):
    """Raised when cover-art schema setup or persistence fails."""


def connect_coverart_database(database_url: str) -> Any:
    """Open a PostgreSQL connection and normalize driver errors."""
    try:
        return connect_database(database_url)
    except MigrationDatabaseError as exc:
        raise CoverArtDatabaseError(str(exc)) from exc


def connect_read_only(database_url: str) -> Any:
    """Open a genuinely read-only connection for dry-run mapping."""
    connection = connect_coverart_database(database_url)
    try:
        connection.read_only = True
    except Exception as exc:
        connection.close()
        raise CoverArtDatabaseError(
            f"Unable to open PostgreSQL in read-only mode: {exc}"
        ) from exc
    return connection


def _table_exists(connection: Any, name: str) -> bool:
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT to_regclass(%s)", (name,))
            row = cursor.fetchone()
        finally:
            cursor.close()
    except CoverArtDatabaseError:
        raise
    except Exception as exc:
        raise CoverArtDatabaseError(
            f"Unable to inspect PostgreSQL schema: {exc}"
        ) from exc
    return bool(row and row[0] is not None)


def table_exists(connection: Any) -> bool:
    return _table_exists(connection, TABLE_NAME)


def max_coverart_track_id(connection: Any) -> int:
    """Return the greatest persisted target track ID, or zero when empty."""
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT COALESCE(MAX(track_id), 0) FROM track_release_cover_art")
            row = cursor.fetchone()
        finally:
            cursor.close()
    except Exception as exc:
        raise CoverArtDatabaseError(
            f"Unable to read latest cover-art track ID: {exc}"
        ) from exc
    return max(0, int(row[0] or 0)) if row else 0


def tracks_table_exists(connection: Any) -> bool:
    return _table_exists(connection, TRACKS_TABLE)


def ensure_tracks_table(connection: Any) -> None:
    if not tracks_table_exists(connection):
        raise CoverArtDatabaseError(
            "Target tracks table is missing; run `python -m migration --init-db` first."
        )


def ensure_coverart_schema(connection: Any) -> None:
    """Raise a clear error when ``--init-db`` has not created the table."""
    if not table_exists(connection):
        raise CoverArtDatabaseError(
            "PostgreSQL table track_release_cover_art is missing; run "
            "`python -m migration.coverart --init-db` first."
        )


def apply_coverart_schema(
    connection: Any, schema_path: str | Path = SCHEMA_PATH
) -> None:
    """Execute the additive cover-art DDL in one transaction."""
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
    except CoverArtDatabaseError:
        raise
    except Exception as exc:
        raise CoverArtDatabaseError(
            f"Unable to apply cover-art schema: {exc}"
        ) from exc


def initialize_coverart_database(
    database_url: str, schema_path: str | Path = SCHEMA_PATH
) -> bool:
    """Create ``track_release_cover_art`` when needed.

    Returns ``True`` when the DDL ran and ``False`` when the table already
    existed. The base ``tracks`` table must already be present.
    """
    connection = connect_coverart_database(database_url)
    try:
        ensure_tracks_table(connection)
        if table_exists(connection):
            return False
        apply_coverart_schema(connection, schema_path)
        return True
    except CoverArtDatabaseError:
        raise
    except Exception as exc:
        raise CoverArtDatabaseError(
            f"Unable to initialize cover-art schema: {exc}"
        ) from exc
    finally:
        connection.close()


def persist_track_cover_art(
    connection: Any,
    track_id: int,
    records: Sequence[CoverArtRecord],
) -> int:
    """Replace one track's cover-art rows in a short transaction.

    An empty ``records`` sequence clears stale rows for that track while keeping
    the operation idempotent.
    """
    if int(track_id) <= 0:
        raise CoverArtDatabaseError("track_id must be > 0")

    title_norms: set[str] = set()
    rows: list[tuple[Any, ...]] = []
    for record in records:
        if record.track_id != int(track_id):
            raise CoverArtDatabaseError(
                "cover-art record track_id does not match the target track"
            )
        if not record.release_mbid.strip():
            raise CoverArtDatabaseError("release_mbid must not be empty")
        if not record.release_title.strip():
            raise CoverArtDatabaseError("release_title must not be empty")
        if not record.title_norm.strip():
            raise CoverArtDatabaseError("title_norm must not be empty")
        if record.title_norm in title_norms:
            raise CoverArtDatabaseError(
                f"duplicate title_norm for track {track_id}: {record.title_norm}"
            )
        title_norms.add(record.title_norm)
        rows.append(
            (
                int(track_id),
                record.release_mbid.strip().lower(),
                record.release_title.strip(),
                record.title_norm.strip(),
                record.release_artist,
                record.caa_release_url,
                record.image_url,
                json.dumps(list(record.images), ensure_ascii=False),
            )
        )

    cursor = connection.cursor()
    try:
        cursor.execute(
            "DELETE FROM track_release_cover_art WHERE track_id = %s",
            (int(track_id),),
        )
        if rows:
            cursor.executemany(
                """
                INSERT INTO track_release_cover_art (
                    track_id, release_mbid, release_title, title_norm,
                    release_artist, caa_release_url, image_url, images
                ) VALUES (%s, %s::uuid, %s, %s, %s, %s, %s, %s::jsonb)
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


def replace_all_cover_art(connection: Any) -> int:
    """Delete every stored cover-art row (used by ``--replace-all``)."""
    try:
        cursor = connection.cursor()
        try:
            cursor.execute("DELETE FROM track_release_cover_art")
            deleted = int(cursor.rowcount) if cursor.rowcount >= 0 else 0
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            cursor.close()
    except CoverArtDatabaseError:
        raise
    except Exception as exc:
        raise CoverArtDatabaseError(
            f"Unable to clear track_release_cover_art: {exc}"
        ) from exc
    return deleted


__all__ = [
    "CoverArtDatabaseError",
    "SCHEMA_PATH",
    "apply_coverart_schema",
    "connect_coverart_database",
    "connect_read_only",
    "ensure_coverart_schema",
    "ensure_tracks_table",
    "initialize_coverart_database",
    "max_coverart_track_id",
    "persist_track_cover_art",
    "replace_all_cover_art",
    "table_exists",
    "tracks_table_exists",
]
