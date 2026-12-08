"""PostgreSQL persistence for the SongAnalyser migration.

The module deliberately keeps ``psycopg`` optional at import time: importing
``migration.main`` (and the unit-test suite) must not require a live database
driver. Connections are created lazily by :func:`connect_database`.

Every :func:`persist_track` call is one short transaction. Network, fpcalc, and
AcoustID/MusicBrainz work must happen before calling it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from .embeddings import EncodedEmbedding
from .models import TrackArtist, TrackVariant, TransformedTrack


SCHEMA_PATH = Path(__file__).resolve().parent / "sql" / "0001_init.sql"

TABLE_NAMES = (
    "tracks",
    "track_recording_variants",
    "artists",
    "track_artists",
    "track_embeddings",
)


class MigrationDatabaseError(RuntimeError):
    """Raised when PostgreSQL setup or persistence fails."""


def connect_database(database_url: str) -> Any:
    """Open a PostgreSQL connection, importing ``psycopg`` only when needed."""
    try:
        import psycopg
    except ImportError as exc:  # pragma: no cover - exercised only without the driver
        raise MigrationDatabaseError(
            "psycopg is required for PostgreSQL commands; "
            "install dependencies from requirements.txt"
        ) from exc

    try:
        return psycopg.connect(database_url)
    except Exception as exc:
        raise MigrationDatabaseError(f"Unable to connect to PostgreSQL: {exc}") from exc


def missing_tables(connection: Any) -> list[str]:
    """Return migration tables absent from the connection's search path."""
    placeholders = ", ".join("to_regclass(%s)" for _ in TABLE_NAMES)
    cursor = connection.cursor()
    try:
        cursor.execute(f"SELECT {placeholders}", TABLE_NAMES)
        row = cursor.fetchone()
    finally:
        cursor.close()

    if row is None:
        return list(TABLE_NAMES)
    return [
        name
        for name, present in zip(TABLE_NAMES, row)
        if present is None
    ]


def ensure_schema(connection: Any) -> None:
    """Raise a clear error when ``--init-db`` has not been run."""
    missing = missing_tables(connection)
    connection.rollback()
    if missing:
        raise MigrationDatabaseError(
            "PostgreSQL schema is missing tables: "
            + ", ".join(missing)
            + ". Run `python -m migration --init-db` first."
        )


def apply_schema(connection: Any, schema_path: str | Path = SCHEMA_PATH) -> None:
    """Execute the migration DDL in one transaction."""
    sql = Path(schema_path).read_text(encoding="utf-8")
    cursor = connection.cursor()
    try:
        cursor.execute(sql)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()


def initialize_database(
    database_url: str, schema_path: str | Path = SCHEMA_PATH
) -> bool:
    """Create the migration schema if needed.

    Returns ``True`` when the DDL was executed and ``False`` when all tables
    were already present.
    """
    connection = connect_database(database_url)
    try:
        missing = missing_tables(connection)
        connection.rollback()
        if not missing:
            return False
        apply_schema(connection, schema_path)
        return True
    except MigrationDatabaseError:
        raise
    except Exception as exc:
        raise MigrationDatabaseError(f"Unable to initialize PostgreSQL schema: {exc}") from exc
    finally:
        connection.close()


def persist_track(
    connection: Any,
    track: TransformedTrack,
    embedding: EncodedEmbedding,
    *,
    model_version: int = 1,
) -> int:
    """Upsert one track and its related rows in a single transaction.

    All network/fingerprint work must already be complete. The function never
    holds the transaction open while waiting on external services.
    """
    if not 1 <= int(model_version) <= 32767:
        raise MigrationDatabaseError("model_version must be between 1 and 32767")
    if embedding.dim <= 0:
        raise MigrationDatabaseError("embedding dim must be > 0")
    expected_bytes = embedding.dim * 2
    if len(embedding.vector_blob) != expected_bytes:
        raise MigrationDatabaseError(
            f"embedding must be {expected_bytes} bytes for dim {embedding.dim}, "
            f"got {len(embedding.vector_blob)}"
        )

    cursor = connection.cursor()
    try:
        track_id = _upsert_track(cursor, track)
        _replace_track_artists(cursor, track_id, track.artists)
        _sync_variants(cursor, track_id, track.variants)
        _upsert_embedding(cursor, track_id, embedding, int(model_version))
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        cursor.close()
    return track_id


def _require_id(row: Any, table: str) -> int:
    if row is None:
        raise MigrationDatabaseError(f"PostgreSQL did not return an id for {table}")
    return int(row[0])


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _upsert_track(cursor: Any, track: TransformedTrack) -> int:
    cursor.execute(
        """
        INSERT INTO tracks (
            primary_mbid, acoustid_id, acoustid_score,
            title, artist_display, primary_album, duration_ms, release_year,
            norm_title, norm_artist, alias_mbids, releases_summary, relations
        ) VALUES (
            %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s::uuid[], %s::jsonb, %s::jsonb
        )
        ON CONFLICT (primary_mbid) DO UPDATE SET
            acoustid_id = EXCLUDED.acoustid_id,
            acoustid_score = EXCLUDED.acoustid_score,
            title = EXCLUDED.title,
            artist_display = EXCLUDED.artist_display,
            primary_album = EXCLUDED.primary_album,
            duration_ms = EXCLUDED.duration_ms,
            release_year = EXCLUDED.release_year,
            norm_title = EXCLUDED.norm_title,
            norm_artist = EXCLUDED.norm_artist,
            alias_mbids = EXCLUDED.alias_mbids,
            releases_summary = EXCLUDED.releases_summary,
            relations = EXCLUDED.relations,
            updated_at = NOW()
        RETURNING id
        """,
        (
            track.primary_mbid,
            track.acoustid_id,
            track.acoustid_score,
            track.title,
            track.artist_display,
            track.primary_album,
            track.duration_ms,
            track.release_year,
            track.norm_title,
            track.norm_artist,
            list(track.alias_mbids),
            _json(track.releases_summary),
            _json(track.relations),
        ),
    )
    return _require_id(cursor.fetchone(), "tracks")


def _replace_track_artists(
    cursor: Any, track_id: int, artists: Sequence[TrackArtist]
) -> None:
    cursor.execute("DELETE FROM track_artists WHERE track_id = %s", (track_id,))
    for artist in artists:
        artist_id = _upsert_artist(cursor, artist)
        cursor.execute(
            """
            INSERT INTO track_artists (
                track_id, artist_id, join_phrase, position
            ) VALUES (%s, %s, %s, %s)
            ON CONFLICT (track_id, artist_id, position) DO UPDATE SET
                join_phrase = EXCLUDED.join_phrase
            """,
            (track_id, artist_id, artist.join_phrase, artist.position),
        )


def _upsert_artist(cursor: Any, artist: TrackArtist) -> int:
    relations = _json(artist.relations)
    if artist.mbid:
        cursor.execute(
            """
            INSERT INTO artists (mbid, name, sort_name, relations)
            VALUES (%s, %s, %s, %s::jsonb)
            ON CONFLICT (mbid) DO UPDATE SET
                name = EXCLUDED.name,
                sort_name = EXCLUDED.sort_name,
                relations = EXCLUDED.relations
            RETURNING id
            """,
            (artist.mbid, artist.name, artist.sort_name, relations),
        )
        return _require_id(cursor.fetchone(), "artists")

    # PostgreSQL treats NULL MBIDs as distinct, so ON CONFLICT cannot keep
    # unnamed artists idempotent. Reuse an existing name/sort_name pair.
    cursor.execute(
        """
        SELECT id FROM artists
        WHERE mbid IS NULL
          AND name = %s::text
          AND sort_name IS NOT DISTINCT FROM %s::text
        ORDER BY id
        LIMIT 1
        """,
        (artist.name, artist.sort_name),
    )
    row = cursor.fetchone()
    if row is not None:
        artist_id = int(row[0])
        cursor.execute(
            "UPDATE artists SET relations = %s::jsonb WHERE id = %s",
            (relations, artist_id),
        )
        return artist_id

    cursor.execute(
        """
        INSERT INTO artists (mbid, name, sort_name, relations)
        VALUES (NULL, %s, %s, %s::jsonb)
        RETURNING id
        """,
        (artist.name, artist.sort_name, relations),
    )
    return _require_id(cursor.fetchone(), "artists")


def _sync_variants(
    cursor: Any, track_id: int, variants: Sequence[TrackVariant]
) -> None:
    if variants:
        cursor.execute(
            """
            DELETE FROM track_recording_variants
            WHERE track_id = %s
              AND NOT (recording_mbid = ANY(%s::uuid[]))
            """,
            (track_id, [variant.recording_mbid for variant in variants]),
        )
    else:
        cursor.execute(
            "DELETE FROM track_recording_variants WHERE track_id = %s",
            (track_id,),
        )

    for variant in variants:
        cursor.execute(
            """
            INSERT INTO track_recording_variants (
                track_id, recording_mbid, acoustid_id, acoustid_score,
                title, artist_display, duration_ms, variant_type, releases
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
            ON CONFLICT (track_id, recording_mbid) DO UPDATE SET
                acoustid_id = EXCLUDED.acoustid_id,
                acoustid_score = EXCLUDED.acoustid_score,
                title = EXCLUDED.title,
                artist_display = EXCLUDED.artist_display,
                duration_ms = EXCLUDED.duration_ms,
                variant_type = EXCLUDED.variant_type,
                releases = EXCLUDED.releases
            """,
            (
                track_id,
                variant.recording_mbid,
                variant.acoustid_id,
                variant.acoustid_score,
                variant.title,
                variant.artist_display,
                variant.duration_ms,
                variant.variant_type,
                _json(variant.releases),
            ),
        )


def _upsert_embedding(
    cursor: Any,
    track_id: int,
    embedding: EncodedEmbedding,
    model_version: int,
) -> None:
    cursor.execute(
        """
        INSERT INTO track_embeddings (
            track_id, model_version, dim, vector_blob
        ) VALUES (%s, %s, %s, %s)
        ON CONFLICT (track_id, model_version) DO UPDATE SET
            dim = EXCLUDED.dim,
            vector_blob = EXCLUDED.vector_blob
        """,
        (track_id, model_version, embedding.dim, embedding.vector_blob),
    )


__all__ = [
    "MigrationDatabaseError",
    "SCHEMA_PATH",
    "TABLE_NAMES",
    "apply_schema",
    "connect_database",
    "ensure_schema",
    "initialize_database",
    "missing_tables",
    "persist_track",
]
