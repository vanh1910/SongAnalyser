from __future__ import annotations

import json
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

from migration.embeddings import EncodedEmbedding
from migration.models import TrackArtist, TrackVariant, TransformedTrack
from migration.postgres import (
    MigrationDatabaseError,
    apply_schema,
    ensure_schema,
    initialize_database,
    missing_tables,
    persist_track,
)


class FakeCursor:
    def __init__(self, rows=None, fail_on: str | None = None) -> None:
        self.executions: list[tuple[str, object]] = []
        self._rows = list(rows or [])
        self.fail_on = fail_on
        self.closed = False

    def execute(self, sql, params=None):
        self.executions.append((sql, params))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("database failure")

    def fetchone(self):
        return self._rows.pop(0) if self._rows else None

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, rows=None, fail_on: str | None = None) -> None:
        self.cursor_obj = FakeCursor(rows=rows, fail_on=fail_on)
        self.commit = Mock()
        self.rollback = Mock()
        self.closed = False

    def cursor(self):
        return self.cursor_obj

    def close(self):
        self.closed = True


def make_payload() -> TransformedTrack:
    return TransformedTrack(
        primary_mbid="00000000-0000-0000-0000-000000000001",
        acoustid_id="00000000-0000-0000-0000-000000000002",
        acoustid_score=0.95,
        title="Song One",
        artist_display="Artist One & Artist Two",
        primary_album="Album One",
        duration_ms=200000,
        release_year=2020,
        norm_title="song one",
        norm_artist="artist one artist two",
        alias_mbids=("00000000-0000-0000-0000-000000000003",),
        releases_summary=({"title": "Album One", "date": "2020-01-02"},),
        relations=({"type": "official homepage", "url": "https://example.com"},),
        artists=(
            TrackArtist(
                mbid="00000000-0000-0000-0000-000000000004",
                name="Artist One",
                sort_name="One, Artist",
                join_phrase=" & ",
                position=0,
                relations=(
                    {"type": "bandcamp", "url": "https://artist.example"},
                ),
            ),
        ),
        variants=(
            TrackVariant(
                recording_mbid="00000000-0000-0000-0000-000000000001",
                acoustid_id="00000000-0000-0000-0000-000000000002",
                acoustid_score=0.95,
                title="Song One",
                artist_display="Artist One",
                duration_ms=200000,
                variant_type="primary",
                releases=({"title": "Album One", "date": "2020-01-02"},),
            ),
        ),
    )


def make_embedding() -> EncodedEmbedding:
    return EncodedEmbedding(vector_blob=b"\x00\x3c" * 1280, dim=1280)


class PostgresSchemaTests(unittest.TestCase):
    def test_apply_schema_executes_ddl_and_commits(self) -> None:
        connection = FakeConnection()

        apply_schema(connection)

        self.assertEqual(len(connection.cursor_obj.executions), 1)
        sql = connection.cursor_obj.executions[0][0]
        self.assertIn("CREATE EXTENSION IF NOT EXISTS pg_trgm", sql)
        self.assertIn("CREATE TABLE tracks", sql)
        connection.commit.assert_called_once_with()
        connection.rollback.assert_not_called()
        self.assertTrue(connection.cursor_obj.closed)

    def test_apply_schema_rolls_back_on_error(self) -> None:
        connection = FakeConnection(fail_on="CREATE TABLE tracks")

        with self.assertRaises(RuntimeError):
            apply_schema(connection)

        connection.rollback.assert_called_once_with()
        connection.commit.assert_not_called()

    def test_missing_tables_and_ensure_schema(self) -> None:
        connection = FakeConnection(
            rows=[(None, "track_recording_variants", "artists", "track_artists", "track_embeddings")]
        )

        self.assertEqual(missing_tables(connection), ["tracks"])
        with self.assertRaises(MigrationDatabaseError) as context:
            ensure_schema(connection)

        self.assertIn("tracks", str(context.exception))
        self.assertIn("--init-db", str(context.exception))
        connection.rollback.assert_called_once_with()

    def test_ensure_schema_accepts_complete_schema(self) -> None:
        connection = FakeConnection(
            rows=[
                (
                    "tracks",
                    "track_recording_variants",
                    "artists",
                    "track_artists",
                    "track_embeddings",
                )
            ]
        )

        ensure_schema(connection)

        connection.rollback.assert_called_once_with()

    def test_initialize_database_skips_existing_schema(self) -> None:
        connection = FakeConnection(
            rows=[
                (
                    "tracks",
                    "track_recording_variants",
                    "artists",
                    "track_artists",
                    "track_embeddings",
                )
            ]
        )
        with patch("migration.postgres.connect_database", return_value=connection):
            created = initialize_database("postgresql://example/db")

        self.assertFalse(created)
        self.assertTrue(connection.closed)

    def test_initialize_database_applies_missing_schema(self) -> None:
        connection = FakeConnection(
            rows=[(None, None, None, None, None)]
        )
        with patch("migration.postgres.connect_database", return_value=connection):
            created = initialize_database("postgresql://example/db")

        self.assertTrue(created)
        connection.commit.assert_called_once_with()
        self.assertTrue(connection.closed)


class PersistTrackTests(unittest.TestCase):
    def test_upserts_track_related_rows_and_embedding(self) -> None:
        connection = FakeConnection(rows=[(42,), (7,)])

        track_id = persist_track(
            connection,
            make_payload(),
            make_embedding(),
            model_version=1,
        )

        self.assertEqual(track_id, 42)
        connection.commit.assert_called_once_with()
        connection.rollback.assert_not_called()
        self.assertTrue(connection.cursor_obj.closed)

        sqls = [sql for sql, _ in connection.cursor_obj.executions]
        self.assertTrue(any("INSERT INTO tracks" in sql for sql in sqls))
        self.assertTrue(any("INSERT INTO artists" in sql for sql in sqls))
        self.assertTrue(any("DELETE FROM track_artists" in sql for sql in sqls))
        self.assertTrue(any("INSERT INTO track_artists" in sql for sql in sqls))
        self.assertTrue(any("DELETE FROM track_recording_variants" in sql for sql in sqls))
        self.assertTrue(any("INSERT INTO track_recording_variants" in sql for sql in sqls))
        self.assertTrue(any("INSERT INTO track_embeddings" in sql for sql in sqls))

        track_params = connection.cursor_obj.executions[0][1]
        self.assertEqual(track_params[0], make_payload().primary_mbid)
        self.assertEqual(
            json.loads(track_params[11]),
            [{"title": "Album One", "date": "2020-01-02"}],
        )
        self.assertEqual(
            json.loads(track_params[12]),
            [{"type": "official homepage", "url": "https://example.com"}],
        )

        embedding_execution = next(
            (sql, params)
            for sql, params in connection.cursor_obj.executions
            if "INSERT INTO track_embeddings" in sql
        )
        self.assertEqual(
            embedding_execution[1],
            (42, 1, 1280, make_embedding().vector_blob),
        )

    def test_rolls_back_when_artist_write_fails(self) -> None:
        connection = FakeConnection(rows=[(42,)], fail_on="INSERT INTO artists")

        with self.assertRaises(RuntimeError):
            persist_track(
                connection,
                make_payload(),
                make_embedding(),
            )

        connection.rollback.assert_called_once_with()
        connection.commit.assert_not_called()

    def test_artist_without_mbid_reuses_existing_row(self) -> None:
        payload = replace(
            make_payload(),
            artists=(
                TrackArtist(
                    mbid=None,
                    name="Unknown Artist",
                    sort_name=None,
                    join_phrase="",
                    position=0,
                ),
            ),
        )
        connection = FakeConnection(rows=[(42,), (9,)])

        track_id = persist_track(connection, payload, make_embedding())

        self.assertEqual(track_id, 42)
        sqls = [sql for sql, _ in connection.cursor_obj.executions]
        self.assertTrue(any("SELECT id FROM artists" in sql for sql in sqls))
        self.assertTrue(any("UPDATE artists" in sql for sql in sqls))
        self.assertFalse(any("INSERT INTO artists" in sql for sql in sqls))

    def test_embedding_size_is_validated(self) -> None:
        with self.assertRaises(MigrationDatabaseError):
            persist_track(
                FakeConnection(),
                make_payload(),
                EncodedEmbedding(vector_blob=b"short", dim=1280),
            )

    def test_model_version_is_validated(self) -> None:
        with self.assertRaises(MigrationDatabaseError):
            persist_track(
                FakeConnection(),
                make_payload(),
                make_embedding(),
                model_version=0,
            )


if __name__ == "__main__":
    unittest.main()
