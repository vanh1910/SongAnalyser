from __future__ import annotations

import re
import unittest
from unittest.mock import Mock, patch

from migration.coverart.postgres import (
    SCHEMA_PATH,
    CoverArtDatabaseError,
    apply_coverart_schema,
    ensure_coverart_schema,
    ensure_tracks_table,
    initialize_coverart_database,
    max_coverart_track_id,
    persist_track_cover_art,
    replace_all_cover_art,
    table_exists,
    tracks_table_exists,
)
from migration.coverart.transform import (
    ReleaseCandidate,
    build_cover_record,
)


class FakeCursor:
    def __init__(
        self,
        *,
        fetchone_rows=None,
        fetchall_rows=None,
        fail_on: str | None = None,
        rowcount: int = -1,
    ) -> None:
        self.executions: list[tuple[str, object]] = []
        self.executemany_calls: list[tuple[str, list[tuple[object, ...]]]] = []
        self._fetchone = list(fetchone_rows or [])
        self._fetchall = list(fetchall_rows or [])
        self.fail_on = fail_on
        self.rowcount = rowcount
        self.closed = False

    def execute(self, sql, params=None):
        self.executions.append((sql, params))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("database failure")

    def executemany(self, sql, params):
        self.executemany_calls.append((sql, list(params)))
        if self.fail_on and self.fail_on in sql:
            raise RuntimeError("database failure")

    def fetchone(self):
        return self._fetchone.pop(0) if self._fetchone else None

    def fetchall(self):
        return list(self._fetchall)

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, cursor: FakeCursor | None = None) -> None:
        self.cursor_obj = cursor or FakeCursor()
        self.commit = Mock()
        self.rollback = Mock()
        self.closed = False
        self.read_only = False

    def cursor(self):
        return self.cursor_obj

    def close(self):
        self.closed = True


def make_record(
    *, release_mbid: str = "rel", title: str = "Album", track_id: int = 42
):
    return build_cover_record(
        track_id,
        ReleaseCandidate(release_mbid, title, "Artist"),
        images=[{"image": "http://example/front.png", "front": True}],
    )


class CoverArtSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sql = SCHEMA_PATH.read_text(encoding="utf-8")

    def test_table_contract(self) -> None:
        match = re.search(
            r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+track_release_cover_art\s*\((.*?)\)\s*;",
            self.sql,
            re.I | re.S,
        )
        self.assertIsNotNone(match)
        body = match.group(1)  # type: ignore[union-attr]
        self.assertRegex(
            body,
            r"track_id\s+BIGINT\s+NOT\s+NULL\s+REFERENCES\s+tracks\(id\)",
        )
        self.assertRegex(body, r"release_mbid\s+UUID\s+NOT\s+NULL")
        self.assertRegex(body, r"release_title\s+TEXT\s+NOT\s+NULL")
        self.assertRegex(body, r"title_norm\s+TEXT\s+NOT\s+NULL")
        self.assertRegex(body, r"caa_release_url\s+TEXT\s+NOT\s+NULL")
        self.assertRegex(body, r"images\s+JSONB\s+NOT\s+NULL")
        self.assertRegex(body, r"PRIMARY\s+KEY\s*\(track_id,\s*release_mbid\)")
        self.assertRegex(body, r"UNIQUE\s*\(track_id,\s*title_norm\)")

    def test_release_mbid_index(self) -> None:
        self.assertRegex(
            self.sql,
            r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+"
            r"idx_track_release_cover_art_release_mbid"
            r"\s+ON\s+track_release_cover_art\s*\(release_mbid\)",
        )

    def test_schema_does_not_redefine_tracks(self) -> None:
        self.assertNotRegex(
            self.sql,
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?tracks\b",
        )


class CoverArtPostgresTests(unittest.TestCase):
    def test_apply_schema_executes_and_commits(self) -> None:
        connection = FakeConnection()

        apply_coverart_schema(connection)

        self.assertEqual(len(connection.cursor_obj.executions), 1)
        self.assertIn(
            "CREATE TABLE IF NOT EXISTS track_release_cover_art",
            connection.cursor_obj.executions[0][0],
        )
        connection.commit.assert_called_once_with()
        connection.rollback.assert_not_called()
        self.assertTrue(connection.cursor_obj.closed)

    def test_apply_schema_rolls_back_on_error(self) -> None:
        connection = FakeConnection(
            FakeCursor(fail_on="CREATE TABLE IF NOT EXISTS track_release_cover_art")
        )

        with self.assertRaises(CoverArtDatabaseError):
            apply_coverart_schema(connection)

        connection.rollback.assert_called_once_with()
        connection.commit.assert_not_called()

    def test_max_coverart_track_id_returns_latest_or_zero(self) -> None:
        connection = FakeConnection(FakeCursor(fetchone_rows=[(137,)]))

        self.assertEqual(max_coverart_track_id(connection), 137)
        self.assertIn(
            "MAX(track_id)", connection.cursor_obj.executions[0][0]
        )

        empty = FakeConnection(FakeCursor(fetchone_rows=[(0,)]))
        self.assertEqual(max_coverart_track_id(empty), 0)

    def test_table_checks(self) -> None:
        connection = FakeConnection(
            FakeCursor(
                fetchone_rows=[
                    ("track_release_cover_art",),
                    ("tracks",),
                ]
            )
        )
        self.assertTrue(table_exists(connection))
        self.assertTrue(tracks_table_exists(connection))

        missing = FakeConnection(FakeCursor(fetchone_rows=[(None,), (None,)]))
        self.assertFalse(table_exists(missing))
        self.assertFalse(tracks_table_exists(missing))

    def test_ensure_coverart_schema_requires_init_db(self) -> None:
        connection = FakeConnection(FakeCursor(fetchone_rows=[(None,)]))

        with self.assertRaises(CoverArtDatabaseError) as context:
            ensure_coverart_schema(connection)
        self.assertIn("--init-db", str(context.exception))

    def test_ensure_tracks_table_requires_main_init_db(self) -> None:
        connection = FakeConnection(FakeCursor(fetchone_rows=[(None,)]))

        with self.assertRaises(CoverArtDatabaseError) as context:
            ensure_tracks_table(connection)
        self.assertIn("python -m migration --init-db", str(context.exception))

    def test_initialize_creates_missing_table(self) -> None:
        connection = FakeConnection(
            FakeCursor(fetchone_rows=[("tracks",), (None,)])
        )
        with patch(
            "migration.coverart.postgres.connect_coverart_database",
            return_value=connection,
        ):
            created = initialize_coverart_database("postgresql://example/db")

        self.assertTrue(created)
        connection.commit.assert_called_once_with()
        self.assertTrue(connection.closed)

    def test_initialize_skips_existing_table(self) -> None:
        connection = FakeConnection(
            FakeCursor(
                fetchone_rows=[("tracks",), ("track_release_cover_art",)]
            )
        )
        with patch(
            "migration.coverart.postgres.connect_coverart_database",
            return_value=connection,
        ):
            created = initialize_coverart_database("postgresql://example/db")

        self.assertFalse(created)
        connection.commit.assert_not_called()
        self.assertTrue(connection.closed)

    def test_initialize_requires_tracks_table(self) -> None:
        connection = FakeConnection(FakeCursor(fetchone_rows=[(None,)]))
        with patch(
            "migration.coverart.postgres.connect_coverart_database",
            return_value=connection,
        ):
            with self.assertRaises(CoverArtDatabaseError):
                initialize_coverart_database("postgresql://example/db")

        self.assertTrue(connection.closed)

    def test_persist_replaces_rows_in_one_transaction(self) -> None:
        connection = FakeConnection()
        records = [
            make_record(release_mbid="rel-1", title="Album One"),
            make_record(release_mbid="rel-2", title="Album Two"),
        ]

        count = persist_track_cover_art(connection, 42, records)

        self.assertEqual(count, 2)
        connection.commit.assert_called_once_with()
        connection.rollback.assert_not_called()
        self.assertTrue(connection.cursor_obj.closed)

        sql, params = connection.cursor_obj.executions[0]
        self.assertIn("DELETE FROM track_release_cover_art", sql)
        self.assertEqual(params, (42,))

        insert_sql, insert_rows = connection.cursor_obj.executemany_calls[0]
        self.assertIn("INSERT INTO track_release_cover_art", insert_sql)
        self.assertEqual([row[0] for row in insert_rows], [42, 42])
        self.assertEqual([row[1] for row in insert_rows], ["rel-1", "rel-2"])
        self.assertIn("%s::uuid", insert_sql)
        self.assertIn("%s::jsonb", insert_sql)

    def test_persist_allows_release_row_without_cover(self) -> None:
        connection = FakeConnection()
        record = build_cover_record(
            42,
            ReleaseCandidate("rel-no-cover", "Album Without Artwork"),
            images=[],
        )

        count = persist_track_cover_art(connection, 42, [record])

        self.assertEqual(count, 1)
        insert_sql, insert_rows = connection.cursor_obj.executemany_calls[0]
        self.assertIn("image_url", insert_sql)
        self.assertIsNone(insert_rows[0][6])
        self.assertEqual(insert_rows[0][7], "[]")
        connection.commit.assert_called_once_with()

    def test_persist_empty_records_clears_stale_rows(self) -> None:
        connection = FakeConnection()

        count = persist_track_cover_art(connection, 42, [])

        self.assertEqual(count, 0)
        self.assertEqual(connection.cursor_obj.executemany_calls, [])
        self.assertIn(
            "DELETE FROM track_release_cover_art",
            connection.cursor_obj.executions[0][0],
        )
        connection.commit.assert_called_once_with()

    def test_persist_rejects_duplicate_title_norm(self) -> None:
        connection = FakeConnection()
        records = [
            make_record(release_mbid="rel-1", title="Album"),
            make_record(release_mbid="rel-2", title="album"),
        ]

        with self.assertRaises(CoverArtDatabaseError):
            persist_track_cover_art(connection, 42, records)

        connection.commit.assert_not_called()

    def test_persist_rolls_back_on_insert_failure(self) -> None:
        connection = FakeConnection(
            FakeCursor(fail_on="INSERT INTO track_release_cover_art")
        )

        with self.assertRaises(RuntimeError):
            persist_track_cover_art(
                connection, 42, [make_record()]
            )

        connection.rollback.assert_called_once_with()
        connection.commit.assert_not_called()

    def test_replace_all_returns_deleted_count(self) -> None:
        connection = FakeConnection(FakeCursor(rowcount=12))

        deleted = replace_all_cover_art(connection)

        self.assertEqual(deleted, 12)
        connection.commit.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
