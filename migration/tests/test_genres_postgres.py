from __future__ import annotations

import re
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from migration.genres.postgres import (
    SCHEMA_PATH,
    GenreDatabaseError,
    apply_genre_schema,
    ensure_genre_schema,
    ensure_tracks_table,
    initialize_genre_database,
    load_target_track_ids,
    persist_track_genres,
    replace_all_genres,
    table_exists,
    tracks_table_exists,
)
from migration.genres.transform import GenrePrediction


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


class GenreSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sql = SCHEMA_PATH.read_text(encoding="utf-8")

    def test_table_contract(self) -> None:
        match = re.search(
            r"CREATE\s+TABLE\s+IF\s+NOT\s+EXISTS\s+track_genres\s*\((.*?)\)\s*;",
            self.sql,
            re.I | re.S,
        )
        self.assertIsNotNone(match)
        body = match.group(1)  # type: ignore[union-attr]
        self.assertRegex(body, r"track_id\s+BIGINT\s+NOT\s+NULL\s+REFERENCES\s+tracks\(id\)")
        self.assertRegex(body, r"model_version\s+SMALLINT\s+NOT\s+NULL")
        self.assertRegex(body, r"rank\s+SMALLINT\s+NOT\s+NULL\s+CHECK\s*\(rank\s+BETWEEN\s+1\s+AND\s+10\)")
        self.assertRegex(body, r"genre\s+TEXT\s+NOT\s+NULL")
        self.assertRegex(body, r"score\s+REAL\s+NOT\s+NULL\s+CHECK\s*\(score\s+BETWEEN\s+0\s+AND\s+1\)")
        self.assertRegex(body, r"PRIMARY\s+KEY\s*\(track_id,\s*model_version,\s*rank\)")
        self.assertRegex(body, r"UNIQUE\s*\(track_id,\s*model_version,\s+genre\)")

    def test_genre_index(self) -> None:
        self.assertRegex(
            self.sql,
            r"CREATE\s+INDEX\s+IF\s+NOT\s+EXISTS\s+idx_track_genres_genre"
            r"\s+ON\s+track_genres\s*\(genre,\s*score\s+DESC\)",
        )

    def test_schema_does_not_redefine_tracks(self) -> None:
        self.assertNotRegex(self.sql, r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?tracks\b")


class GenrePostgresTests(unittest.TestCase):
    def test_apply_schema_executes_and_commits(self) -> None:
        connection = FakeConnection()

        apply_genre_schema(connection)

        self.assertEqual(len(connection.cursor_obj.executions), 1)
        self.assertIn(
            "CREATE TABLE IF NOT EXISTS track_genres",
            connection.cursor_obj.executions[0][0],
        )
        connection.commit.assert_called_once_with()
        connection.rollback.assert_not_called()
        self.assertTrue(connection.cursor_obj.closed)

    def test_apply_schema_rolls_back_on_error(self) -> None:
        connection = FakeConnection(
            FakeCursor(fail_on="CREATE TABLE IF NOT EXISTS track_genres")
        )

        with self.assertRaises(GenreDatabaseError):
            apply_genre_schema(connection)

        connection.rollback.assert_called_once_with()
        connection.commit.assert_not_called()

    def test_table_checks(self) -> None:
        connection = FakeConnection(
            FakeCursor(fetchone_rows=[("track_genres",), ("tracks",)])
        )
        self.assertTrue(table_exists(connection))
        self.assertTrue(tracks_table_exists(connection))

        missing = FakeConnection(FakeCursor(fetchone_rows=[(None,), (None,)]))
        self.assertFalse(table_exists(missing))
        self.assertFalse(tracks_table_exists(missing))

    def test_ensure_genre_schema_requires_init_db(self) -> None:
        connection = FakeConnection(FakeCursor(fetchone_rows=[(None,)]))

        with self.assertRaises(GenreDatabaseError) as context:
            ensure_genre_schema(connection)
        self.assertIn("--init-db", str(context.exception))

    def test_ensure_tracks_table_requires_main_init_db(self) -> None:
        connection = FakeConnection(FakeCursor(fetchone_rows=[(None,)]))

        with self.assertRaises(GenreDatabaseError) as context:
            ensure_tracks_table(connection)
        self.assertIn("python -m migration --init-db", str(context.exception))

    def test_initialize_creates_missing_table(self) -> None:
        connection = FakeConnection(
            FakeCursor(fetchone_rows=[("tracks",), (None,)])
        )
        with patch(
            "migration.genres.postgres.connect_genre_database",
            return_value=connection,
        ):
            created = initialize_genre_database("postgresql://example/db")

        self.assertTrue(created)
        connection.commit.assert_called_once_with()
        self.assertTrue(connection.closed)

    def test_initialize_skips_existing_table(self) -> None:
        connection = FakeConnection(
            FakeCursor(fetchone_rows=[("tracks",), ("track_genres",)])
        )
        with patch(
            "migration.genres.postgres.connect_genre_database",
            return_value=connection,
        ):
            created = initialize_genre_database("postgresql://example/db")

        self.assertFalse(created)
        connection.commit.assert_not_called()
        self.assertTrue(connection.closed)

    def test_initialize_requires_tracks_table(self) -> None:
        connection = FakeConnection(FakeCursor(fetchone_rows=[(None,)]))
        with patch(
            "migration.genres.postgres.connect_genre_database",
            return_value=connection,
        ):
            with self.assertRaises(GenreDatabaseError):
                initialize_genre_database("postgresql://example/db")

        self.assertTrue(connection.closed)

    def test_load_target_track_ids_lowercases_mbids(self) -> None:
        connection = FakeConnection(
            FakeCursor(
                fetchone_rows=[("tracks",)],
                fetchall_rows=[(1, "ABC-DEF"), (2, None), (3, "abc-def")],
            )
        )

        result = load_target_track_ids(connection)

        self.assertEqual(result, {"abc-def": 3})

    def test_persist_replaces_rows_in_one_transaction(self) -> None:
        connection = FakeConnection()
        predictions = [
            GenrePrediction(rank=1, genre="Electronic---Speedcore", score=0.3),
            GenrePrediction(rank=2, genre="Electronic---Breakcore", score=0.2),
        ]

        count = persist_track_genres(connection, 42, 1, predictions)

        self.assertEqual(count, 2)
        connection.commit.assert_called_once_with()
        connection.rollback.assert_not_called()
        self.assertTrue(connection.cursor_obj.closed)

        sql, params = connection.cursor_obj.executions[0]
        self.assertIn("DELETE FROM track_genres", sql)
        self.assertEqual(params, (42, 1))

        insert_sql, insert_rows = connection.cursor_obj.executemany_calls[0]
        self.assertIn("INSERT INTO track_genres", insert_sql)
        self.assertEqual(
            insert_rows,
            [
                (42, 1, 1, "Electronic---Speedcore", 0.3),
                (42, 1, 2, "Electronic---Breakcore", 0.2),
            ],
        )

    def test_persist_rolls_back_on_insert_failure(self) -> None:
        connection = FakeConnection(FakeCursor(fail_on="INSERT INTO track_genres"))

        with self.assertRaises(RuntimeError):
            persist_track_genres(
                connection,
                42,
                1,
                [GenrePrediction(rank=1, genre="Rock", score=0.5)],
            )

        connection.rollback.assert_called_once_with()
        connection.commit.assert_not_called()

    def test_persist_validates_predictions(self) -> None:
        connection = FakeConnection()
        with self.assertRaises(GenreDatabaseError):
            persist_track_genres(connection, 42, 1, [])
        with self.assertRaises(GenreDatabaseError):
            persist_track_genres(
                connection,
                42,
                1,
                [
                    GenrePrediction(rank=1, genre="Rock", score=0.5),
                    GenrePrediction(rank=1, genre="Pop", score=0.5),
                ],
            )
        with self.assertRaises(GenreDatabaseError):
            persist_track_genres(
                connection,
                42,
                1,
                [
                    GenrePrediction(rank=1, genre="Rock", score=0.5),
                    GenrePrediction(rank=2, genre="Rock", score=0.4),
                ],
            )
        with self.assertRaises(GenreDatabaseError):
            persist_track_genres(
                connection,
                42,
                1,
                [GenrePrediction(rank=1, genre="Rock", score=1.5)],
            )

    def test_replace_all_returns_deleted_count(self) -> None:
        connection = FakeConnection(FakeCursor(rowcount=17))

        deleted = replace_all_genres(connection)

        self.assertEqual(deleted, 17)
        self.assertIn("DELETE FROM track_genres", connection.cursor_obj.executions[0][0])
        connection.commit.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
