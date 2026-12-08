from __future__ import annotations

import hashlib
import json
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from migration.genres.source import (
    GenreSourceError,
    iter_genre_predictions,
    open_read_only,
    read_source_track_ids,
)


def pack_scores(scores: list[float]) -> bytes:
    return struct.pack(f"<{len(scores)}f", *scores)


def create_source(path: Path, *, include_navidrome: bool = True) -> None:
    connection = sqlite3.connect(path)
    navidrome_column = (
        "navidrome_track_id TEXT NOT NULL" if include_navidrome else "title TEXT"
    )
    connection.executescript(
        f"""
        CREATE TABLE tracks (
            id INTEGER PRIMARY KEY,
            {navidrome_column}
        );
        CREATE TABLE genre_predictions (
            id INTEGER PRIMARY KEY,
            track_id INTEGER NOT NULL,
            model_name TEXT NOT NULL,
            model_version TEXT NOT NULL,
            labels_json TEXT NOT NULL,
            scores_blob BLOB NOT NULL,
            scores_dtype TEXT NOT NULL,
            scores_len INTEGER NOT NULL
        );
        """
    )
    connection.executemany(
        "INSERT INTO tracks (id, navidrome_track_id) VALUES (?, ?)"
        if include_navidrome
        else "INSERT INTO tracks (id, title) VALUES (?, ?)",
        [(1, "n1"), (2, "n2"), (3, "n3")],
    )
    rows = [
        (1, 1, "genre-a", "1", json.dumps(["a", "b"]), pack_scores([0.2, 0.8]), "float32", 2),
        (2, 2, "genre-a", "1", json.dumps(["c"]), pack_scores([0.9]), "float32", 1),
        (3, 3, "genre-a", "2", json.dumps(["d"]), pack_scores([0.7]), "float32", 1),
        (4, 1, "genre-b", "1", json.dumps(["e"]), pack_scores([0.6]), "float32", 1),
    ]
    connection.executemany(
        "INSERT INTO genre_predictions "
        "(id, track_id, model_name, model_version, labels_json, scores_blob, "
        "scores_dtype, scores_len) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    connection.commit()
    connection.close()


class GenreSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "source.db"
        create_source(self.path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_reads_track_id_mapping_in_stable_order(self) -> None:
        self.assertEqual(read_source_track_ids(self.path), {"n1": 1, "n2": 2, "n3": 3})

    def test_iterates_only_the_requested_model_in_stable_order(self) -> None:
        rows = list(
            iter_genre_predictions(
                self.path,
                model_name="genre-a",
                model_version="1",
            )
        )

        self.assertEqual([row.navidrome_track_id for row in rows], ["n1", "n2"])
        self.assertEqual(rows[0].labels_json, json.dumps(["a", "b"]))
        self.assertEqual(rows[0].scores_len, 2)
        self.assertEqual(rows[0].scores_dtype, "float32")

    def test_navidrome_id_filter_is_applied(self) -> None:
        rows = list(
            iter_genre_predictions(
                self.path,
                model_name="genre-a",
                model_version="1",
                navidrome_ids={"n2"},
            )
        )

        self.assertEqual([row.navidrome_track_id for row in rows], ["n2"])

    def test_source_bytes_are_unchanged(self) -> None:
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()

        list(
            iter_genre_predictions(
                self.path,
                model_name="genre-a",
                model_version="1",
            )
        )

        after = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(before, after)

    def test_connection_is_query_only(self) -> None:
        connection = open_read_only(self.path)
        try:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM tracks")
        finally:
            connection.close()

    def test_missing_columns_are_reported(self) -> None:
        path = Path(self.tmp.name) / "missing-column.db"
        create_source(path, include_navidrome=False)

        with self.assertRaises(GenreSourceError) as context:
            read_source_track_ids(path)
        self.assertIn("navidrome_track_id", str(context.exception))

    def test_duplicate_navidrome_ids_are_reported(self) -> None:
        path = Path(self.tmp.name) / "duplicates.db"
        create_source(path)
        connection = sqlite3.connect(path)
        connection.execute("INSERT INTO tracks (id, navidrome_track_id) VALUES (4, 'n1')")
        connection.commit()
        connection.close()

        with self.assertRaises(GenreSourceError):
            read_source_track_ids(path)

    def test_missing_database_is_reported(self) -> None:
        with self.assertRaises(GenreSourceError):
            read_source_track_ids(Path(self.tmp.name) / "missing.db")


if __name__ == "__main__":
    unittest.main()
