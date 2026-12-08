from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

from migration.genres.mapping import (
    CheckpointRow,
    GenreMappingError,
    build_mapping,
    read_checkpoint_rows,
)


class BuildMappingTests(unittest.TestCase):
    def test_only_migrated_rows_with_resolvable_mbids_become_candidates(self) -> None:
        rows = [
            CheckpointRow("n1", 1, "MIGRATED", "mbid-a"),
            CheckpointRow("n2", 2, "MIGRATED", "mbid-a"),
            CheckpointRow("n3", 3, "MIGRATED", "mbid-missing"),
            CheckpointRow("n4", 4, "MIGRATED", None),
            CheckpointRow("n5", 5, "MIGRATED", "mbid-b"),
            CheckpointRow("n6", 99, "MIGRATED", "mbid-c"),
            CheckpointRow("n7", 7, "NO_MATCH", None),
            CheckpointRow("n8", 8, "FAILED", None),
        ]
        source_ids = {"n1": 1, "n2": 2, "n3": 3, "n6": 6}
        target_ids = {"mbid-a": 10, "mbid-b": 20, "mbid-c": 30}

        result = build_mapping(rows, source_ids, target_ids)

        self.assertEqual(
            [(item.target_track_id, item.navidrome_track_id) for item in result.candidates],
            [(10, "n1"), (10, "n2"), (30, "n6")],
        )
        summary = result.summary
        self.assertEqual(summary.checkpoint_rows, 8)
        self.assertEqual(
            summary.status_counts,
            {"FAILED": 1, "MIGRATED": 6, "NO_MATCH": 1},
        )
        self.assertEqual(summary.migrated_without_mbid, 1)
        self.assertEqual(summary.target_mbid_missing, 1)
        self.assertEqual(summary.source_track_missing, 1)
        self.assertEqual(summary.local_id_mismatches, 1)
        self.assertEqual(summary.candidates, 3)
        self.assertEqual(summary.duplicate_target_groups, 1)
        self.assertEqual(summary.duplicate_candidates, 1)

    def test_empty_checkpoint_is_valid(self) -> None:
        result = build_mapping([], {}, {})

        self.assertEqual(result.candidates, ())
        self.assertEqual(result.summary.checkpoint_rows, 0)
        self.assertEqual(result.summary.status_counts, {})

    def test_mbids_are_compared_case_insensitively(self) -> None:
        rows = [CheckpointRow("n1", 1, "MIGRATED", "ABC-DEF")]
        result = build_mapping(rows, {"n1": 1}, {"abc-def": 42})

        self.assertEqual(result.candidates[0].target_track_id, 42)


class ReadCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "checkpoint.sqlite3"
        connection = sqlite3.connect(self.path)
        connection.execute(
            """
            CREATE TABLE migration_checkpoint (
                navidrome_track_id TEXT PRIMARY KEY,
                local_track_id INTEGER,
                status TEXT NOT NULL,
                primary_mbid TEXT
            )
            """
        )
        connection.executemany(
            "INSERT INTO migration_checkpoint VALUES (?, ?, ?, ?)",
            [
                ("n2", 2, "MIGRATED", "mbid-2"),
                ("n1", 1, "NO_MATCH", None),
            ],
        )
        connection.commit()
        connection.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_reads_rows_in_stable_order_without_changing_bytes(self) -> None:
        before = hashlib.sha256(self.path.read_bytes()).hexdigest()

        rows = read_checkpoint_rows(self.path)

        after = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.assertEqual(before, after)
        self.assertEqual([row.navidrome_track_id for row in rows], ["n1", "n2"])
        self.assertEqual(rows[1].local_track_id, 2)
        self.assertEqual(rows[1].primary_mbid, "mbid-2")

    def test_missing_checkpoint_is_reported(self) -> None:
        with self.assertRaises(GenreMappingError):
            read_checkpoint_rows(Path(self.tmp.name) / "missing.sqlite3")

    def test_missing_table_is_reported(self) -> None:
        path = Path(self.tmp.name) / "empty.sqlite3"
        sqlite3.connect(path).close()

        with self.assertRaises(GenreMappingError) as context:
            read_checkpoint_rows(path)
        self.assertIn("migration_checkpoint", str(context.exception))


if __name__ == "__main__":
    unittest.main()
