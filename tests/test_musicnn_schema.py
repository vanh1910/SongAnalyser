from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from db_manager import DatabaseManager


class MusicNNSchemaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(Path(self.tmp_dir.name) / "test.db")

    def tearDown(self) -> None:
        self.db.close()
        self.tmp_dir.cleanup()

    def test_initialize_creates_v2_schema_with_tag_predictions(self) -> None:
        self.db.initialize()
        conn = self.db._get_conn()

        version = conn.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
        self.assertIsNotNone(version)
        self.assertEqual(int(version["version"]), 2)

        columns = {row["name"] for row in conn.execute("PRAGMA table_info(tag_predictions)")}
        self.assertTrue(
            {
                "track_id",
                "model_name",
                "model_version",
                "labels_json",
                "scores_blob",
                "scores_dtype",
                "scores_len",
                "created_at",
            }.issubset(columns)
        )

    def test_initialize_adds_tag_table_to_v1_db_without_data_loss(self) -> None:
        self.db.initialize()
        self.db.upsert_album({"id": "alb-1", "name": "Album One"})
        self.db.upsert_track(
            {
                "id": "trk-1",
                "album_id": "alb-1",
                "title": "Track One",
                "suffix": "mp3",
                "path": "Album One/Track One.mp3",
            }
        )

        conn = self.db._get_conn()
        conn.execute("DROP TABLE tag_predictions")
        conn.execute("UPDATE schema_version SET version = 1")
        conn.commit()

        self.db.initialize()
        conn = self.db._get_conn()

        version = conn.execute("SELECT version FROM schema_version WHERE id = 1").fetchone()
        self.assertEqual(int(version["version"]), 2)
        self.assertIsNotNone(
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'tag_predictions'"
            ).fetchone()
        )
        self.assertIsNotNone(self.db.get_track_by_navidrome_id("trk-1"))


if __name__ == "__main__":
    unittest.main()
