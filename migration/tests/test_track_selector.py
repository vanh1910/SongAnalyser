from __future__ import annotations

import hashlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

from migration.track_selector import TrackSelectionError, select_tracks


class TrackSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "source.db"
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                CREATE TABLE tracks (
                    id INTEGER PRIMARY KEY,
                    navidrome_track_id TEXT NOT NULL UNIQUE,
                    title TEXT,
                    artist TEXT,
                    artist_id TEXT,
                    album_name TEXT,
                    duration_seconds REAL,
                    year INTEGER,
                    suffix TEXT,
                    path TEXT,
                    status TEXT
                )
                """
            )
            for index in range(1, 6):
                conn.execute(
                    """
                    INSERT INTO tracks (
                        id, navidrome_track_id, title, artist, artist_id,
                        album_name, duration_seconds, year, suffix, path, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        index,
                        f"trk-{index}",
                        f"Title {index}",
                        f"Artist {index}",
                        f"artist-{index}",
                        f"Album {index}",
                        100.0 + index,
                        2000 + index,
                        "mp3",
                        f"/music/{index}.mp3",
                        "COMPLETED",
                    ),
                )
            conn.commit()
        finally:
            conn.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_random_selection_respects_limit_and_seed(self) -> None:
        first = select_tracks(self.db_path, limit=3, seed="fixed")
        second = select_tracks(self.db_path, limit=3, seed="fixed")

        self.assertEqual([track.navidrome_id for track in first], [track.navidrome_id for track in second])
        self.assertEqual(len(first), 3)
        self.assertEqual(len({track.navidrome_id for track in first}), 3)
        self.assertTrue(all(track.status == "COMPLETED" for track in first))

    def test_explicit_ids_preserve_order(self) -> None:
        tracks = select_tracks(self.db_path, track_ids=["trk-3", "trk-1"])

        self.assertEqual([track.navidrome_id for track in tracks], ["trk-3", "trk-1"])
        self.assertEqual(tracks[0].download_payload()["id"], "trk-3")
        self.assertEqual(tracks[0].download_payload()["title"], "Title 3")

    def test_missing_explicit_id_raises(self) -> None:
        with self.assertRaises(TrackSelectionError) as context:
            select_tracks(self.db_path, track_ids=["trk-1", "missing"])

        self.assertIn("missing", str(context.exception))

    def test_selection_does_not_modify_source_database(self) -> None:
        before = hashlib.sha256(self.db_path.read_bytes()).hexdigest()

        select_tracks(self.db_path, limit=2, seed=7)
        select_tracks(self.db_path, track_ids=["trk-2"])

        after = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
