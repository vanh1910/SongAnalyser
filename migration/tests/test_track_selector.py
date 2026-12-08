from __future__ import annotations

import hashlib
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from migration.track_selector import (
    TrackSelectionError,
    iter_tracks,
    select_tracks,
)


EMBEDDING_DIM = 1280


def embedding_blob(value: float, dim: int = EMBEDDING_DIM) -> bytes:
    return struct.pack(f"<{dim}f", *([value] * dim))


class TrackSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "source.db"
        conn = sqlite3.connect(self.db_path)
        try:
            conn.executescript(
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
                );

                CREATE TABLE track_embeddings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id INTEGER NOT NULL,
                    embedding_kind TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    dtype TEXT NOT NULL,
                    dim INTEGER,
                    frames INTEGER,
                    frame_dim INTEGER,
                    pooling TEXT,
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            for index in range(1, 11):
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

            # Tracks 1-5 have the qualifying pooled EffNet embedding.
            for index in range(1, 6):
                self._insert_embedding(
                    conn,
                    track_id=index,
                    blob=embedding_blob(float(index)),
                )

            # Tracks 6-10 exercise each filter dimension.
            self._insert_embedding(
                conn,
                track_id=6,
                embedding_kind="frame",
                dim=None,
                frames=2,
                frame_dim=EMBEDDING_DIM,
                pooling=None,
                blob=embedding_blob(6.0) * 2,
            )
            self._insert_embedding(
                conn,
                track_id=7,
                model_name="other-effnet",
                blob=embedding_blob(7.0),
            )
            self._insert_embedding(
                conn,
                track_id=8,
                model_version="2",
                blob=embedding_blob(8.0),
            )
            self._insert_embedding(
                conn,
                track_id=9,
                pooling="median",
                blob=embedding_blob(9.0),
            )
            self._insert_embedding(
                conn,
                track_id=10,
                dim=64,
                blob=embedding_blob(10.0, dim=64),
            )
            conn.commit()
        finally:
            conn.close()

    def _insert_embedding(
        self,
        conn: sqlite3.Connection,
        *,
        track_id: int,
        embedding_kind: str = "pooled",
        model_name: str = "discogs-effnet-bs64",
        model_version: str = "1",
        dim: int | None = EMBEDDING_DIM,
        frames: int | None = None,
        frame_dim: int | None = None,
        pooling: str | None = "mean",
        blob: bytes,
    ) -> None:
        conn.execute(
            """
            INSERT INTO track_embeddings (
                track_id, embedding_kind, model_name, model_version, dtype,
                dim, frames, frame_dim, pooling, embedding_blob, created_at
            ) VALUES (?, ?, ?, ?, 'float32', ?, ?, ?, ?, ?, '2026-01-01T00:00:00Z')
            """,
            (
                track_id,
                embedding_kind,
                model_name,
                model_version,
                dim,
                frames,
                frame_dim,
                pooling,
                blob,
            ),
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_selection_is_ordered_by_local_track_id(self) -> None:
        tracks = select_tracks(self.db_path, limit=3)

        self.assertEqual([track.navidrome_id for track in tracks], ["trk-1", "trk-2", "trk-3"])
        self.assertTrue(all(track.status == "COMPLETED" for track in tracks))

    def test_iter_tracks_batches_without_changing_order(self) -> None:
        tracks = list(iter_tracks(self.db_path, limit=5, batch_size=2))

        self.assertEqual(
            [track.navidrome_id for track in tracks],
            [f"trk-{index}" for index in range(1, 6)],
        )
        self.assertEqual(
            [track.embedding_blob for track in tracks],
            [embedding_blob(float(index)) for index in range(1, 6)],
        )

    def test_selection_returns_only_qualifying_effnet_embeddings(self) -> None:
        tracks = select_tracks(self.db_path, limit=100)

        self.assertEqual(
            {track.navidrome_id for track in tracks},
            {f"trk-{index}" for index in range(1, 6)},
        )
        for track in tracks:
            self.assertEqual(track.embedding_dim, EMBEDDING_DIM)
            self.assertEqual(track.embedding_blob, embedding_blob(float(track.local_id)))

    def test_embedding_filters_are_configurable(self) -> None:
        other_model = select_tracks(
            self.db_path,
            limit=100,
            embedding_model_name="other-effnet",
        )
        self.assertEqual([track.navidrome_id for track in other_model], ["trk-7"])

        dim_64 = select_tracks(self.db_path, limit=100, embedding_dim=64)
        self.assertEqual([track.navidrome_id for track in dim_64], ["trk-10"])
        self.assertEqual(dim_64[0].embedding_dim, 64)
        self.assertEqual(dim_64[0].embedding_blob, embedding_blob(10.0, dim=64))

    def test_exclusion_skips_checkpointed_tracks(self) -> None:
        tracks = select_tracks(
            self.db_path,
            limit=100,
            exclude_navidrome_ids=["trk-1", "trk-2", "trk-3"],
        )

        self.assertEqual(
            [track.navidrome_id for track in tracks],
            ["trk-4", "trk-5"],
        )

    def test_limit_applies_after_exclusion(self) -> None:
        tracks = select_tracks(
            self.db_path,
            limit=2,
            exclude_navidrome_ids=["trk-1", "trk-2"],
        )

        self.assertEqual([track.navidrome_id for track in tracks], ["trk-3", "trk-4"])

    def test_exclusion_is_empty_by_default(self) -> None:
        tracks = select_tracks(self.db_path, limit=100)
        self.assertEqual(len(tracks), 5)

    def test_explicit_ids_preserve_order(self) -> None:
        tracks = select_tracks(self.db_path, track_ids=["trk-3", "trk-1"])

        self.assertEqual([track.navidrome_id for track in tracks], ["trk-3", "trk-1"])
        self.assertEqual(tracks[0].download_payload()["id"], "trk-3")
        self.assertEqual(tracks[0].download_payload()["title"], "Title 3")

    def test_missing_explicit_id_raises(self) -> None:
        with self.assertRaises(TrackSelectionError) as context:
            select_tracks(self.db_path, track_ids=["trk-1", "missing"])

        self.assertIn("missing", str(context.exception))
        self.assertIn("not found", str(context.exception))

    def test_explicit_id_without_qualifying_embedding_raises(self) -> None:
        with self.assertRaises(TrackSelectionError) as context:
            select_tracks(self.db_path, track_ids=["trk-1", "trk-6"])

        message = str(context.exception)
        self.assertIn("trk-6", message)
        self.assertIn("no eligible pooled discogs-effnet-bs64", message)

    def test_selected_track_to_dict_omits_embedding_blob(self) -> None:
        track = select_tracks(self.db_path, track_ids=["trk-1"])[0]
        payload = track.to_dict()

        self.assertNotIn("embedding_blob", payload)
        self.assertEqual(payload["embedding_dim"], EMBEDDING_DIM)
        self.assertEqual(payload["navidrome_id"], "trk-1")

    def test_selection_does_not_modify_source_database(self) -> None:
        before = hashlib.sha256(self.db_path.read_bytes()).hexdigest()

        select_tracks(self.db_path, limit=2)
        select_tracks(self.db_path, track_ids=["trk-2"])

        after = hashlib.sha256(self.db_path.read_bytes()).hexdigest()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
