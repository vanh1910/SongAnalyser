from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from db_manager import (
    DatabaseManager,
    TrackStatus,
    deserialize_float32_matrix,
    deserialize_float32_vector,
    serialize_float32_matrix,
)


class DatabaseManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test.db"
        self.db = DatabaseManager(self.db_path)
        self.db.initialize()

    def tearDown(self) -> None:
        self.db.close()
        self.tmp_dir.cleanup()

    def _sample_album(self) -> dict[str, object]:
        return {
            "id": "alb-1",
            "name": "Album One",
            "artist": "Artist A",
            "artist_id": "artist-1",
            "year": 2022,
            "song_count": 10,
        }

    def _sample_track(self) -> dict[str, object]:
        return {
            "id": "trk-1",
            "title": "Track One",
            "artist": "Artist A",
            "artist_id": "artist-1",
            "album_id": "alb-1",
            "album": "Album One",
            "duration": 212.5,
            "year": 2022,
            "suffix": "mp3",
            "path": "Artist A/Album One/Track One.mp3",
        }

    def test_album_track_upsert_and_get(self) -> None:
        album_id = self.db.upsert_album(self._sample_album())
        self.assertGreater(album_id, 0)

        track_id = self.db.upsert_track(self._sample_track())
        self.assertGreater(track_id, 0)

        got = self.db.get_track_by_navidrome_id("trk-1")
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got["navidrome_track_id"], "trk-1")
        self.assertEqual(got["status"], TrackStatus.PENDING.value)

    def test_idempotent_upsert_track(self) -> None:
        self.db.upsert_album(self._sample_album())
        first_id = self.db.upsert_track(self._sample_track())

        updated = self._sample_track()
        updated["title"] = "Track One (Remastered)"
        second_id = self.db.upsert_track(updated)

        self.assertEqual(first_id, second_id)
        got = self.db.get_track_by_navidrome_id("trk-1")
        self.assertIsNotNone(got)
        assert got is not None
        self.assertEqual(got["title"], "Track One (Remastered)")

    def test_embedding_roundtrip_pooled_and_frame(self) -> None:
        self.db.upsert_album(self._sample_album())
        track_local_id = self.db.upsert_track(self._sample_track())

        pooled = [0.1, 0.2, 0.3, 0.4]
        self.db.save_embedding(
            track_id=track_local_id,
            embedding_kind="pooled",
            model_name="discogs-effnet",
            model_version="1.0",
            values=pooled,
            pooling="mean",
        )

        pooled_row = self.db.get_embedding(
            track_id=track_local_id,
            embedding_kind="pooled",
            model_name="discogs-effnet",
            model_version="1.0",
            pooling="mean",
        )
        self.assertIsNotNone(pooled_row)
        assert pooled_row is not None
        pooled_values = deserialize_float32_vector(pooled_row["embedding_blob"], pooled_row["dim"])
        self.assertEqual(len(pooled_values), len(pooled))
        self.assertAlmostEqual(pooled_values[0], pooled[0], places=6)

        frame_matrix = [
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ]
        self.db.save_embedding(
            track_id=track_local_id,
            embedding_kind="frame",
            model_name="discogs-effnet",
            model_version="1.0",
            values=frame_matrix,
        )

        frame_row = self.db.get_embedding(
            track_id=track_local_id,
            embedding_kind="frame",
            model_name="discogs-effnet",
            model_version="1.0",
        )
        self.assertIsNotNone(frame_row)
        assert frame_row is not None
        decoded_matrix = deserialize_float32_matrix(
            frame_row["embedding_blob"],
            frame_row["frames"],
            frame_row["frame_dim"],
        )
        self.assertEqual(decoded_matrix[0][0], 1.0)
        self.assertEqual(decoded_matrix[1][2], 6.0)

    def test_genre_prediction_save_and_load(self) -> None:
        self.db.upsert_album(self._sample_album())
        track_local_id = self.db.upsert_track(self._sample_track())

        labels = ["rock", "electronic", "jazz"]
        scores = [0.8, 0.15, 0.05]
        self.db.save_genre_predictions(
            track_id=track_local_id,
            labels=labels,
            scores=scores,
            model_name="genre-model",
            model_version="2.1",
        )

        row = self.db.get_genre_predictions(
            track_id=track_local_id,
            model_name="genre-model",
            model_version="2.1",
        )
        self.assertIsNotNone(row)
        assert row is not None
        loaded_labels = json.loads(row["labels_json"])
        loaded_scores = deserialize_float32_vector(row["scores_blob"], row["scores_len"])
        self.assertEqual(loaded_labels, labels)
        self.assertAlmostEqual(loaded_scores[0], scores[0], places=6)

    def test_recover_stale_processing(self) -> None:
        self.db.upsert_album(self._sample_album())
        track_local_id = self.db.upsert_track(self._sample_track())

        self.db.mark_track_processing(track_local_id)
        recovered = self.db.recover_stale_processing(max_age_seconds=1)
        self.assertEqual(recovered, 0)

        conn = self.db._get_conn()  # test-only direct state setup
        conn.execute(
            """
            UPDATE tracks
            SET processing_started_at = '2000-01-01T00:00:00+00:00', status = ?
            WHERE id = ?
            """,
            (TrackStatus.PROCESSING.value, track_local_id),
        )
        conn.commit()

        recovered = self.db.recover_stale_processing(max_age_seconds=10)
        self.assertEqual(recovered, 1)

        row = self.db.get_track_by_navidrome_id("trk-1")
        self.assertIsNotNone(row)
        assert row is not None
        self.assertEqual(row["status"], TrackStatus.PENDING.value)

    def test_failed_cooldown_in_unprocessed_query(self) -> None:
        self.db.upsert_album(self._sample_album())
        track_local_id = self.db.upsert_track(self._sample_track())

        self.db.mark_track_failed(track_local_id, "decode error", retry_after_seconds=3600)
        items = self.db.get_unprocessed_tracks(limit=20)
        self.assertEqual(len(items), 0)

        conn = self.db._get_conn()
        conn.execute(
            "UPDATE tracks SET next_retry_at = '2000-01-01T00:00:00+00:00' WHERE id = ?",
            (track_local_id,),
        )
        conn.commit()

        items = self.db.get_unprocessed_tracks(limit=20)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["status"], TrackStatus.FAILED.value)

    def _embedding_row_count(self, track_id: int) -> int:
        row = self.db._get_conn().execute(
            "SELECT COUNT(*) AS cnt FROM track_embeddings WHERE track_id = ?",
            (track_id,),
        ).fetchone()
        assert row is not None
        return int(row["cnt"])

    def test_repeated_frame_embedding_save_stays_single_row(self) -> None:
        self.db.upsert_album(self._sample_album())
        track_id = self.db.upsert_track(self._sample_track())

        for value in (1.0, 2.0):
            self.db.save_embedding(
                track_id=track_id,
                embedding_kind="frame",
                model_name="discogs-effnet",
                model_version="1.0",
                values=[[value, value + 0.5]],
            )

        self.assertEqual(self._embedding_row_count(track_id), 1)
        row = self.db.get_embedding(
            track_id=track_id,
            embedding_kind="frame",
            model_name="discogs-effnet",
            model_version="1.0",
        )
        assert row is not None
        decoded = deserialize_float32_matrix(row["embedding_blob"], row["frames"], row["frame_dim"])
        self.assertEqual(decoded[0][0], 2.0)

    def test_repeated_pooled_embedding_save_stays_single_row(self) -> None:
        self.db.upsert_album(self._sample_album())
        track_id = self.db.upsert_track(self._sample_track())

        for value in (0.25, 0.75):
            self.db.save_embedding(
                track_id=track_id,
                embedding_kind="pooled",
                model_name="discogs-effnet",
                model_version="1.0",
                values=[value, value],
                pooling="mean",
            )

        self.assertEqual(self._embedding_row_count(track_id), 1)
        row = self.db.get_embedding(
            track_id=track_id,
            embedding_kind="pooled",
            model_name="discogs-effnet",
            model_version="1.0",
            pooling="mean",
        )
        assert row is not None
        self.assertAlmostEqual(deserialize_float32_vector(row["embedding_blob"], row["dim"])[0], 0.75, places=6)

    def test_initialize_deduplicates_legacy_frame_rows(self) -> None:
        self.db.upsert_album(self._sample_album())
        track_id = self.db.upsert_track(self._sample_track())

        conn = self.db._get_conn()
        for value in (1.0, 2.0):
            blob, frames, frame_dim = serialize_float32_matrix([[value]])
            conn.execute(
                """
                INSERT INTO track_embeddings (
                    track_id, embedding_kind, model_name, model_version, dtype,
                    dim, frames, frame_dim, pooling, embedding_blob, created_at
                ) VALUES (?, 'frame', 'discogs-effnet', '1.0', 'float32', NULL, ?, ?, NULL, ?, '2026-01-01T00:00:00+00:00')
                """,
                (track_id, frames, frame_dim, blob),
            )
        conn.commit()
        self.assertEqual(self._embedding_row_count(track_id), 2)

        self.db.initialize()

        self.assertEqual(self._embedding_row_count(track_id), 1)
        row = self.db.get_embedding(
            track_id=track_id,
            embedding_kind="frame",
            model_name="discogs-effnet",
            model_version="1.0",
        )
        assert row is not None
        self.assertEqual(deserialize_float32_matrix(row["embedding_blob"], row["frames"], row["frame_dim"])[0][0], 2.0)


if __name__ == "__main__":
    unittest.main()
