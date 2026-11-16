from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pipeline
from db_manager import DatabaseManager, TrackStatus
from pipeline_config import PipelineConfig


class PipelineSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.db = DatabaseManager(self.root / "test.db")
        self.db.initialize()
        self.base_config = replace(
            PipelineConfig.from_env(
                mode="test",
                max_tracks_override=0,
                enable_genre_override=False,
            ),
            batch_size=50,
            max_tracks_per_run=0,
            max_retries=3,
        )

    def tearDown(self) -> None:
        self.db.close()
        self.tmp_dir.cleanup()

    def _add_track(self, track_id: str) -> int:
        self.db.upsert_album({"id": "alb-1", "name": "Album"})
        return self.db.upsert_track(
            {
                "id": track_id,
                "title": f"Track {track_id}",
                "album_id": "alb-1",
                "duration": 120.0,
                "suffix": "mp3",
                "path": f"Album/{track_id}.mp3",
            }
        )

    def _drain(self, config: PipelineConfig, *, repair_missing: bool = False) -> tuple[list[dict], pipeline.SelectionStats]:
        stats = pipeline.SelectionStats()
        tracks = list(
            pipeline.iter_eligible_tracks(
                config,
                self.db,
                repair_missing=repair_missing,
                stats=stats,
            )
        )
        return tracks, stats

    def test_selects_pending_tracks_and_respects_limit(self) -> None:
        for index in range(3):
            self._add_track(f"trk-{index}")

        config = replace(self.base_config, batch_size=2, max_tracks_per_run=2)
        tracks, stats = self._drain(config)

        self.assertEqual(len(tracks), 2)
        self.assertEqual(stats.selected_primary, 2)
        self.assertEqual(stats.selected, 2)

    def test_completed_tracks_are_not_selected(self) -> None:
        first = self._add_track("trk-1")
        self._add_track("trk-2")
        self.db.mark_track_completed(first)

        tracks, stats = self._drain(self.base_config)

        self.assertEqual(len(tracks), 1)
        self.assertNotEqual(int(tracks[0]["id"]), first)
        self.assertEqual(stats.selected, 1)

    def test_failed_tracks_respect_cooldown(self) -> None:
        first = self._add_track("trk-1")
        second = self._add_track("trk-2")
        self.db.mark_track_failed(first, "download failed", retry_after_seconds=3600)
        self.db.mark_track_failed(second, "download failed", retry_after_seconds=3600)

        tracks, _ = self._drain(self.base_config)
        self.assertEqual(tracks, [])

        conn = self.db._get_conn()
        conn.execute("UPDATE tracks SET next_retry_at = '2000-01-01T00:00:00+00:00'")
        conn.commit()

        tracks, stats = self._drain(self.base_config)
        self.assertEqual(len(tracks), 2)
        self.assertTrue(all(track["status"] == TrackStatus.FAILED.value for track in tracks))
        self.assertEqual(stats.selected_primary, 2)

    def test_retry_exhausted_track_does_not_block_later_tracks(self) -> None:
        exhausted = self._add_track("trk-exhausted")
        self.db.mark_track_failed(exhausted, "permanent failure", retry_after_seconds=0)
        self._add_track("trk-1")
        self._add_track("trk-2")

        config = replace(self.base_config, batch_size=1, max_retries=1)
        tracks, stats = self._drain(config)

        selected_ids = {track["navidrome_track_id"] for track in tracks}
        self.assertEqual(selected_ids, {"trk-1", "trk-2"})
        self.assertEqual(stats.skipped_retry_exhausted, 1)
        self.assertEqual(stats.selected_primary, 2)

    def test_pending_track_is_not_capped_by_attempts(self) -> None:
        track_id = self._add_track("trk-1")
        conn = self.db._get_conn()
        conn.execute(
            "UPDATE tracks SET processing_attempts = 9, status = ? WHERE id = ?",
            (TrackStatus.PENDING.value, track_id),
        )
        conn.commit()

        tracks, stats = self._drain(replace(self.base_config, max_retries=1))

        self.assertEqual(len(tracks), 1)
        self.assertEqual(stats.skipped_retry_exhausted, 0)

    def test_processing_one_track_advances_the_batch(self) -> None:
        for index in range(5):
            self._add_track(f"trk-{index}")

        config = replace(self.base_config, batch_size=2)
        selected: list[str] = []
        for track in pipeline.iter_eligible_tracks(config, self.db):
            selected.append(track["navidrome_track_id"])
            self.db.mark_track_completed(int(track["id"]))

        self.assertEqual(len(selected), 5)
        self.assertEqual(len(set(selected)), 5)

    def test_repair_missing_selects_only_completed_tracks_without_embeddings(self) -> None:
        missing = self._add_track("trk-missing")
        self._add_track("trk-has-embedding")
        self.db.mark_track_completed(missing)
        embedded = self.db.get_track_by_navidrome_id("trk-has-embedding")
        assert embedded is not None
        embedded_id = int(embedded["id"])
        self.db.mark_track_completed(embedded_id)
        self.db.save_embedding(
            track_id=embedded_id,
            embedding_kind="frame",
            model_name=self.base_config.embedding_model_name,
            model_version=self.base_config.embedding_model_version,
            values=[[0.1, 0.2, 0.3]],
        )

        tracks, stats = self._drain(self.base_config, repair_missing=True)

        self.assertEqual([track["navidrome_track_id"] for track in tracks], ["trk-missing"])
        self.assertEqual(stats.selected_repair, 1)
        self.assertEqual(stats.selected_primary, 0)

    def test_repair_missing_is_opt_in(self) -> None:
        track_id = self._add_track("trk-1")
        self.db.mark_track_completed(track_id)

        tracks, stats = self._drain(self.base_config)

        self.assertEqual(tracks, [])
        self.assertEqual(stats.selected_repair, 0)

    def test_repair_pass_respects_track_limit(self) -> None:
        for index in range(3):
            track_id = self._add_track(f"trk-{index}")
            self.db.mark_track_completed(track_id)

        config = replace(self.base_config, batch_size=2, max_tracks_per_run=2)
        tracks, stats = self._drain(config, repair_missing=True)

        self.assertEqual(len(tracks), 2)
        self.assertEqual(stats.selected_repair, 2)


if __name__ == "__main__":
    unittest.main()
