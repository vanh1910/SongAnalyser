from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pipeline
from db_manager import DatabaseManager, TrackStatus
from lib_manager import NavidromeAPIError, NavidromeAuthenticationError, NavidromeNetworkError
from pipeline_config import PipelineConfig


class FakeSyncClient:
    def __init__(
        self,
        albums: list[dict[str, object]],
        tracks_by_album: dict[str, list[dict[str, object]]],
        failures: dict[str, Exception] | None = None,
        albums_error: Exception | None = None,
    ) -> None:
        self.albums = albums
        self.tracks_by_album = tracks_by_album
        self.failures = failures or {}
        self.albums_error = albums_error
        self.requested_albums: list[str] = []
        self.closed = False

    def get_all_albums(self) -> list[dict[str, object]]:
        if self.albums_error is not None:
            raise self.albums_error
        return list(self.albums)

    def get_album_tracks(self, album_id: str) -> list[dict[str, object]]:
        self.requested_albums.append(album_id)
        failure = self.failures.get(album_id)
        if failure is not None:
            raise failure
        return list(self.tracks_by_album.get(album_id, []))

    def close(self) -> None:
        self.closed = True


def _album(album_id: str, name: str = "Album") -> dict[str, object]:
    return {
        "id": album_id,
        "name": name,
        "artist": "Artist",
        "artist_id": "artist-1",
        "year": 2020,
        "song_count": 2,
    }


def _track(track_id: str, album_id: str) -> dict[str, object]:
    return {
        "id": track_id,
        "title": f"Track {track_id}",
        "artist": "Artist",
        "artist_id": "artist-1",
        "album_id": album_id,
        "album": "Album",
        "duration": 180.0,
        "year": 2020,
        "suffix": "mp3",
        "path": f"Artist/Album/{track_id}.mp3",
    }


class PipelineSyncTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.db = DatabaseManager(self.root / "test.db")
        self.db.initialize()
        self.config = PipelineConfig.from_env(
            mode="test",
            max_tracks_override=1,
            enable_genre_override=False,
        )
        self.albums = [_album("alb-1", "One"), _album("alb-2", "Two")]
        self.tracks = {
            "alb-1": [_track("trk-1", "alb-1"), _track("trk-2", "alb-1")],
            "alb-2": [_track("trk-3", "alb-2")],
        }

    def tearDown(self) -> None:
        self.db.close()
        self.tmp_dir.cleanup()

    def _track_count(self) -> int:
        row = self.db._get_conn().execute("SELECT COUNT(*) AS cnt FROM tracks").fetchone()
        assert row is not None
        return int(row["cnt"])

    def test_sync_upserts_albums_and_tracks(self) -> None:
        client = FakeSyncClient(self.albums, self.tracks)

        summary = pipeline.sync_library(self.config, self.db, client)

        self.assertEqual(summary.albums_synced, 2)
        self.assertEqual(summary.tracks_synced, 3)
        self.assertEqual(summary.albums_failed, 0)
        self.assertEqual(summary.albums_skipped, 0)
        self.assertEqual(self._track_count(), 3)
        self.assertEqual(client.requested_albums, ["alb-1", "alb-2"])

        track = self.db.get_track_by_navidrome_id("trk-1")
        assert track is not None
        self.assertEqual(track["status"], TrackStatus.PENDING.value)
        self.assertEqual(track["album_name"], "Album")

    def test_sync_continues_after_album_api_error(self) -> None:
        client = FakeSyncClient(
            self.albums,
            self.tracks,
            failures={"alb-1": NavidromeAPIError("album unavailable")},
        )

        summary = pipeline.sync_library(self.config, self.db, client)

        self.assertEqual(summary.albums_synced, 1)
        self.assertEqual(summary.tracks_synced, 1)
        self.assertEqual(summary.albums_failed, 1)
        self.assertIsNone(self.db.get_track_by_navidrome_id("trk-1"))
        self.assertIsNotNone(self.db.get_track_by_navidrome_id("trk-3"))
        self.assertEqual(client.requested_albums, ["alb-1", "alb-2"])

    def test_sync_propagates_authentication_failure(self) -> None:
        client = FakeSyncClient(
            self.albums,
            self.tracks,
            failures={"alb-1": NavidromeAuthenticationError("bad credentials")},
        )

        with self.assertRaises(NavidromeAuthenticationError):
            pipeline.sync_library(self.config, self.db, client)

        self.assertEqual(client.requested_albums, ["alb-1"])

    def test_sync_propagates_album_list_network_failure(self) -> None:
        client = FakeSyncClient(self.albums, self.tracks, albums_error=NavidromeNetworkError("offline"))

        with self.assertRaises(NavidromeNetworkError):
            pipeline.sync_library(self.config, self.db, client)

    def test_sync_skips_albums_without_id_and_duplicates(self) -> None:
        albums = [self.albums[0], {"id": "", "name": "No Id"}, self.albums[0], self.albums[1]]
        client = FakeSyncClient(albums, self.tracks)

        summary = pipeline.sync_library(self.config, self.db, client)

        self.assertEqual(summary.albums_synced, 2)
        self.assertEqual(summary.albums_skipped, 2)
        self.assertEqual(summary.tracks_synced, 3)
        self.assertEqual(client.requested_albums, ["alb-1", "alb-2"])

    def test_resync_is_idempotent_and_preserves_completed_status(self) -> None:
        client = FakeSyncClient(self.albums, self.tracks)
        pipeline.sync_library(self.config, self.db, client)

        track = self.db.get_track_by_navidrome_id("trk-1")
        assert track is not None
        self.db.mark_track_completed(int(track["id"]))

        summary = pipeline.sync_library(self.config, self.db, client)

        self.assertEqual(summary.albums_synced, 2)
        self.assertEqual(summary.tracks_synced, 3)
        self.assertEqual(self._track_count(), 3)

        resynced = self.db.get_track_by_navidrome_id("trk-1")
        assert resynced is not None
        self.assertEqual(resynced["status"], TrackStatus.COMPLETED.value)

    def test_sync_empty_library(self) -> None:
        client = FakeSyncClient([], {})

        summary = pipeline.sync_library(self.config, self.db, client)

        self.assertEqual(summary.albums_synced, 0)
        self.assertEqual(summary.tracks_synced, 0)
        self.assertEqual(self._track_count(), 0)

    def test_run_skips_sync_when_requested(self) -> None:
        client = FakeSyncClient(self.albums, self.tracks)
        runtime = pipeline.PipelineRuntime(
            config=self.config,
            db=self.db,
            client=client,  # type: ignore[arg-type]
            temp_root=self.root,
            recovered_tracks=0,
        )

        with patch.object(pipeline, "initialize_pipeline", return_value=runtime):
            with patch.object(pipeline, "sync_library") as sync_mock:
                with patch.object(pipeline, "process_tracks", return_value=pipeline.ProcessingStats()):
                    exit_code = pipeline.run(self.config, skip_sync=True)

        self.assertEqual(exit_code, pipeline.EXIT_OK)
        sync_mock.assert_not_called()
        self.assertTrue(client.closed)

    def test_run_syncs_by_default(self) -> None:
        client = FakeSyncClient(self.albums, self.tracks)
        runtime = pipeline.PipelineRuntime(
            config=self.config,
            db=self.db,
            client=client,  # type: ignore[arg-type]
            temp_root=self.root,
            recovered_tracks=0,
        )

        with patch.object(pipeline, "initialize_pipeline", return_value=runtime):
            with patch.object(pipeline, "sync_library", wraps=pipeline.sync_library) as sync_mock:
                with patch.object(pipeline, "process_tracks", return_value=pipeline.ProcessingStats()):
                    exit_code = pipeline.run(self.config)

        self.assertEqual(exit_code, pipeline.EXIT_OK)
        sync_mock.assert_called_once()
        self.assertEqual(self._track_count(), 3)


if __name__ == "__main__":
    unittest.main()
