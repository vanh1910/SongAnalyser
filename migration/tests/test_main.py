from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock, patch

from migration.checkpoint import open_checkpoint
from migration.config import MigrationConfigError, PoCConfig
from migration.main import main
from migration.metadata_provider import APIConfigError, APIError
from migration.models import (
    AcoustIDLookupResult,
    AcoustIDMatch,
    FingerprintResult,
    MusicBrainzLookupResult,
    MusicBrainzRecordingLookup,
    SelectedTrack,
)


def make_track(track_id: str) -> SelectedTrack:
    return SelectedTrack(
        local_id=int(track_id),
        navidrome_id=track_id,
        title=f"Title {track_id}",
        artist=f"Artist {track_id}",
        artist_id=f"artist-{track_id}",
        album=f"Album {track_id}",
        duration_seconds=120.0,
        year=2020,
        suffix="mp3",
        path=f"/music/{track_id}.mp3",
        status="COMPLETED",
        embedding_blob=struct.pack("<1280f", *([1.0] * 1280)),
        embedding_dim=1280,
    )


def make_config(root: Path) -> PoCConfig:
    return PoCConfig(
        source_db_path=root / "source.db",
        temp_dir=root / "temp",
        output_dir=root / "output",
        fpcalc_binary="fpcalc",
        acoustid_api_key="test-key",
        acoustid_user_key=None,
        acoustid_meta="recordings releases releasegroups isrcs",
        acoustid_delay_seconds=0.0,
        acoustid_timeout_seconds=5.0,
        acoustid_max_retries=0,
        acoustid_retry_backoff_seconds=0.0,
        musicbrainz_user_agent="SongAnalyserPoC/0.1",
        musicbrainz_contact="test@example.com",
        musicbrainz_delay_seconds=1.0,
        musicbrainz_recording_includes="artist-credits",
        musicbrainz_artist_includes="aliases",
        request_timeout_seconds=5.0,
        fingerprint_timeout_seconds=30.0,
        max_retries=0,
        retry_backoff_seconds=0.0,
        download_format="wav",
        download_max_bitrate=None,
        use_download_endpoint=False,
        log_level="CRITICAL",
        checkpoint_path=root / "checkpoint.sqlite3",
    )


def make_acoustid_result() -> AcoustIDLookupResult:
    match = AcoustIDMatch(
        acoustid_id="acoustid-1",
        score=0.95,
        recording_mbid="recording-1",
        recording_raw={"id": "recording-1", "title": "Title from AcoustID"},
        result_raw={"id": "acoustid-1", "score": 0.95},
    )
    return AcoustIDLookupResult(
        status="ok",
        raw_response={"status": "ok", "results": [match.result_raw]},
        matches=(match,),
        request={"duration": 120, "meta": "recordings"},
    )


def make_no_match_acoustid_result() -> AcoustIDLookupResult:
    return AcoustIDLookupResult(
        status="ok",
        raw_response={"status": "ok", "results": [{"id": "acoustid-1", "score": 0.42}]},
        matches=(),
        request={"duration": 120, "meta": "recordings releases releasegroups isrcs"},
    )


def make_musicbrainz_result() -> MusicBrainzLookupResult:
    return MusicBrainzLookupResult(
        recordings=(
            MusicBrainzRecordingLookup(
                mbid="recording-1",
                raw_response={"id": "recording-1", "title": "Title from MusicBrainz"},
                extracted={"mbid": "recording-1", "title": "Title from MusicBrainz"},
            ),
        ),
        artists=(),
    )


class MainTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "source.db").write_bytes(b"fake db")
        self.config = make_config(self.root)
        self.tracks = [make_track("1"), make_track("2")]
        self.download_dirs: list[Path] = []

        self.client = Mock()
        self.client.temp_dir = self.root / "client-temp"
        self.client.temp_dir.mkdir(parents=True, exist_ok=True)
        self.client.test_connection.return_value = True
        self.client.inspect_audio_file.return_value = {"exists": True, "valid": True}

        def download_track(track, *, temp_dir, **kwargs):
            directory = Path(temp_dir)
            self.download_dirs.append(directory)
            audio_path = directory / "audio.wav"
            audio_path.write_bytes(b"audio")
            return str(audio_path)

        self.client.download_track.side_effect = download_track
        self.client.cleanup_temp_file.side_effect = lambda path: Path(path).unlink(missing_ok=True)

        self.acoustid_client = Mock()
        self.acoustid_client.lookup.return_value = make_acoustid_result()
        self.musicbrainz_client = Mock()
        self.musicbrainz_client.lookup_recordings.return_value = make_musicbrainz_result()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _patches(self, tracks=None, config=None):
        selected = self.tracks if tracks is None else tracks
        return (
            patch("migration.main.load_config", return_value=config or self.config),
            patch(
                "migration.main.iter_tracks",
                side_effect=lambda *args, **kwargs: iter(selected),
            ),
            patch("migration.main._resolve_fpcalc", return_value="/usr/bin/fpcalc"),
            patch("migration.main.NavidromeClient", return_value=self.client),
            patch("migration.main.AcoustIDClient", return_value=self.acoustid_client),
            patch("migration.main.MusicBrainzClient", return_value=self.musicbrainz_client),
            patch(
                "migration.main.fingerprint_file",
                return_value=FingerprintResult(
                    value="AQAB",
                    duration_seconds=120,
                    audio_sha256="a" * 64,
                ),
            ),
        )

    def _run(self, tracks=None, argv=None, config=None, extra_patches=()):
        patches = self._patches(tracks, config) + tuple(extra_patches)
        with contextlib.ExitStack() as stack:
            mocks = [stack.enter_context(item) for item in patches]
            stack.enter_context(patch.dict(os.environ, {}, clear=False))
            with redirect_stdout(io.StringIO()):
                exit_code = main(argv or ["--limit", "2"])
        return exit_code, mocks

    def _load_only_output(self):
        files = list(self.config.output_dir.glob("poc-*.json"))
        self.assertEqual(len(files), 1)
        return json.loads(files[0].read_text(encoding="utf-8"))

    def test_happy_path_exports_raw_responses_and_cleans_up(self) -> None:
        exit_code, _ = self._run()

        self.assertEqual(exit_code, 0)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["selected"], 2)
        self.assertEqual(payload["summary"]["processed"], 2)
        self.assertEqual(payload["summary"]["success"], 2)
        self.assertEqual(payload["summary"]["acoustid_matches"], 2)
        self.assertEqual(payload["summary"]["musicbrainz_recordings_resolved"], 2)
        for item in payload["tracks"]:
            self.assertEqual(item["status"], "success")
            self.assertIsNone(item["error"])
            self.assertEqual(item["fingerprint"]["value"], "AQAB")
            self.assertEqual(item["acoustid"]["raw_response"]["status"], "ok")
            self.assertEqual(len(item["acoustid"]["matches"]), 1)
            self.assertEqual(
                item["musicbrainz"]["recordings"][0]["raw_response"]["title"],
                "Title from MusicBrainz",
            )
        self.assertEqual(self.client.download_track.call_count, 2)
        self.assertEqual(self.client.cleanup_temp_file.call_count, 2)
        self.assertEqual(self.client.close.call_count, 1)
        self.assertTrue(self.download_dirs)
        self.assertTrue(all(not path.exists() for path in self.download_dirs))

    def test_no_acoustid_matches_is_explicit_no_match(self) -> None:
        self.acoustid_client.lookup.return_value = make_no_match_acoustid_result()
        self.musicbrainz_client.lookup_recordings.side_effect = (
            lambda mbids: make_musicbrainz_result() if mbids else MusicBrainzLookupResult()
        )

        exit_code, _ = self._run()

        self.assertEqual(exit_code, 0)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["success"], 0)
        self.assertEqual(payload["summary"]["no_match"], 2)
        self.assertEqual(payload["summary"]["failed"], 0)
        self.assertEqual(payload["summary"]["acoustid_matches"], 0)
        self.assertEqual(payload["summary"]["musicbrainz_recordings_resolved"], 0)
        for item in payload["tracks"]:
            self.assertEqual(item["status"], "no_match")
            self.assertEqual(item["reason"], "no_acoustid_matches")
            self.assertIsNone(item["error"])
            self.assertEqual(len(item["acoustid"]["raw_response"]["results"]), 1)
            self.assertEqual(item["musicbrainz"], {"recordings": [], "artists": []})
        self.assertEqual(self.musicbrainz_client.lookup_recordings.call_count, 2)
        self.musicbrainz_client.lookup_recordings.assert_any_call([])

    def test_track_failure_does_not_stop_other_tracks(self) -> None:
        successful_download = self.client.download_track.side_effect
        calls = {"count": 0}

        def sometimes_fails(track, *, temp_dir, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("download failed")
            return successful_download(track, temp_dir=temp_dir, **kwargs)

        self.client.download_track.side_effect = sometimes_fails

        exit_code, _ = self._run()

        self.assertEqual(exit_code, 1)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["processed"], 2)
        self.assertEqual(payload["summary"]["success"], 1)
        self.assertEqual(payload["summary"]["failed"], 1)
        self.assertEqual(self.client.download_track.call_count, 2)
        self.assertEqual(
            [item["status"] for item in payload["tracks"]], ["failed", "success"]
        )
        self.assertIn("download failed", payload["tracks"][0]["error"] or "")
        self.assertTrue(all(not path.exists() for path in self.download_dirs))

    def test_api_config_failure_is_global_and_stops_run(self) -> None:
        self.acoustid_client.lookup.side_effect = APIConfigError(
            "API returned HTTP 400: invalid API key"
        )
        tracks = [make_track("1"), make_track("2"), make_track("3")]

        exit_code, _ = self._run(tracks=tracks)

        self.assertEqual(exit_code, 2)
        payload = self._load_only_output()
        self.assertTrue(payload["summary"]["global_failure"])
        self.assertEqual(payload["summary"]["processed"], 1)
        self.assertIn("invalid API key", payload["tracks"][0]["error"] or "")
        self.assertEqual(self.client.download_track.call_count, 1)
        self.assertEqual(self.musicbrainz_client.lookup_recordings.call_count, 0)

    def test_select_only_does_not_create_client_or_output(self) -> None:
        patches = self._patches()
        with contextlib.ExitStack() as stack:
            mocks = [stack.enter_context(item) for item in patches]
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = main(["--select-only", "--limit", "2"])

        self.assertEqual(exit_code, 0)
        printed = json.loads(output.getvalue())
        self.assertEqual([item["navidrome_id"] for item in printed], ["1", "2"])
        self.assertEqual(mocks[3].call_count, 0)  # NavidromeClient
        self.assertEqual(mocks[4].call_count, 0)  # AcoustIDClient
        self.assertEqual(mocks[5].call_count, 0)  # MusicBrainzClient
        self.assertFalse(self.config.output_dir.exists())

    def test_config_load_failure_returns_exit_code_2(self) -> None:
        with patch(
            "migration.main.load_config", side_effect=MigrationConfigError("bad config")
        ):
            with redirect_stdout(io.StringIO()):
                exit_code = main(["--select-only"])

        self.assertEqual(exit_code, 2)


    def test_apply_persists_ready_tracks_and_writes_checkpoint(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
        )
        db = Mock()
        persist = Mock(side_effect=[101, 102])

        exit_code, mocks = self._run(
            argv=["--apply", "--limit", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=db),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(persist.call_count, 2)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["migrated"], 2)
        self.assertEqual(payload["summary"]["success"], 2)
        self.assertEqual(payload["run"]["checkpoint_enabled"], True)
        self.assertEqual(
            [item["migration"]["status"] for item in payload["tracks"]],
            ["persisted", "persisted"],
        )
        self.assertEqual(
            [item["migration"]["track_id"] for item in payload["tracks"]],
            [101, 102],
        )
        store = open_checkpoint(config.checkpoint_path)
        try:
            records = [store.get("1"), store.get("2")]
        finally:
            store.close()
        self.assertEqual([record["status"] for record in records], ["MIGRATED", "MIGRATED"])
        self.assertEqual([record["primary_mbid"] for record in records], ["recording-1", "recording-1"])
        db.close.assert_called_once_with()

    def test_apply_no_match_skips_database_and_checkpoints(self) -> None:
        self.acoustid_client.lookup.return_value = make_no_match_acoustid_result()
        self.musicbrainz_client.lookup_recordings.side_effect = (
            lambda mbids: MusicBrainzLookupResult()
        )
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
        )
        persist = Mock()

        exit_code, _ = self._run(
            argv=["--apply", "--limit", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 0)
        persist.assert_not_called()
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["no_match"], 2)
        self.assertEqual(payload["summary"]["migrated"], 0)
        store = open_checkpoint(config.checkpoint_path)
        try:
            records = [store.get("1"), store.get("2")]
        finally:
            store.close()
        self.assertEqual([record["status"] for record in records], ["NO_MATCH", "NO_MATCH"])

    def test_apply_checkpoint_skips_already_migrated_tracks(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
        )
        store = open_checkpoint(config.checkpoint_path)
        try:
            store.mark_migrated("1", "recording-1", 1)
        finally:
            store.close()
        persist = Mock(return_value=202)

        exit_code, mocks = self._run(
            argv=["--apply", "--limit", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 0)
        persist.assert_called_once()
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["selected"], 1)
        self.assertEqual(payload["summary"]["skipped_checkpointed"], 1)
        self.assertEqual(payload["tracks"][0]["source_track"]["navidrome_id"], "2")
        select_call = mocks[1].call_args
        self.assertEqual(select_call.kwargs["exclude_navidrome_ids"], ("1",))

    def test_dry_run_does_not_open_checkpoint(self) -> None:
        open_mock = Mock()

        exit_code, _ = self._run(
            argv=["--limit", "2"],
            extra_patches=(patch("migration.main.open_checkpoint", open_mock),),
        )

        self.assertEqual(exit_code, 0)
        open_mock.assert_not_called()
        payload = self._load_only_output()
        self.assertFalse(payload["run"]["checkpoint_enabled"])
        self.assertIsNone(payload["run"]["checkpoint"])

    def test_api_lookup_failure_is_checkpointed_with_stage_code(self) -> None:
        self.acoustid_client.lookup.side_effect = APIError("AcoustID unavailable")
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
        )

        exit_code, _ = self._run(
            tracks=[make_track("1")],
            argv=["--apply"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
            ),
        )

        self.assertEqual(exit_code, 1)
        store = open_checkpoint(config.checkpoint_path)
        try:
            record = store.get("1")
        finally:
            store.close()
        self.assertEqual(record["status"], "FAILED")
        self.assertEqual(record["error_code"], "acoustid_error")

    def test_persist_failure_marks_track_failed_in_checkpoint(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
        )
        persist = Mock(side_effect=RuntimeError("write failed"))

        exit_code, _ = self._run(
            argv=["--apply", "--limit", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 1)
        self.assertEqual(persist.call_count, 2)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["failed"], 2)
        self.assertEqual(
            [item["migration"]["status"] for item in payload["tracks"]],
            ["failed", "failed"],
        )
        store = open_checkpoint(config.checkpoint_path)
        try:
            records = [store.get("1"), store.get("2")]
        finally:
            store.close()
        self.assertEqual([record["status"] for record in records], ["FAILED", "FAILED"])
        self.assertEqual([record["processing_attempts"] for record in records], [1, 1])
        self.assertEqual(self.client.cleanup_temp_file.call_count, 2)

    def test_explicit_track_ids_ignore_checkpoint_skip_state(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
        )
        store = open_checkpoint(config.checkpoint_path)
        try:
            store.mark_migrated("1", "recording-1", 1)
        finally:
            store.close()
        persist = Mock(side_effect=[101, 102])

        exit_code, _ = self._run(
            argv=["--apply", "--track-ids", "1", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(persist.call_count, 2)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["selected"], 2)
        self.assertEqual(payload["summary"]["skipped_checkpointed"], 0)

    def test_apply_skips_failed_track_during_retry_cooldown(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
            checkpoint_retry_delay_seconds=3600,
            checkpoint_max_retries=3,
        )
        store = open_checkpoint(config.checkpoint_path)
        try:
            store.mark_failed("1", "network down", 3600, error_code="network_error")
        finally:
            store.close()
        persist = Mock(return_value=202)

        exit_code, _ = self._run(
            argv=["--apply", "--limit", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 0)
        persist.assert_called_once()
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["selected"], 1)
        self.assertEqual(payload["summary"]["retry_cooldown"], 1)
        self.assertEqual(payload["summary"]["retryable_failed"], 1)
        self.assertEqual(payload["summary"]["skipped_retry_exhausted"], 0)
        self.assertEqual(payload["tracks"][0]["source_track"]["navidrome_id"], "2")

    def test_apply_skips_retry_exhausted_tracks(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
            checkpoint_retry_delay_seconds=0,
            checkpoint_max_retries=2,
        )
        store = open_checkpoint(config.checkpoint_path)
        try:
            store.mark_failed("1", "first failure", 0)
            store.mark_failed("1", "second failure", 0)
        finally:
            store.close()
        persist = Mock(return_value=202)

        exit_code, _ = self._run(
            argv=["--apply", "--limit", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 0)
        persist.assert_called_once()
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["skipped_retry_exhausted"], 1)
        self.assertEqual(payload["summary"]["retryable_failed"], 0)
        self.assertEqual(payload["tracks"][0]["source_track"]["navidrome_id"], "2")

    def test_apply_recovers_stale_processing_rows(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
            checkpoint_stale_seconds=60,
        )
        store = open_checkpoint(config.checkpoint_path)
        try:
            stale = datetime.now(timezone.utc) - timedelta(hours=1)
            store.mark_processing("1", 1, now=stale)
        finally:
            store.close()
        persist = Mock(side_effect=[101, 102])

        exit_code, _ = self._run(
            argv=["--apply", "--limit", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", persist),
            ),
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(persist.call_count, 2)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["stale_recovered"], 1)
        self.assertEqual(payload["summary"]["selected"], 2)

    def test_apply_run_summary_reports_mode_and_checkpoint(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
            checkpoint_path=self.root / "checkpoint.sqlite3",
            test_max_tracks=9,
        )

        exit_code, _ = self._run(
            argv=["--apply", "--mode", "test", "--max-tracks", "2"],
            config=config,
            extra_patches=(
                patch("migration.main.connect_database", return_value=Mock()),
                patch("migration.main.ensure_schema"),
                patch("migration.main.persist_track", Mock(return_value=101)),
            ),
        )

        self.assertEqual(exit_code, 0)
        payload = self._load_only_output()
        self.assertEqual(payload["summary"]["mode"], "test")
        self.assertEqual(payload["summary"]["max_tracks"], 2)
        self.assertEqual(payload["summary"]["selection_order"], "t.id")
        self.assertEqual(
            payload["summary"]["checkpoint_path"], str(config.checkpoint_path)
        )

    def test_init_db_initializes_without_clients(self) -> None:
        config = replace(
            self.config,
            database_url="postgresql://example/songanalyser",
        )
        initialize = Mock(return_value=True)

        exit_code, mocks = self._run(
            argv=["--init-db"],
            config=config,
            extra_patches=(patch("migration.main.initialize_database", initialize),),
        )

        self.assertEqual(exit_code, 0)
        initialize.assert_called_once_with(config.database_url)
        self.assertEqual(mocks[3].call_count, 0)  # NavidromeClient

    def test_apply_requires_database_url(self) -> None:
        config = replace(self.config, database_url=None)
        connect = Mock()

        exit_code, _ = self._run(
            argv=["--apply", "--limit", "1"],
            config=config,
            extra_patches=(patch("migration.main.connect_database", connect),),
        )

        self.assertEqual(exit_code, 2)
        connect.assert_not_called()

    def test_apply_and_dry_run_are_mutually_exclusive(self) -> None:
        exit_code, _ = self._run(argv=["--apply", "--dry-run"])
        self.assertEqual(exit_code, 2)

    def test_full_mode_defaults_to_unlimited_selection(self) -> None:
        exit_code, mocks = self._run(argv=["--select-only"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(mocks[1].call_args.kwargs["limit"], 0)

    def test_test_mode_uses_test_max_tracks(self) -> None:
        config = replace(self.config, test_max_tracks=7)

        exit_code, mocks = self._run(
            argv=["--select-only", "--mode", "test"],
            config=config,
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(mocks[1].call_args.kwargs["limit"], 7)

    def test_max_tracks_overrides_mode_default(self) -> None:
        config = replace(self.config, test_max_tracks=7)

        exit_code, mocks = self._run(
            argv=["--select-only", "--mode", "test", "--max-tracks", "2"],
            config=config,
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(mocks[1].call_args.kwargs["limit"], 2)

    def test_limit_and_max_tracks_are_mutually_exclusive(self) -> None:
        exit_code, _ = self._run(argv=["--select-only", "--limit", "1", "--max-tracks", "2"])
        self.assertEqual(exit_code, 2)

    def test_checkpoint_options_require_apply(self) -> None:
        exit_code, _ = self._run(argv=["--checkpoint", "checkpoint.sqlite3"])
        self.assertEqual(exit_code, 2)

        exit_code, _ = self._run(argv=["--no-checkpoint"])
        self.assertEqual(exit_code, 2)


if __name__ == "__main__":
    unittest.main()
