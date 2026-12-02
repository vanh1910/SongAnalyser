from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from migration.config import MigrationConfigError, PoCConfig
from migration.main import main
from migration.metadata_provider import APIConfigError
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

    def _patches(self, tracks=None):
        return (
            patch("migration.main.load_config", return_value=self.config),
            patch("migration.main.select_tracks", return_value=self.tracks if tracks is None else tracks),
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

    def _run(self, tracks=None, argv=None):
        patches = self._patches(tracks)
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


if __name__ == "__main__":
    unittest.main()
