from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from migration.coverart import main as coverart_main
from migration.coverart.caa import CAALookupResult, CAATransientError
from migration.coverart.checkpoint import initialize_checkpoint, read_checkpoint
from migration.coverart.config import CoverArtConfig
from migration.coverart.output_index import OutputIndex
from migration.coverart.source import TargetTrack
from migration.coverart.transform import ReleaseCandidate


_TEST_TEMP_DIRS: list[tempfile.TemporaryDirectory] = []


def make_config(*, database_url: str | None = "postgresql://example/db") -> CoverArtConfig:
    temp_dir = tempfile.TemporaryDirectory(prefix="coverart-main-test-")
    _TEST_TEMP_DIRS.append(temp_dir)
    return CoverArtConfig(
        database_url=database_url,
        output_dir=Path("/tmp/coverart-output"),
        checkpoint_path=Path(temp_dir.name) / "checkpoint.sqlite3",
        caa_delay_seconds=0.0,
        caa_timeout_seconds=1.0,
        caa_max_retries=0,
        caa_retry_backoff_seconds=0.0,
        musicbrainz_user_agent="test-agent",
        musicbrainz_contact="test@example.com",
        log_level="INFO",
    )


def make_index(*, releases: dict[str, tuple[ReleaseCandidate, ...]] | None = None) -> OutputIndex:
    return OutputIndex(
        releases_by_recording=releases or {},
        files_scanned=1,
        files_failed=0,
        tracks_scanned=1,
        recordings_indexed=len(releases or {}),
    )


def cover(release_mbid: str, *, title: str = "Album") -> CAALookupResult:
    return CAALookupResult(
        release_mbid=release_mbid,
        caa_release_url=f"https://coverartarchive.org/release/{release_mbid}",
        release_url=f"https://musicbrainz.org/release/{release_mbid}",
        images=(
            {
                "id": 1,
                "image": f"http://example/{release_mbid}.png",
                "front": True,
                "types": ["Front"],
            },
        ),
    )


def run_main(
    args: list[str], *, latest_track_id: int | None = 0
) -> tuple[int, str]:
    output = io.StringIO()
    with patch.object(
        coverart_main,
        "max_coverart_track_id",
        return_value=latest_track_id,
    ), redirect_stdout(output):
        code = coverart_main.main(args)
    return code, output.getvalue()


class CoverArtMainTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        for temp_dir in _TEST_TEMP_DIRS:
            temp_dir.cleanup()
        _TEST_TEMP_DIRS.clear()
    def test_dry_run_never_writes(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={"rec-1": (ReleaseCandidate("rel-1", "Album"),)}
        )
        persist = Mock()

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_read_only", return_value=connection
        ) as connect_read_only, patch.object(
            coverart_main, "connect_coverart_database"
        ) as connect_database, patch.object(
            coverart_main, "load_target_tracks", return_value=[TargetTrack(1, "rec-1")]
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "fetch_cover", return_value=cover("rel-1")
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, output = run_main(["--dry-run"])

        self.assertEqual(code, 0)
        self.assertIn("Mode: dry-run", output)
        self.assertIn("Processing 1/1 tracks (100%) — track ID 1", output)
        self.assertIn("Progress complete: 1/1 tracks.", output)
        connect_read_only.assert_called_once()
        connect_database.assert_not_called()
        persist.assert_not_called()
        self.assertFalse(config.checkpoint_path.exists())
        connection.close.assert_called_once_with()

    def test_apply_picks_first_same_title_release_with_cover(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={
                "rec-1": (
                    ReleaseCandidate("rel-1", "Album"),
                    ReleaseCandidate("rel-2", "album"),
                )
            }
        )
        persist = Mock(return_value=1)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ) as ensure_schema, patch.object(
            coverart_main, "load_target_tracks", return_value=[TargetTrack(1, "rec-1")]
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main,
            "fetch_cover",
            side_effect=[None, cover("rel-2")],
        ) as fetch, patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, _ = run_main(["--apply"])

        self.assertEqual(code, 0)
        ensure_schema.assert_called_once_with(connection)
        self.assertEqual(fetch.call_count, 2)
        records = persist.call_args.args[2]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].release_mbid, "rel-2")
        self.assertEqual(records[0].title_norm, "album")
        connection.close.assert_called_once_with()

    def test_apply_saves_distinct_titles_separately(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={
                "rec-1": (
                    ReleaseCandidate("rel-1", "Album One"),
                    ReleaseCandidate("rel-2", "Album Two"),
                )
            }
        )
        persist = Mock(return_value=2)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main, "load_target_tracks", return_value=[TargetTrack(1, "rec-1")]
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main,
            "fetch_cover",
            side_effect=[cover("rel-1"), None],
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, output = run_main(["--apply"])

        self.assertEqual(code, 0)
        self.assertIn("Groups without cover (saved without images): 1", output)
        records = persist.call_args.args[2]
        self.assertEqual(
            [record.release_mbid for record in records], ["rel-1", "rel-2"]
        )
        self.assertEqual(records[0].images[0]["front"], True)
        self.assertIsNone(records[1].image_url)
        self.assertEqual(records[1].images, ())
        self.assertEqual(
            records[1].caa_release_url,
            "https://coverartarchive.org/release/rel-2",
        )

    def test_musicbrainz_fallback_used_when_output_missing(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index()
        client = Mock()
        persist = Mock(return_value=1)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main, "load_target_tracks", return_value=[TargetTrack(1, "rec-1")]
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "build_musicbrainz_client", return_value=client
        ) as build_client, patch.object(
            coverart_main,
            "lookup_release_candidates",
            return_value=(ReleaseCandidate("rel-mb", "Album"),),
        ) as lookup, patch.object(
            coverart_main, "fetch_cover", return_value=cover("rel-mb")
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, output = run_main(["--apply"])

        self.assertEqual(code, 0)
        build_client.assert_called_once_with(config)
        lookup.assert_called_once_with(client, "rec-1")
        self.assertIn("MusicBrainz fallback tracks: 1", output)
        records = persist.call_args.args[2]
        self.assertEqual(records[0].release_mbid, "rel-mb")

    def test_musicbrainz_failure_keeps_existing_rows(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index()
        persist = Mock()

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main, "load_target_tracks", return_value=[TargetTrack(1, "rec-1")]
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "build_musicbrainz_client", return_value=Mock()
        ), patch.object(
            coverart_main,
            "lookup_release_candidates",
            side_effect=RuntimeError("musicbrainz down"),
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, _ = run_main(["--apply"])

        self.assertEqual(code, 1)
        persist.assert_not_called()

    def test_caa_failure_keeps_existing_rows(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={"rec-1": (ReleaseCandidate("rel-1", "Album"),)}
        )
        persist = Mock()

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main, "load_target_tracks", return_value=[TargetTrack(1, "rec-1")]
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main,
            "fetch_cover",
            side_effect=CAATransientError("down"),
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, _ = run_main(["--apply"])

        self.assertEqual(code, 1)
        persist.assert_not_called()

    def test_replace_all_runs_before_rebuild(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={"rec-1": (ReleaseCandidate("rel-1", "Album"),)}
        )
        persist = Mock(return_value=1)
        replace = Mock(return_value=3)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main, "load_target_tracks", return_value=[TargetTrack(1, "rec-1")]
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "fetch_cover", return_value=cover("rel-1")
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ), patch.object(
            coverart_main, "replace_all_cover_art", replace
        ):
            code, output = run_main(["--apply", "--replace-all"])

        self.assertEqual(code, 0)
        replace.assert_called_once_with(connection)
        self.assertIn("Deleted existing cover-art rows: 3", output)
        self.assertEqual(read_checkpoint(config.checkpoint_path), 1)

    def test_init_db_initializes_schema(self) -> None:
        config = make_config()

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main,
            "initialize_coverart_database",
            return_value=True,
        ) as initialize:
            code, output = run_main(["--init-db"])

        self.assertEqual(code, 0)
        initialize.assert_called_once_with(config.database_url)
        self.assertIn("initialized", output)

    def test_track_ids_filter_and_missing_report(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={"rec-1": (ReleaseCandidate("rel-1", "Album"),)}
        )
        persist = Mock(return_value=1)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main,
            "load_target_tracks",
            return_value=[TargetTrack(1, "rec-1"), TargetTrack(2, "rec-2")],
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "fetch_cover", return_value=cover("rel-1")
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, output = run_main(["--apply", "--track-ids", "1", "99"])

        self.assertEqual(code, 1)
        persist.assert_called_once()
        self.assertIn("Requested target IDs without a track: 1", output)

    def test_checkpoint_seeds_from_table_then_resumes_after_last_success(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={
                "rec-11": (ReleaseCandidate("rel-11", "Album 11"),),
                "rec-13": (ReleaseCandidate("rel-13", "Album 13"),),
                "rec-15": (ReleaseCandidate("rel-15", "Album 15"),),
            }
        )
        persist = Mock(return_value=1)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main,
            "load_target_tracks",
            side_effect=[
                [
                    TargetTrack(10, "rec-10"),
                    TargetTrack(11, "rec-11"),
                    TargetTrack(13, "rec-13"),
                ],
                [
                    TargetTrack(10, "rec-10"),
                    TargetTrack(11, "rec-11"),
                    TargetTrack(13, "rec-13"),
                    TargetTrack(15, "rec-15"),
                ],
            ],
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "fetch_cover", side_effect=lambda _session, mbid, **_: cover(mbid)
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            first_code, first_output = run_main(["--apply"], latest_track_id=10)
            second_code, second_output = run_main(["--apply"], latest_track_id=0)

        self.assertEqual(first_code, 0)
        self.assertIn("Checkpoint seed: latest table track ID", first_output)
        self.assertIn("Tracks skipped by checkpoint: 1", first_output)
        self.assertIn("track ID: 13", first_output)
        self.assertEqual(second_code, 0)
        self.assertIn("Tracks skipped by checkpoint: 3", second_output)
        self.assertIn("started at 13", second_output)
        self.assertEqual(
            [call.args[1] for call in persist.call_args_list], [11, 13, 15]
        )
        self.assertEqual(read_checkpoint(config.checkpoint_path), 15)

    def test_checkpoint_stays_before_failed_track_and_stops_ordered_run(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index()
        persist = Mock()

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main,
            "load_target_tracks",
            return_value=[TargetTrack(11, "rec-11"), TargetTrack(12, "rec-12")],
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "build_musicbrainz_client", return_value=Mock()
        ), patch.object(
            coverart_main,
            "lookup_release_candidates",
            side_effect=RuntimeError("musicbrainz down"),
        ) as lookup, patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, output = run_main(["--apply"], latest_track_id=10)

        self.assertEqual(code, 1)
        self.assertIn("Progress stopped: 1/2 tracks.", output)
        self.assertIn("Checkpoint track ID: 10 (started at 10)", output)
        lookup.assert_called_once()
        persist.assert_not_called()
        self.assertEqual(read_checkpoint(config.checkpoint_path), 10)

    def test_reset_checkpoint_restarts_ordered_selection_at_zero(self) -> None:
        config = make_config()
        initialize_checkpoint(config.checkpoint_path, 10)
        connection = Mock()
        index = make_index(
            releases={"rec-3": (ReleaseCandidate("rel-3", "Album"),)}
        )
        persist = Mock(return_value=1)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main,
            "load_target_tracks",
            return_value=[TargetTrack(3, "rec-3"), TargetTrack(11, "rec-11")],
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "fetch_cover", return_value=cover("rel-3")
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, output = run_main(
                ["--apply", "--reset-checkpoint", "--limit", "1"]
            )

        self.assertEqual(code, 0)
        self.assertIn("Checkpoint track ID: 3 (started at 0)", output)
        persist.assert_called_once()
        self.assertEqual(persist.call_args.args[1], 3)
        self.assertEqual(read_checkpoint(config.checkpoint_path), 3)

    def test_explicit_track_ids_bypass_checkpoint_cursor(self) -> None:
        config = make_config()
        connection = Mock()
        index = make_index(
            releases={"rec-5": (ReleaseCandidate("rel-5", "Album"),)}
        )
        persist = Mock(return_value=1)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ), patch.object(
            coverart_main, "connect_coverart_database", return_value=connection
        ), patch.object(
            coverart_main, "ensure_coverart_schema"
        ), patch.object(
            coverart_main,
            "load_target_tracks",
            return_value=[TargetTrack(5, "rec-5"), TargetTrack(100, "rec-100")],
        ), patch.object(
            coverart_main, "build_output_index", return_value=index
        ), patch.object(
            coverart_main, "fetch_cover", return_value=cover("rel-5")
        ), patch.object(
            coverart_main, "persist_track_cover_art", persist
        ):
            code, output = run_main(["--apply", "--track-ids", "5"])

        self.assertEqual(code, 0)
        self.assertNotIn("Checkpoint:", output)
        persist.assert_called_once()
        self.assertIsNone(read_checkpoint(config.checkpoint_path))

    def test_invalid_arguments_are_rejected(self) -> None:
        cases = [
            ["--apply", "--dry-run"],
            ["--replace-all"],
            ["--reset-checkpoint"],
            ["--limit", "-1"],
            ["--track-ids", "0"],
            ["--init-db", "--apply"],
        ]
        for args in cases:
            with self.subTest(args=args):
                code, _ = run_main(args)
                self.assertEqual(code, 2)

    def test_database_url_required(self) -> None:
        config = make_config(database_url=None)

        with patch.object(
            coverart_main, "load_coverart_config", return_value=config
        ):
            code, _ = run_main(["--dry-run"])

        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
