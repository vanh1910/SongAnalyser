from __future__ import annotations

import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from migration.genres import main as genre_main
from migration.genres.config import GenreConfig
from migration.genres.mapping import CheckpointRow
from migration.genres.source import GenrePredictionRow
from migration.genres.transform import GenrePrediction


def make_config(*, database_url: str | None = "postgresql://example/db") -> GenreConfig:
    return GenreConfig(
        source_db_path=Path("/tmp/genre-source.db"),
        checkpoint_path=Path("/tmp/genre-checkpoint.sqlite3"),
        database_url=database_url,
        genre_model_name="genre-test",
        genre_model_version="1",
        log_level="INFO",
    )


def pack_scores(scores: list[float]) -> bytes:
    return struct.pack(f"<{len(scores)}f", *scores)


def make_row(
    navidrome_id: str,
    labels: list[str],
    scores: list[float],
    *,
    local_id: int = 1,
    labels_json: str | None = None,
) -> GenrePredictionRow:
    return GenrePredictionRow(
        local_track_id=local_id,
        navidrome_track_id=navidrome_id,
        model_name="genre-test",
        model_version="1",
        labels_json=labels_json if labels_json is not None else json.dumps(labels),
        scores_blob=pack_scores(scores),
        scores_dtype="float32",
        scores_len=len(scores),
    )


def run_main(args: list[str]) -> tuple[int, str]:
    output = io.StringIO()
    with redirect_stdout(output):
        code = genre_main.main(args)
    return code, output.getvalue()


class GenreMainTests(unittest.TestCase):
    def test_dry_run_reads_mapping_but_never_writes(self) -> None:
        config = make_config()
        checkpoint = [
            CheckpointRow("n1", 1, "MIGRATED", "MBID-1"),
            CheckpointRow("n2", 2, "NO_MATCH", None),
        ]
        connection = Mock()

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows", return_value=checkpoint
        ), patch.object(
            genre_main, "read_source_track_ids", return_value={"n1": 1}
        ), patch.object(
            genre_main, "connect_read_only", return_value=connection
        ) as connect_read_only, patch.object(
            genre_main, "connect_genre_database"
        ) as connect_database, patch.object(
            genre_main, "load_target_track_ids", return_value={"mbid-1": 10}
        ), patch.object(
            genre_main,
            "iter_genre_predictions",
            return_value=[make_row("n1", ["a", "b"], [0.2, 0.8])],
        ), patch.object(
            genre_main, "persist_track_genres"
        ) as persist, patch.object(
            genre_main, "replace_all_genres"
        ) as replace_all:
            code, output = run_main(["--dry-run"])

        self.assertEqual(code, 0)
        persist.assert_not_called()
        replace_all.assert_not_called()
        connect_read_only.assert_called_once()
        connect_database.assert_not_called()
        connection.close.assert_called_once()
        self.assertIn("Written tracks: 1", output)

    def test_apply_writes_one_transaction_per_selected_target(self) -> None:
        config = make_config()
        checkpoint = [CheckpointRow("n1", 1, "MIGRATED", "MBID-1")]
        connection = Mock()

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows", return_value=checkpoint
        ), patch.object(
            genre_main, "read_source_track_ids", return_value={"n1": 1}
        ), patch.object(
            genre_main, "connect_genre_database", return_value=connection
        ), patch.object(
            genre_main, "ensure_genre_schema"
        ) as ensure_schema, patch.object(
            genre_main, "load_target_track_ids", return_value={"mbid-1": 10}
        ), patch.object(
            genre_main,
            "iter_genre_predictions",
            return_value=[make_row("n1", ["a", "b"], [0.2, 0.8])],
        ), patch.object(
            genre_main, "persist_track_genres", return_value=2
        ) as persist, patch.object(
            genre_main, "replace_all_genres"
        ) as replace_all:
            code, _ = run_main(["--apply", "--replace-all"])

        self.assertEqual(code, 0)
        ensure_schema.assert_called_once_with(connection)
        persist.assert_called_once()
        args, _ = persist.call_args
        self.assertEqual(args[0], connection)
        self.assertEqual(args[1], 10)
        self.assertEqual(args[2], 1)
        self.assertEqual([item.genre for item in args[3]], ["b", "a"])
        replace_all.assert_called_once_with(connection)
        connection.close.assert_called_once()

    def test_limit_applies_after_target_selection(self) -> None:
        config = make_config()
        checkpoint = [
            CheckpointRow("n1", 1, "MIGRATED", "MBID-1"),
            CheckpointRow("n2", 2, "MIGRATED", "MBID-2"),
        ]
        connection = Mock()
        rows = [
            make_row("n1", ["a"], [0.5], local_id=1),
            make_row("n2", ["b"], [0.5], local_id=2),
        ]

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows", return_value=checkpoint
        ), patch.object(
            genre_main, "read_source_track_ids", return_value={"n1": 1, "n2": 2}
        ), patch.object(
            genre_main, "connect_genre_database", return_value=connection
        ), patch.object(
            genre_main, "ensure_genre_schema"
        ), patch.object(
            genre_main, "load_target_track_ids", return_value={"mbid-1": 10, "mbid-2": 20}
        ), patch.object(
            genre_main, "iter_genre_predictions", return_value=rows
        ), patch.object(
            genre_main, "persist_track_genres", return_value=1
        ) as persist, patch.object(
            genre_main, "replace_all_genres"
        ):
            code, _ = run_main(["--apply", "--limit", "1"])

        self.assertEqual(code, 0)
        self.assertEqual(persist.call_count, 1)
        self.assertEqual(persist.call_args.args[1], 10)

    def test_target_track_filter_is_applied(self) -> None:
        config = make_config()
        checkpoint = [
            CheckpointRow("n1", 1, "MIGRATED", "MBID-1"),
            CheckpointRow("n2", 2, "MIGRATED", "MBID-2"),
        ]
        connection = Mock()
        rows = [
            make_row("n1", ["a"], [0.5], local_id=1),
            make_row("n2", ["b"], [0.5], local_id=2),
        ]

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows", return_value=checkpoint
        ), patch.object(
            genre_main, "read_source_track_ids", return_value={"n1": 1, "n2": 2}
        ), patch.object(
            genre_main, "connect_genre_database", return_value=connection
        ), patch.object(
            genre_main, "ensure_genre_schema"
        ), patch.object(
            genre_main, "load_target_track_ids", return_value={"mbid-1": 10, "mbid-2": 20}
        ), patch.object(
            genre_main, "iter_genre_predictions", return_value=rows
        ), patch.object(
            genre_main, "persist_track_genres", return_value=1
        ) as persist, patch.object(
            genre_main, "replace_all_genres"
        ):
            code, _ = run_main(["--apply", "--target-track-ids", "20"])

        self.assertEqual(code, 0)
        self.assertEqual(persist.call_count, 1)
        self.assertEqual(persist.call_args.args[1], 20)

    def test_duplicate_target_uses_next_source_row_when_first_is_malformed(self) -> None:
        config = make_config()
        checkpoint = [
            CheckpointRow("n1", 1, "MIGRATED", "MBID-1"),
            CheckpointRow("n2", 2, "MIGRATED", "MBID-1"),
        ]
        connection = Mock()
        rows = [
            make_row("n1", [], [], local_id=1, labels_json="not json"),
            make_row("n2", ["good"], [0.9], local_id=2),
        ]

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows", return_value=checkpoint
        ), patch.object(
            genre_main, "read_source_track_ids", return_value={"n1": 1, "n2": 2}
        ), patch.object(
            genre_main, "connect_genre_database", return_value=connection
        ), patch.object(
            genre_main, "ensure_genre_schema"
        ), patch.object(
            genre_main, "load_target_track_ids", return_value={"mbid-1": 10}
        ), patch.object(
            genre_main, "iter_genre_predictions", return_value=rows
        ), patch.object(
            genre_main, "persist_track_genres", return_value=1
        ) as persist, patch.object(
            genre_main, "replace_all_genres"
        ):
            code, _ = run_main(["--apply"])

        self.assertEqual(code, 1)
        persist.assert_called_once()
        self.assertEqual(
            [item.genre for item in persist.call_args.args[3]], ["good"]
        )

    def test_malformed_only_candidate_fails_without_writing(self) -> None:
        config = make_config()
        checkpoint = [CheckpointRow("n1", 1, "MIGRATED", "MBID-1")]
        connection = Mock()

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows", return_value=checkpoint
        ), patch.object(
            genre_main, "read_source_track_ids", return_value={"n1": 1}
        ), patch.object(
            genre_main, "connect_genre_database", return_value=connection
        ), patch.object(
            genre_main, "ensure_genre_schema"
        ), patch.object(
            genre_main, "load_target_track_ids", return_value={"mbid-1": 10}
        ), patch.object(
            genre_main,
            "iter_genre_predictions",
            return_value=[make_row("n1", [], [], labels_json="not json")],
        ), patch.object(
            genre_main, "persist_track_genres"
        ) as persist, patch.object(
            genre_main, "replace_all_genres"
        ):
            code, _ = run_main(["--apply"])

        self.assertEqual(code, 1)
        persist.assert_not_called()

    def test_requested_target_without_mapping_is_reported(self) -> None:
        config = make_config()
        checkpoint = [CheckpointRow("n1", 1, "MIGRATED", "MBID-1")]
        connection = Mock()

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows", return_value=checkpoint
        ), patch.object(
            genre_main, "read_source_track_ids", return_value={"n1": 1}
        ), patch.object(
            genre_main, "connect_genre_database", return_value=connection
        ), patch.object(
            genre_main, "ensure_genre_schema"
        ), patch.object(
            genre_main, "load_target_track_ids", return_value={"mbid-1": 10}
        ), patch.object(
            genre_main, "iter_genre_predictions", return_value=[]
        ), patch.object(
            genre_main, "persist_track_genres"
        ) as persist, patch.object(
            genre_main, "replace_all_genres"
        ):
            code, output = run_main(
                ["--apply", "--target-track-ids", "99"]
            )

        self.assertEqual(code, 0)
        persist.assert_not_called()
        self.assertIn("Requested target IDs without mapping: 1", output)

    def test_init_db_does_not_read_source_or_checkpoint(self) -> None:
        config = make_config()

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "initialize_genre_database", return_value=True
        ) as initialize, patch.object(
            genre_main, "read_checkpoint_rows"
        ) as read_checkpoint, patch.object(
            genre_main, "read_source_track_ids"
        ) as read_source, redirect_stdout(io.StringIO()):
            code = genre_main.main(["--init-db"])

        self.assertEqual(code, 0)
        initialize.assert_called_once_with(config.database_url)
        read_checkpoint.assert_not_called()
        read_source.assert_not_called()

    def test_missing_database_url_is_a_configuration_error(self) -> None:
        config = make_config(database_url=None)

        with patch.object(genre_main, "load_genre_config", return_value=config), patch.object(
            genre_main, "read_checkpoint_rows"
        ) as read_checkpoint:
            code, _ = run_main(["--dry-run"])

        self.assertEqual(code, 2)
        read_checkpoint.assert_not_called()

    def test_conflicting_arguments_are_rejected(self) -> None:
        cases = [
            ["--apply", "--dry-run"],
            ["--replace-all"],
            ["--limit", "-1"],
            ["--target-track-ids", "0"],
            ["--init-db", "--apply"],
        ]
        for args in cases:
            with self.subTest(args=args):
                code, _ = run_main(args)
                self.assertEqual(code, 2)

    def test_report_is_written_after_a_dry_run(self) -> None:
        config = make_config()
        checkpoint = [CheckpointRow("n1", 1, "MIGRATED", "MBID-1")]
        connection = Mock()

        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "report.json"
            with patch.object(
                genre_main, "load_genre_config", return_value=config
            ), patch.object(
                genre_main, "read_checkpoint_rows", return_value=checkpoint
            ), patch.object(
                genre_main, "read_source_track_ids", return_value={"n1": 1}
            ), patch.object(
                genre_main, "connect_read_only", return_value=connection
            ), patch.object(
                genre_main, "load_target_track_ids", return_value={"mbid-1": 10}
            ), patch.object(
                genre_main,
                "iter_genre_predictions",
                return_value=[make_row("n1", ["a"], [0.5])],
            ), patch.object(
                genre_main, "persist_track_genres"
            ):
                code, _ = run_main(["--dry-run", "--report", str(report_path)])

            self.assertEqual(code, 0)
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["summary"]["written_tracks"], 1)
            self.assertEqual(payload["summary"]["mode"], "dry-run")


if __name__ == "__main__":
    unittest.main()
