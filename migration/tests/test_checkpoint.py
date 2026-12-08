from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from migration.checkpoint import (
    CheckpointError,
    STATUS_FAILED,
    STATUS_MIGRATED,
    STATUS_NO_MATCH,
    STATUS_PENDING,
    STATUS_PROCESSING,
    open_checkpoint,
)


class CheckpointStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "checkpoint.sqlite3"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_creates_store_and_marks_terminal_states(self) -> None:
        store = open_checkpoint(self.path)
        try:
            store.mark_migrated("trk-1", "recording-1", 1)
            store.mark_no_match("trk-2", "no_acoustid_matches", 2)
            migrated = store.get("trk-1")
            no_match = store.get("trk-2")
        finally:
            store.close()

        self.assertEqual(migrated["status"], STATUS_MIGRATED)
        self.assertEqual(migrated["primary_mbid"], "recording-1")
        self.assertEqual(no_match["status"], STATUS_NO_MATCH)
        self.assertEqual(no_match["reason"], "no_acoustid_matches")

    def test_processing_and_failed_attempts_are_recorded(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        store = open_checkpoint(self.path)
        try:
            store.mark_processing("trk-1", 1, now=now)
            self.assertEqual(store.get("trk-1")["status"], STATUS_PROCESSING)

            store.mark_failed(
                "trk-1",
                "download failed",
                60,
                error_code="download_failed",
                local_track_id=1,
                now=now,
            )
            failed = store.get("trk-1")
        finally:
            store.close()

        self.assertEqual(failed["status"], STATUS_FAILED)
        self.assertEqual(failed["processing_attempts"], 1)
        self.assertEqual(failed["error_code"], "download_failed")
        self.assertEqual(
            failed["next_retry_at"],
            (now + timedelta(seconds=60)).isoformat(),
        )

    def test_selection_state_handles_terminal_cooldown_and_exhaustion(self) -> None:
        now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        store = open_checkpoint(self.path)
        try:
            store.mark_migrated("trk-1", "recording-1", 1, now=now)
            store.mark_no_match("trk-2", "no_acoustid_matches", 2, now=now)
            store.mark_failed("trk-3", "retry later", 3600, now=now)
            store.mark_failed("trk-4", "give up", 0, now=now)
            store.mark_failed("trk-4", "give up again", 0, now=now)
            store.mark_processing("trk-5", 5, now=now)

            state = store.selection_state(max_retries=2, now=now)
        finally:
            store.close()

        self.assertEqual(
            set(state.excluded_ids),
            {"trk-1", "trk-2", "trk-3", "trk-4", "trk-5"},
        )
        self.assertEqual(state.terminal, 2)
        self.assertEqual(state.cooldown, 1)
        self.assertEqual(state.retry_exhausted, 1)
        self.assertEqual(state.processing, 1)
        self.assertEqual(state.retryable, 1)

        # The cooldown track is eligible again after the retry time.
        store = open_checkpoint(self.path)
        try:
            later = now + timedelta(seconds=3601)
            state = store.selection_state(max_retries=2, now=later)
        finally:
            store.close()
        self.assertNotIn("trk-3", state.excluded_ids)

    def test_stale_processing_is_recovered(self) -> None:
        now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        store = open_checkpoint(self.path)
        try:
            store.mark_processing(
                "trk-old",
                1,
                now=now - timedelta(seconds=3600),
            )
            store.mark_processing("trk-new", 2, now=now)
            recovered = store.recover_stale_processing(1800, now=now)
            old = store.get("trk-old")
            new = store.get("trk-new")
        finally:
            store.close()

        self.assertEqual(recovered, 1)
        self.assertEqual(old["status"], STATUS_PENDING)
        self.assertIsNone(old["processing_started_at"])
        self.assertEqual(new["status"], STATUS_PROCESSING)

    def test_reset_pending_clears_failure_metadata(self) -> None:
        store = open_checkpoint(self.path)
        try:
            store.mark_failed("trk-1", "network down", 60, error_code="network_error")
            store.reset_pending("trk-1")
            record = store.get("trk-1")
        finally:
            store.close()

        self.assertEqual(record["status"], STATUS_PENDING)
        self.assertIsNone(record["next_retry_at"])
        self.assertIsNone(record["error_code"])
        self.assertIsNone(record["error_message"])

    def test_legacy_jsonl_is_imported_once(self) -> None:
        legacy = Path(self.tmp.name) / "migration_checkpoint.jsonl"
        legacy.write_text(
            "\n".join(
                json.dumps(record)
                for record in (
                    {
                        "navidrome_track_id": "trk-1",
                        "local_id": 1,
                        "status": "migrated",
                        "primary_mbid": "recording-1",
                    },
                    {
                        "navidrome_track_id": "trk-2",
                        "local_id": 2,
                        "status": "no_match",
                    },
                    {
                        "navidrome_track_id": "trk-2",
                        "local_id": 2,
                        "status": "migrated",
                        "primary_mbid": "recording-2",
                    },
                )
            )
            + "\n",
            encoding="utf-8",
        )

        store = open_checkpoint(self.path, legacy_jsonl_path=legacy)
        try:
            first = store.get("trk-1")
            second = store.get("trk-2")
        finally:
            store.close()

        self.assertEqual(first["status"], STATUS_MIGRATED)
        self.assertEqual(second["status"], STATUS_MIGRATED)
        self.assertEqual(second["primary_mbid"], "recording-2")

        # Reopening must not overwrite newer checkpoint state.
        store = open_checkpoint(self.path, legacy_jsonl_path=legacy)
        try:
            store.mark_failed("trk-1", "later failure", 60)
            reopened = open_checkpoint(self.path, legacy_jsonl_path=legacy)
            try:
                record = reopened.get("trk-1")
            finally:
                reopened.close()
        finally:
            store.close()
        self.assertEqual(record["status"], STATUS_FAILED)

    def test_non_sqlite_checkpoint_path_is_rejected(self) -> None:
        jsonl_path = Path(self.tmp.name) / "checkpoint.jsonl"
        jsonl_path.write_text('{"status": "migrated"}\n', encoding="utf-8")

        with self.assertRaises(CheckpointError):
            open_checkpoint(jsonl_path)

    def test_selection_state_rejects_negative_retry_limit(self) -> None:
        store = open_checkpoint(self.path)
        try:
            with self.assertRaises(CheckpointError):
                store.selection_state(max_retries=-1)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
