from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

import pipeline
from db_manager import DatabaseManager, TrackStatus
from lib_manager import (
    NavidromeAuthenticationError,
    NavidromeDownloadError,
)
from pipeline_config import PipelineConfig

EMBEDDING_FRAMES = 3


class FakeTaskClient:
    def __init__(
        self,
        temp_dir: Path,
        *,
        suffix: str = ".wav",
        download_error: Exception | None = None,
        fail_track_ids: set[str] | None = None,
    ) -> None:
        self.temp_dir = temp_dir
        self.suffix = suffix
        self.download_error = download_error
        self.fail_track_ids = fail_track_ids or set()
        self.downloaded: list[Path] = []
        self.cleaned: list[Path] = []
        self.closed = False

    def download_track(
        self,
        track: dict[str, Any],
        temp_dir: str | Path | None = None,
        *,
        format: str | None = None,
        max_bitrate: int | None = None,
        use_download_endpoint: bool = False,
        chunk_size: int = 8192,
    ) -> str:
        track_id = str(track["id"])
        if self.download_error is not None:
            raise self.download_error
        if track_id in self.fail_track_ids:
            raise NavidromeDownloadError(f"download failed for {track_id}")
        target = Path(temp_dir or self.temp_dir) / f"{track_id}{self.suffix}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-audio-payload")
        self.downloaded.append(target)
        return str(target)

    def inspect_audio_file(self, file_path: str | Path) -> dict[str, Any]:
        path = Path(file_path)
        info: dict[str, Any] = {
            "path": str(path),
            "exists": path.is_file(),
            "suffix": path.suffix.lower(),
        }
        if not path.is_file():
            return info
        info["size_bytes"] = path.stat().st_size
        if path.suffix.lower() == ".wav":
            info.update(
                {
                    "format": "wav",
                    "valid": True,
                    "channels": 1,
                    "sample_rate": 16000,
                    "frames": 16000,
                }
            )
        else:
            info["valid"] = info["size_bytes"] > 0
        return info

    def cleanup_temp_file(self, file_path: str | Path | None) -> bool:
        if not file_path:
            return False
        path = Path(file_path)
        if path.is_file():
            path.unlink()
            self.cleaned.append(path)
            return True
        return False

    def close(self) -> None:
        self.closed = True


def _fake_embedding(frames: int = EMBEDDING_FRAMES) -> np.ndarray:
    return np.tile(np.arange(1280, dtype=np.float32) / 1000.0, (frames, 1))


def _fake_predictions(frames: int = EMBEDDING_FRAMES) -> np.ndarray:
    predictions = np.full((frames, 400), 0.001, dtype=np.float32)
    predictions[:, 0] = 0.9
    predictions[:, 1] = 0.05
    return predictions


def _success_worker(
    captured: dict[str, Any] | None = None,
    *,
    embedding: np.ndarray | None = None,
    predictions: np.ndarray | None = None,
):
    def runner(
        config: PipelineConfig,
        *,
        audio_path: Path,
        output_dir: Path,
        timeout_seconds: int,
        enable_genre: bool,
    ) -> pipeline.WorkerResult:
        if captured is not None:
            captured["audio_path"] = Path(audio_path)
            captured["enable_genre"] = enable_genre
        emb = embedding if embedding is not None else _fake_embedding()
        embedding_path = Path(output_dir) / "embedding.npy"
        np.save(embedding_path, emb)
        genre_path = None
        if enable_genre:
            genre_path = Path(output_dir) / "genre.npy"
            np.save(genre_path, predictions if predictions is not None else _fake_predictions())
        return pipeline.WorkerResult(
            success=True,
            exit_code=0,
            embedding_path=embedding_path,
            genre_path=genre_path,
            payload={"success": True},
            stdout="",
            stderr="",
            duration_seconds=0.01,
        )

    return runner


def _failure_worker(error_code: str, message: str) -> Any:
    def runner(*args: Any, **kwargs: Any) -> pipeline.WorkerResult:
        return pipeline.WorkerResult(
            success=False,
            exit_code=1,
            embedding_path=None,
            genre_path=None,
            payload={"success": False, "error": message},
            stdout="",
            stderr=message,
            duration_seconds=0.25,
            error=message,
            error_code=error_code,
        )

    return runner


class PipelineProcessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.temp_root = self.root / "temp"
        self.temp_root.mkdir()
        self.genre_labels = self.root / "genre.json"
        self.genre_labels.write_text(
            json.dumps([f"genre-{index}" for index in range(400)]), encoding="utf-8"
        )

        self.db = DatabaseManager(self.root / "test.db")
        self.db.initialize()
        self.client = FakeTaskClient(self.temp_root)
        self.base_config = replace(
            PipelineConfig.from_env(
                mode="test",
                max_tracks_override=0,
                enable_genre_override=True,
            ),
            temp_dir=self.temp_root,
            genre_labels_path=self.genre_labels,
            batch_size=50,
            max_tracks_per_run=0,
            max_retries=3,
            retry_delay_seconds=60,
            inference_timeout_seconds=5,
            top_n=3,
        )

    def tearDown(self) -> None:
        self.db.close()
        self.tmp_dir.cleanup()

    def _add_track(self, track_id: str) -> dict[str, Any]:
        self.db.upsert_album({"id": "alb-1", "name": "Album"})
        self.db.upsert_track(
            {
                "id": track_id,
                "title": f"Track {track_id}",
                "album_id": "alb-1",
                "duration": 120.0,
                "suffix": "mp3",
                "path": f"Album/{track_id}.mp3",
            }
        )
        row = self.db.get_track_by_navidrome_id(track_id)
        assert row is not None
        return row

    def _status(self, track_id: int) -> str:
        conn = self.db._get_conn()
        row = conn.execute("SELECT status FROM tracks WHERE id = ?", (track_id,)).fetchone()
        assert row is not None
        return str(row["status"])

    def _track_row(self, track_id: int) -> dict[str, Any]:
        conn = self.db._get_conn()
        row = conn.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone()
        assert row is not None
        return dict(row)

    def _run_dirs(self) -> list[Path]:
        runs = self.temp_root / "runs"
        return list(runs.iterdir()) if runs.is_dir() else []

    def _assert_run_dirs_empty(self) -> None:
        self.assertEqual(self._run_dirs(), [])

    def _assert_cleaned(self) -> None:
        self._assert_run_dirs_empty()
        self.assertTrue(self.client.cleaned, "expected artifacts to be cleaned up")

    def test_happy_path_persists_embeddings_and_genres(self) -> None:
        track = self._add_track("trk-1")

        with patch.object(pipeline, "run_worker", _success_worker()):
            outcome = pipeline.process_track(
                self.base_config, self.db, self.client, track, temp_root=self.temp_root
            )

        self.assertTrue(outcome.success)
        self.assertEqual(self._status(int(track["id"])), TrackStatus.COMPLETED.value)

        frame = self.db.get_embedding(
            track_id=int(track["id"]),
            embedding_kind="frame",
            model_name=self.base_config.embedding_model_name,
            model_version=self.base_config.embedding_model_version,
        )
        assert frame is not None
        self.assertEqual(frame["frames"], EMBEDDING_FRAMES)
        self.assertEqual(frame["frame_dim"], 1280)
        self.assertIsNone(frame["pooling"])

        pooled = self.db.get_embedding(
            track_id=int(track["id"]),
            embedding_kind="pooled",
            model_name=self.base_config.embedding_model_name,
            model_version=self.base_config.embedding_model_version,
            pooling="mean",
        )
        assert pooled is not None
        self.assertEqual(pooled["dim"], 1280)

        genres = self.db.get_genre_predictions(
            track_id=int(track["id"]),
            model_name=self.base_config.genre_model_name,
            model_version=self.base_config.genre_model_version,
        )
        assert genres is not None
        self.assertEqual(len(json.loads(genres["labels_json"])), 400)
        self.assertEqual(genres["scores_len"], 400)

        self._assert_cleaned()

    def test_genre_disabled_skips_genre_persistence(self) -> None:
        track = self._add_track("trk-1")
        config = replace(self.base_config, enable_genre=False)

        with patch.object(pipeline, "run_worker", side_effect=_success_worker()) as worker:
            outcome = pipeline.process_track(
                config, self.db, self.client, track, temp_root=self.temp_root
            )

        self.assertTrue(outcome.success)
        worker.assert_called_once()
        self.assertFalse(worker.call_args.kwargs["enable_genre"])
        self.assertIsNone(
            self.db.get_genre_predictions(
                track_id=int(track["id"]),
                model_name=config.genre_model_name,
                model_version=config.genre_model_version,
            )
        )
        self.assertIsNotNone(
            self.db.get_embedding(
                track_id=int(track["id"]),
                embedding_kind="pooled",
                model_name=config.embedding_model_name,
                model_version=config.embedding_model_version,
                pooling="mean",
            )
        )
        self._assert_cleaned()

    def test_download_failure_marks_failed_with_cooldown(self) -> None:
        track = self._add_track("trk-1")
        self.client.download_error = NavidromeDownloadError("server rejected download")

        outcome = pipeline.process_track(
            self.base_config, self.db, self.client, track, temp_root=self.temp_root
        )

        self.assertFalse(outcome.success)
        self.assertEqual(outcome.error_code, "download_failed")
        row = self._track_row(int(track["id"]))
        self.assertEqual(row["status"], TrackStatus.FAILED.value)
        self.assertEqual(row["processing_attempts"], 1)
        self.assertIsNotNone(row["next_retry_at"])
        self.assertIsNone(
            self.db.get_embedding(
                track_id=int(track["id"]),
                embedding_kind="frame",
                model_name=self.base_config.embedding_model_name,
                model_version=self.base_config.embedding_model_version,
            )
        )
        self._assert_run_dirs_empty()

    def test_inference_timeout_marks_failed(self) -> None:
        track = self._add_track("trk-1")

        with patch.object(
            pipeline,
            "run_worker",
            _failure_worker("inference_timeout", "worker timed out"),
        ):
            outcome = pipeline.process_track(
                self.base_config, self.db, self.client, track, temp_root=self.temp_root
            )

        self.assertEqual(outcome.error_code, "inference_timeout")
        self.assertEqual(self._status(int(track["id"])), TrackStatus.FAILED.value)
        self._assert_cleaned()

    def test_invalid_embedding_shape_marks_failed(self) -> None:
        track = self._add_track("trk-1")
        bad = np.zeros((2, 10), dtype=np.float32)

        with patch.object(pipeline, "run_worker", _success_worker(embedding=bad)):
            outcome = pipeline.process_track(
                self.base_config, self.db, self.client, track, temp_root=self.temp_root
            )

        self.assertEqual(outcome.error_code, "invalid_output")
        self.assertEqual(self._status(int(track["id"])), TrackStatus.FAILED.value)
        self.assertIsNone(
            self.db.get_embedding(
                track_id=int(track["id"]),
                embedding_kind="frame",
                model_name=self.base_config.embedding_model_name,
                model_version=self.base_config.embedding_model_version,
            )
        )
        self._assert_cleaned()

    def test_non_finite_embedding_marks_failed(self) -> None:
        track = self._add_track("trk-1")
        bad = _fake_embedding()
        bad[1, 1] = np.nan

        with patch.object(pipeline, "run_worker", _success_worker(embedding=bad)):
            outcome = pipeline.process_track(
                self.base_config, self.db, self.client, track, temp_root=self.temp_root
            )

        self.assertEqual(outcome.error_code, "invalid_output")
        self.assertEqual(self._status(int(track["id"])), TrackStatus.FAILED.value)
        self._assert_cleaned()

    def test_database_failure_marks_failed_without_completing(self) -> None:
        track = self._add_track("trk-1")

        with patch.object(pipeline, "run_worker", _success_worker()):
            with patch.object(
                self.db,
                "save_embedding",
                side_effect=sqlite3.OperationalError("disk I/O error"),
            ):
                outcome = pipeline.process_track(
                    self.base_config, self.db, self.client, track, temp_root=self.temp_root
                )

        self.assertEqual(outcome.error_code, "db_error")
        self.assertEqual(self._status(int(track["id"])), TrackStatus.FAILED.value)
        self._assert_cleaned()

    def test_authentication_error_resets_track_and_propagates(self) -> None:
        track = self._add_track("trk-1")
        self.client.download_error = NavidromeAuthenticationError("bad credentials")

        with self.assertRaises(NavidromeAuthenticationError):
            pipeline.process_track(
                self.base_config, self.db, self.client, track, temp_root=self.temp_root
            )

        row = self._track_row(int(track["id"]))
        self.assertEqual(row["status"], TrackStatus.PENDING.value)
        self.assertEqual(row["processing_attempts"], 0)
        self._assert_run_dirs_empty()

    def test_keyboard_interrupt_resets_track_to_pending(self) -> None:
        track = self._add_track("trk-1")

        with patch.object(pipeline, "run_worker", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.process_track(
                    self.base_config, self.db, self.client, track, temp_root=self.temp_root
                )

        self.assertEqual(self._status(int(track["id"])), TrackStatus.PENDING.value)
        self._assert_cleaned()

    def test_ffmpeg_fallback_for_non_wav_audio(self) -> None:
        track = self._add_track("trk-1")
        self.client.suffix = ".mp3"
        captured: dict[str, Any] = {}

        def fake_normalize(config: PipelineConfig, source: Path, destination: Path) -> Path:
            captured["source"] = source
            destination.write_bytes(b"normalized-wav")
            return destination

        with patch.object(pipeline, "_ffmpeg_normalize", side_effect=fake_normalize) as normalize:
            with patch.object(
                pipeline, "run_worker", side_effect=_success_worker(captured=captured)
            ) as worker:
                outcome = pipeline.process_track(
                    self.base_config, self.db, self.client, track, temp_root=self.temp_root
                )

        self.assertTrue(outcome.success)
        normalize.assert_called_once()
        self.assertEqual(captured["audio_path"].name, "prepared.wav")
        self.assertTrue(worker.called)
        self._assert_cleaned()

    def test_process_tracks_isolates_failures(self) -> None:
        self._add_track("trk-1")
        self._add_track("trk-2")
        self._add_track("trk-3")
        self.client.fail_track_ids = {"trk-1"}

        with patch.object(pipeline, "run_worker", _success_worker()):
            stats = pipeline.process_tracks(
                self.base_config,
                self.db,
                self.client,
                temp_root=self.temp_root,
            )

        self.assertEqual(stats.attempted, 3)
        self.assertEqual(stats.failed, 1)
        self.assertEqual(stats.completed, 2)
        self.assertEqual(self._status(self.db.get_track_by_navidrome_id("trk-1")["id"]), TrackStatus.FAILED.value)  # type: ignore[index]
        self.assertEqual(self._status(self.db.get_track_by_navidrome_id("trk-2")["id"]), TrackStatus.COMPLETED.value)  # type: ignore[index]
        self._assert_cleaned()

    def test_process_tracks_respects_track_limit(self) -> None:
        self._add_track("trk-1")
        self._add_track("trk-2")
        self._add_track("trk-3")
        config = replace(self.base_config, max_tracks_per_run=2)

        with patch.object(pipeline, "run_worker", _success_worker()):
            stats = pipeline.process_tracks(
                config, self.db, self.client, temp_root=self.temp_root
            )

        self.assertEqual(stats.attempted, 2)
        self.assertEqual(stats.completed, 2)
        third = self.db.get_track_by_navidrome_id("trk-3")
        assert third is not None
        self.assertEqual(third["status"], TrackStatus.PENDING.value)

    def test_process_tracks_propagates_authentication_error(self) -> None:
        self._add_track("trk-1")
        self._add_track("trk-2")
        self.client.download_error = NavidromeAuthenticationError("bad credentials")

        with self.assertRaises(NavidromeAuthenticationError):
            pipeline.process_tracks(
                self.base_config, self.db, self.client, temp_root=self.temp_root
            )

        self.assertEqual(self.client.downloaded, [])
        self.assertEqual(len(self.client.cleaned), 0)

    def test_process_tracks_reports_repaired_count(self) -> None:
        track = self._add_track("trk-1")
        self.db.mark_track_completed(int(track["id"]))

        with patch.object(pipeline, "run_worker", _success_worker()):
            stats = pipeline.process_tracks(
                self.base_config,
                self.db,
                self.client,
                temp_root=self.temp_root,
                repair_missing=True,
            )

        self.assertEqual(stats.attempted, 1)
        self.assertEqual(stats.completed, 1)
        self.assertEqual(stats.repaired, 1)
        self._assert_cleaned()

    def test_run_invokes_processing_and_passes_repair_flag(self) -> None:
        runtime = pipeline.PipelineRuntime(
            config=self.base_config,
            db=self.db,
            client=self.client,  # type: ignore[arg-type]
            temp_root=self.temp_root,
            recovered_tracks=0,
        )

        with patch.object(pipeline, "initialize_pipeline", return_value=runtime):
            with patch.object(pipeline, "sync_library"):
                with patch.object(
                    pipeline,
                    "process_tracks",
                    return_value=pipeline.ProcessingStats(attempted=1, completed=1),
                ) as process_mock:
                    exit_code = pipeline.run(
                        self.base_config, skip_sync=True, repair_missing=True
                    )

        self.assertEqual(exit_code, pipeline.EXIT_OK)
        process_mock.assert_called_once()
        self.assertTrue(process_mock.call_args.kwargs["repair_missing"])
        self.assertTrue(self.client.closed)


if __name__ == "__main__":
    unittest.main()
