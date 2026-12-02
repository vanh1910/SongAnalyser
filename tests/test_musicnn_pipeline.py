from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

import pipeline
from db_manager import DatabaseManager, TrackStatus
from pipeline_config import PipelineConfig


EMBEDDING_FRAMES = 3


class FakeClient:
    def __init__(self, temp_dir: Path) -> None:
        self.temp_dir = temp_dir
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
        target = Path(temp_dir or self.temp_dir) / f"{track['id']}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-audio-payload")
        self.downloaded.append(target)
        return str(target)

    def inspect_audio_file(self, file_path: str | Path) -> dict[str, Any]:
        path = Path(file_path)
        return {
            "exists": path.is_file(),
            "size_bytes": path.stat().st_size if path.is_file() else 0,
            "format": "wav",
            "valid": True,
        }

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


def _flag_value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def _success_worker(
    *,
    frames: int = EMBEDDING_FRAMES,
    calls: list[str] | None = None,
    fail_family: str | None = None,
):
    def runner(
        config: PipelineConfig,
        *,
        audio_path: Path,
        output_dir: Path,
        timeout_seconds: int,
        enable_genre: bool,
        model_family: str = "effnet",
        enable_tags: bool = False,
    ) -> pipeline.WorkerResult:
        if calls is not None:
            calls.append(model_family)
        if model_family == fail_family:
            return pipeline.WorkerResult(
                success=False,
                exit_code=1,
                embedding_path=None,
                genre_path=None,
                payload={"success": False, "error": "musicnn boom"},
                stdout="",
                stderr="musicnn boom",
                duration_seconds=0.01,
                error="musicnn boom",
                error_code="inference_failed",
                model_family=model_family,
            )

        _, outputs = pipeline._worker_command(
            config,
            audio_path=audio_path,
            output_dir=output_dir,
            enable_genre=enable_genre,
            model_family=model_family,
            enable_tags=enable_tags,
        )

        dim = (
            pipeline.MUSICNN_EMBEDDING_DIM
            if model_family == "musicnn"
            else pipeline.EMBEDDING_DIM
        )
        embedding = np.tile(np.arange(dim, dtype=np.float32) / 1000.0, (frames, 1))
        np.save(outputs.embedding_path, embedding)

        payload: dict[str, Any] = {
            "success": True,
            "model_family": model_family,
            "embedding_shape": list(embedding.shape),
        }
        if outputs.genre_path is not None:
            predictions = np.full((frames, pipeline.GENRE_CLASSES), 0.001, dtype=np.float32)
            np.save(outputs.genre_path, predictions)
            payload["genre_shape"] = list(predictions.shape)
        if outputs.tag_path is not None:
            tags = np.full((frames, pipeline.MUSICNN_TAG_CLASSES), 0.1, dtype=np.float32)
            tags[:, 0] = 0.9
            np.save(outputs.tag_path, tags)
            payload["tag_shape"] = list(tags.shape)

        outputs.result_path.write_text(json.dumps(payload), encoding="utf-8")
        return pipeline.WorkerResult(
            success=True,
            exit_code=0,
            embedding_path=outputs.embedding_path,
            genre_path=outputs.genre_path,
            payload=payload,
            stdout="",
            stderr="",
            duration_seconds=0.01,
            model_family=model_family,
            tag_path=outputs.tag_path,
            outputs=outputs,
        )

    return runner


class MusicNNPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.temp_root = self.root / "temp"
        self.temp_root.mkdir()

        self.genre_labels = self.root / "genre.json"
        self.genre_labels.write_text(
            json.dumps([f"genre-{i}" for i in range(pipeline.GENRE_CLASSES)]),
            encoding="utf-8",
        )
        self.musicnn_labels = self.root / "musicnn.json"
        self.musicnn_labels.write_text(
            json.dumps([f"tag-{i}" for i in range(pipeline.MUSICNN_TAG_CLASSES)]),
            encoding="utf-8",
        )

        self.db = DatabaseManager(self.root / "test.db")
        self.db.initialize()
        self.client = FakeClient(self.temp_root)
        self.base_config = replace(
            PipelineConfig.from_env(
                mode="test",
                max_tracks_override=0,
                enable_genre_override=False,
            ),
            temp_dir=self.temp_root,
            genre_labels_path=self.genre_labels,
            musicnn_labels_path=self.musicnn_labels,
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

    def _config(self, **overrides: Any) -> PipelineConfig:
        return replace(self.base_config, **overrides)

    def _add_track(self, track_id: str) -> dict[str, Any]:
        self.db.upsert_album({"id": "alb-1", "name": "Album"})
        self.db.upsert_track(
            {
                "id": track_id,
                "title": f"Track {track_id}",
                "album_id": "alb-1",
                "suffix": "mp3",
                "path": f"Album/{track_id}.mp3",
            }
        )
        row = self.db.get_track_by_navidrome_id(track_id)
        assert row is not None
        return row

    def _status(self, track_id: int) -> str:
        row = self.db._get_conn().execute(
            "SELECT status FROM tracks WHERE id = ?", (track_id,)
        ).fetchone()
        assert row is not None
        return str(row["status"])

    def _assert_clean(self) -> None:
        runs = self.temp_root / "runs"
        if runs.is_dir():
            self.assertEqual(list(runs.iterdir()), [])

    def test_worker_commands_use_family_specific_flags_and_paths(self) -> None:
        config = self._config(enable_musicnn=True)
        audio = self.root / "audio.wav"

        effnet_command, effnet_outputs = pipeline._worker_command(
            config,
            audio_path=audio,
            output_dir=self.root / "effnet",
            enable_genre=False,
        )
        self.assertEqual(_flag_value(effnet_command, "--model-family"), "effnet")
        self.assertEqual(
            _flag_value(effnet_command, "--effnet-model"), str(config.effnet_model_path)
        )
        self.assertNotIn("--musicnn-model", effnet_command)
        self.assertEqual(effnet_outputs.embedding_path.name, "embedding.npy")
        self.assertEqual(effnet_outputs.result_path.name, "result.json")
        self.assertIsNone(effnet_outputs.tag_path)

        musicnn_command, musicnn_outputs = pipeline._worker_command(
            config,
            audio_path=audio,
            output_dir=self.root / "musicnn",
            enable_genre=False,
            model_family="musicnn",
            enable_tags=True,
        )
        self.assertEqual(_flag_value(musicnn_command, "--model-family"), "musicnn")
        self.assertEqual(
            _flag_value(musicnn_command, "--musicnn-model"), str(config.musicnn_model_path)
        )
        self.assertIn("--enable-tags", musicnn_command)
        self.assertEqual(
            _flag_value(musicnn_command, "--tag-output"), str(musicnn_outputs.tag_path)
        )
        self.assertEqual(musicnn_outputs.embedding_path.name, "musicnn_embedding.npy")
        self.assertEqual(musicnn_outputs.result_path.name, "musicnn_result.json")

    def test_enabled_musicnn_persists_both_embedding_sets_and_tags(self) -> None:
        track = self._add_track("trk-1")
        config = self._config(enable_musicnn=True)
        calls: list[str] = []

        with patch.object(pipeline, "run_worker", _success_worker(calls=calls)):
            outcome = pipeline.process_track(
                config, self.db, self.client, track, temp_root=self.temp_root
            )

        self.assertTrue(outcome.success)
        self.assertEqual(calls, ["effnet", "musicnn"])
        self.assertEqual(self._status(int(track["id"])), TrackStatus.COMPLETED.value)

        effnet = self.db.get_embedding(
            track_id=int(track["id"]),
            embedding_kind="frame",
            model_name=config.embedding_model_name,
            model_version=config.embedding_model_version,
        )
        musicnn = self.db.get_embedding(
            track_id=int(track["id"]),
            embedding_kind="frame",
            model_name=config.musicnn_model_name,
            model_version=config.musicnn_model_version,
        )
        assert effnet is not None and musicnn is not None
        self.assertEqual(effnet["frame_dim"], pipeline.EMBEDDING_DIM)
        self.assertEqual(musicnn["frame_dim"], pipeline.MUSICNN_EMBEDDING_DIM)

        tags = self.db.get_tag_predictions(
            track_id=int(track["id"]),
            model_name=config.musicnn_model_name,
            model_version=config.musicnn_model_version,
        )
        assert tags is not None
        self.assertEqual(tags["scores_len"], pipeline.MUSICNN_TAG_CLASSES)
        self.assertEqual(len(json.loads(tags["labels_json"])), pipeline.MUSICNN_TAG_CLASSES)
        self._assert_clean()

    def test_musicnn_failure_marks_failed_and_keeps_effnet_rows(self) -> None:
        track = self._add_track("trk-1")
        config = self._config(enable_musicnn=True)

        with patch.object(
            pipeline, "run_worker", _success_worker(fail_family="musicnn")
        ):
            outcome = pipeline.process_track(
                config, self.db, self.client, track, temp_root=self.temp_root
            )

        self.assertFalse(outcome.success)
        self.assertEqual(outcome.error_code, "inference_failed")
        assert outcome.error_message is not None
        self.assertIn("musicnn worker failed", outcome.error_message)
        self.assertEqual(self._status(int(track["id"])), TrackStatus.FAILED.value)

        effnet = self.db.get_embedding(
            track_id=int(track["id"]),
            embedding_kind="frame",
            model_name=config.embedding_model_name,
            model_version=config.embedding_model_version,
        )
        self.assertIsNotNone(effnet)
        self.assertIsNone(
            self.db.get_embedding(
                track_id=int(track["id"]),
                embedding_kind="frame",
                model_name=config.musicnn_model_name,
                model_version=config.musicnn_model_version,
            )
        )
        self.assertIsNone(
            self.db.get_tag_predictions(
                track_id=int(track["id"]),
                model_name=config.musicnn_model_name,
                model_version=config.musicnn_model_version,
            )
        )
        self._assert_clean()

    def test_tag_validation_rejects_bad_shapes(self) -> None:
        tag_path = self.root / "tags.npy"
        np.save(tag_path, np.zeros((3, 49), dtype=np.float32))
        with self.assertRaises(pipeline.PipelineInitializationError) as wrong_classes:
            pipeline.validate_tag_file(tag_path, expected_frames=3)
        self.assertIn("(N, 50)", str(wrong_classes.exception))

        np.save(tag_path, np.zeros((2, 50), dtype=np.float32))
        with self.assertRaises(pipeline.PipelineInitializationError) as wrong_frames:
            pipeline.validate_tag_file(tag_path, expected_frames=3)
        self.assertIn("Tag rows (2)", str(wrong_frames.exception))

        embedding_path = self.root / "musicnn-embedding.npy"
        np.save(embedding_path, np.zeros((2, 200), dtype=np.float32))
        self.assertEqual(
            pipeline.validate_embedding_file(
                embedding_path, expected_dim=pipeline.MUSICNN_EMBEDDING_DIM
            ).shape,
            (2, 200),
        )
        np.save(embedding_path, np.zeros((2, 199), dtype=np.float32))
        with self.assertRaises(pipeline.PipelineInitializationError):
            pipeline.validate_embedding_file(
                embedding_path, expected_dim=pipeline.MUSICNN_EMBEDDING_DIM
            )

    def test_tag_label_count_mismatch_is_an_invalid_output_failure(self) -> None:
        track = self._add_track("trk-1")
        config = self._config(enable_musicnn=True)
        embedding = np.zeros((2, pipeline.MUSICNN_EMBEDDING_DIM), dtype=np.float32)
        tags = np.zeros((2, pipeline.MUSICNN_TAG_CLASSES), dtype=np.float32)

        with patch.object(pipeline, "_load_musicnn_labels", return_value=["tag"] * 49):
            with self.assertRaises(pipeline.TrackProcessingError) as ctx:
                pipeline._persist_musicnn_results(
                    config, self.db, int(track["id"]), embedding, tags
                )

        self.assertEqual(ctx.exception.error_code, "invalid_output")
        self.assertIn("Tag labels (49)", str(ctx.exception))

    def test_backfill_selection_only_targets_completed_tracks_missing_musicnn(self) -> None:
        config = self._config(enable_musicnn=True)
        missing = self._add_track("trk-missing")
        complete = self._add_track("trk-complete")
        pending = self._add_track("trk-pending")

        for track_id in (missing, complete):
            self.db.mark_track_completed(int(track_id["id"]))
            self.db.save_embedding(
                track_id=int(track_id["id"]),
                embedding_kind="frame",
                model_name=config.embedding_model_name,
                model_version=config.embedding_model_version,
                values=[[0.1] * pipeline.EMBEDDING_DIM],
            )
        self.db.save_embedding(
            track_id=int(complete["id"]),
            embedding_kind="frame",
            model_name=config.musicnn_model_name,
            model_version=config.musicnn_model_version,
            values=[[0.2] * pipeline.MUSICNN_EMBEDDING_DIM],
        )

        stats = pipeline.SelectionStats()
        selected = list(
            pipeline.iter_eligible_tracks(config, self.db, backfill_musicnn=True, stats=stats)
        )
        backfill_ids = {
            int(track["id"])
            for track in selected
            if track.get("_processing_scope") == "musicnn"
        }

        self.assertEqual(backfill_ids, {int(missing["id"])})
        self.assertEqual(stats.selected_musicnn_backfill, 1)
        self.assertEqual(stats.selected, 2)
        self.assertNotIn(int(complete["id"]), backfill_ids)
        self.assertNotIn(int(pending["id"]), backfill_ids)

    def test_backfill_runs_musicnn_only_and_does_not_overwrite_effnet(self) -> None:
        config = self._config(enable_musicnn=True)
        track = self._add_track("trk-1")
        self.db.mark_track_completed(int(track["id"]))

        sentinel = np.full((2, pipeline.EMBEDDING_DIM), 0.125, dtype=np.float32)
        self.db.save_embedding(
            track_id=int(track["id"]),
            embedding_kind="frame",
            model_name=config.embedding_model_name,
            model_version=config.embedding_model_version,
            values=sentinel.tolist(),
        )
        before = self.db.get_embedding(
            track_id=int(track["id"]),
            embedding_kind="frame",
            model_name=config.embedding_model_name,
            model_version=config.embedding_model_version,
        )
        assert before is not None
        effnet_blob = bytes(before["embedding_blob"])

        calls: list[str] = []
        with patch.object(pipeline, "run_worker", _success_worker(calls=calls)):
            stats = pipeline.process_tracks(
                config,
                self.db,
                self.client,
                temp_root=self.temp_root,
                backfill_musicnn=True,
            )

        self.assertEqual(calls, ["musicnn"])
        self.assertEqual(stats.musicnn_backfilled, 1)
        self.assertEqual(self._status(int(track["id"])), TrackStatus.COMPLETED.value)

        after = self.db.get_embedding(
            track_id=int(track["id"]),
            embedding_kind="frame",
            model_name=config.embedding_model_name,
            model_version=config.embedding_model_version,
        )
        assert after is not None
        self.assertEqual(bytes(after["embedding_blob"]), effnet_blob)
        self.assertIsNotNone(
            self.db.get_embedding(
                track_id=int(track["id"]),
                embedding_kind="frame",
                model_name=config.musicnn_model_name,
                model_version=config.musicnn_model_version,
            )
        )
        self.assertIsNotNone(
            self.db.get_tag_predictions(
                track_id=int(track["id"]),
                model_name=config.musicnn_model_name,
                model_version=config.musicnn_model_version,
            )
        )
        self._assert_clean()

    def test_smoke_test_exercises_every_enabled_family(self) -> None:
        config = self._config(enable_musicnn=True)
        calls: list[str] = []

        with patch.object(pipeline, "run_worker", _success_worker(calls=calls)):
            pipeline.run_smoke_test(config, self.client)

        self.assertEqual(calls, ["effnet", "musicnn"])
        self._assert_clean()
        self.assertTrue(any(path.name == "smoke.wav" for path in self.client.cleaned))
        self.assertTrue(
            any(path.name == "musicnn_result.json" for path in self.client.cleaned)
        )

    def test_run_passes_backfill_flag_to_processing(self) -> None:
        config = self._config(enable_musicnn=True)
        runtime = pipeline.PipelineRuntime(
            config=config,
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
                    exit_code = pipeline.run(config, skip_sync=True, backfill_musicnn=True)

        self.assertEqual(exit_code, pipeline.EXIT_OK)
        self.assertTrue(process_mock.call_args.kwargs["backfill_musicnn"])
        self.assertTrue(self.client.closed)


if __name__ == "__main__":
    unittest.main()
