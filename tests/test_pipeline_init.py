from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pipeline
from db_manager import DatabaseManager, TrackStatus
from pipeline_config import PipelineConfig


class FakeNavidromeClient:
    def __init__(self, temp_dir: str | Path) -> None:
        self.temp_dir = Path(temp_dir)
        self.base_url = "http://navidrome.test"
        self.closed = False
        self.cleaned: list[Path] = []

    def test_connection(self) -> bool:
        return True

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


class PipelineInitializationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.effnet = self.models / "discogs-effnet-bs64-1.pb"
        self.effnet.write_bytes(b"fake-effnet")
        self.genre_model = self.models / "genre.pb"
        self.genre_model.write_bytes(b"fake-genre")
        self.labels = self.models / "genre.json"
        self.labels.write_text(json.dumps([f"genre-{i}" for i in range(400)]), encoding="utf-8")

        self.temp_dir = self.root / "temp"
        self.temp_dir.mkdir()
        self.base_config = self._config(enable_genre=False, skip_smoke_test=True)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _config(self, *, enable_genre: bool, skip_smoke_test: bool) -> PipelineConfig:
        return replace(
            PipelineConfig.from_env(
                mode="test",
                max_tracks_override=1,
                enable_genre_override=enable_genre,
            ),
            db_path=self.root / "test.db",
            temp_dir=self.temp_dir,
            model_dir=self.models,
            effnet_model_path=self.effnet,
            genre_model_path=self.genre_model,
            genre_labels_path=self.labels,
            worker_script_path=Path(pipeline.__file__).resolve().parent / "inference_worker.py",
            skip_smoke_test=skip_smoke_test,
        )

    def test_preflight_reports_missing_files(self) -> None:
        config = replace(
            self.base_config,
            effnet_model_path=self.models / "absent.pb",
            worker_script_path=self.models / "absent_worker.py",
        )

        with self.assertRaises(pipeline.PipelineInitializationError) as ctx:
            pipeline.preflight_models(config)

        message = str(ctx.exception)
        self.assertIn("absent.pb", message)
        self.assertIn("absent_worker.py", message)
        self.assertIn("essentia.upf.edu", message)

    def test_preflight_rejects_wrong_genre_label_count(self) -> None:
        self.labels.write_text(json.dumps(["rock", "jazz"]), encoding="utf-8")
        config = self._config(enable_genre=True, skip_smoke_test=True)

        with self.assertRaises(pipeline.PipelineInitializationError) as ctx:
            pipeline.preflight_models(config)

        self.assertIn("400 labels", str(ctx.exception))

    def test_preflight_accepts_valid_files(self) -> None:
        config = self._config(enable_genre=True, skip_smoke_test=True)
        pipeline.preflight_models(config)  # must not raise

    def test_preflight_accepts_essentia_metadata_label_format(self) -> None:
        self.labels.write_text(
            json.dumps({"name": "Genre Discogs400", "classes": [f"genre-{i}" for i in range(400)]}),
            encoding="utf-8",
        )
        config = self._config(enable_genre=True, skip_smoke_test=True)

        pipeline.preflight_models(config)  # must not raise
        self.assertEqual(len(pipeline._load_genre_labels(self.labels)), 400)

    def test_preflight_rejects_metadata_with_wrong_class_count(self) -> None:
        self.labels.write_text(
            json.dumps({"name": "Genre Discogs400", "classes": ["rock", "jazz"]}),
            encoding="utf-8",
        )
        config = self._config(enable_genre=True, skip_smoke_test=True)

        with self.assertRaises(pipeline.PipelineInitializationError) as ctx:
            pipeline.preflight_models(config)

        self.assertIn("400 labels", str(ctx.exception))

    def test_initialize_recovers_stale_processing(self) -> None:
        db = DatabaseManager(self.base_config.db_path)
        db.initialize()
        album_id = db.upsert_album({"id": "alb-1", "name": "Album"})
        track_id = db.upsert_track(
            {
                "id": "trk-1",
                "title": "Track",
                "album_id": "alb-1",
                "duration": 100.0,
            }
        )
        self.assertGreater(album_id, 0)
        db.mark_track_processing(track_id)

        conn = db._get_conn()
        conn.execute(
            "UPDATE tracks SET processing_started_at = '2000-01-01T00:00:00+00:00' WHERE id = ?",
            (track_id,),
        )
        conn.commit()

        client = FakeNavidromeClient(self.temp_dir)
        try:
            runtime = pipeline.initialize_pipeline(self.base_config, client=client, db=db)
        finally:
            db.close()

        self.assertEqual(runtime.recovered_tracks, 1)
        self.assertEqual(runtime.temp_root, self.temp_dir.resolve())
        self.assertTrue((self.temp_dir / "runs").is_dir())
        self.assertFalse(client.closed, "injected client must not be closed by initialize_pipeline")

        check = DatabaseManager(self.base_config.db_path)
        try:
            row = check.get_track_by_navidrome_id("trk-1")
        finally:
            check.close()
        assert row is not None
        self.assertEqual(row["status"], TrackStatus.PENDING.value)

    def test_initialize_fails_before_client_when_models_missing(self) -> None:
        config = replace(self.base_config, effnet_model_path=self.models / "absent.pb")

        with self.assertRaises(pipeline.PipelineInitializationError):
            pipeline.initialize_pipeline(config)

    def test_initialize_warns_and_uses_client_temp_dir(self) -> None:
        config = replace(self.base_config, temp_dir=self.root / "configured-temp")
        client = FakeNavidromeClient(self.temp_dir)

        runtime = pipeline.initialize_pipeline(config, client=client, db=None)

        self.assertEqual(runtime.temp_root, self.temp_dir.resolve())
        runtime.db.close()

    def test_smoke_test_cleans_up_when_worker_fails(self) -> None:
        config = self._config(enable_genre=False, skip_smoke_test=False)
        client = FakeNavidromeClient(self.temp_dir)
        failure = pipeline.WorkerResult(
            success=False,
            exit_code=1,
            embedding_path=None,
            genre_path=None,
            payload={"success": False, "error": "boom"},
            stdout="",
            stderr="boom",
            duration_seconds=0.1,
            error="boom",
        )

        with patch.object(pipeline, "run_worker", return_value=failure):
            with self.assertRaises(pipeline.PipelineInitializationError) as ctx:
                pipeline.run_smoke_test(config, client)

        self.assertIn("boom", str(ctx.exception))
        runs_dir = self.temp_dir / "runs"
        self.assertEqual(list(runs_dir.iterdir()), [])
        self.assertTrue(any(path.name == "smoke.wav" for path in client.cleaned))

    def test_synth_smoke_wav_contract(self) -> None:
        audio_path = self.root / "smoke.wav"
        pipeline._synth_smoke_wav(audio_path)

        with wave.open(str(audio_path), "rb") as wav_file:
            self.assertEqual(wav_file.getnchannels(), 1)
            self.assertEqual(wav_file.getsampwidth(), 2)
            self.assertEqual(wav_file.getframerate(), 16000)
            self.assertEqual(wav_file.getnframes(), int(16000 * pipeline.SMOKE_TEST_SECONDS))

    def test_worker_failure_contract_for_missing_audio(self) -> None:
        audio_path = self.root / "missing.wav"
        result_path = self.root / "result.json"
        command = [
            sys.executable,
            str(self.base_config.worker_script_path),
            "--audio-path",
            str(audio_path),
            "--effnet-model",
            str(self.effnet),
            "--embedding-output",
            str(self.root / "embedding.npy"),
            "--result-json",
            str(result_path),
        ]

        completed = subprocess.run(command, capture_output=True, text=True, check=False)

        self.assertEqual(completed.returncode, 1)
        payload: dict[str, Any] = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertFalse(payload["success"])
        self.assertIn("missing or empty", payload["error"])

    def test_test_mode_applies_default_track_limit(self) -> None:
        with patch.dict(os.environ, {"SONGANALYSER_MAX_TRACKS_PER_RUN": "0"}):
            config = pipeline.build_config(pipeline.parse_args(["--mode", "test"]))
        self.assertEqual(config.max_tracks_per_run, config.test_mode_max_tracks)
        self.assertGreater(config.max_tracks_per_run, 0)

        overridden = pipeline.build_config(pipeline.parse_args(["--mode", "test", "--max-tracks", "2"]))
        self.assertEqual(overridden.max_tracks_per_run, 2)

    def test_main_maps_initialization_failure_to_exit_code(self) -> None:
        with patch.object(
            pipeline,
            "run",
            side_effect=pipeline.PipelineInitializationError("missing models"),
        ):
            exit_code = pipeline.main(["--skip-smoke-test"])
        self.assertEqual(exit_code, pipeline.EXIT_CONFIG)

    def test_relative_env_paths_resolve_against_project_root(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SONGANALYSER_DB_PATH": "temp/relative.db",
                "SONGANALYSER_TEMP_DIR": "temp",
                "SONGANALYSER_MODEL_DIR": "models",
            },
        ):
            config = PipelineConfig.from_env(
                mode="test",
                max_tracks_override=1,
                enable_genre_override=False,
            )

        root = Path(pipeline.__file__).resolve().parent
        self.assertEqual(config.db_path, (root / "temp" / "relative.db").resolve())
        self.assertEqual(config.temp_dir, (root / "temp").resolve())
        self.assertEqual(config.model_dir, (root / "models").resolve())

    def test_initialize_removes_only_stale_workspaces(self) -> None:
        client = FakeNavidromeClient(self.temp_dir)
        runs_dir = self.temp_dir / "runs"
        old_run = runs_dir / "old-1234"
        fresh_run = runs_dir / "fresh-5678"
        old_run.mkdir(parents=True)
        fresh_run.mkdir(parents=True)
        (old_run / "embedding.npy").write_bytes(b"old")
        (fresh_run / "audio.wav").write_bytes(b"new")

        stale_time = old_run.stat().st_mtime - pipeline.MIN_STALE_WORKSPACE_SECONDS - 3600
        os.utime(old_run, (stale_time, stale_time))

        runtime = pipeline.initialize_pipeline(self.base_config, client=client, db=None)
        try:
            self.assertFalse(old_run.exists())
            self.assertTrue(fresh_run.exists())
        finally:
            runtime.db.close()

        self.assertTrue(any(path.name == "embedding.npy" for path in client.cleaned))

    def test_sigterm_handler_raises_keyboard_interrupt(self) -> None:
        with self.assertRaises(KeyboardInterrupt):
            pipeline._handle_sigterm(signal.SIGTERM, None)


if __name__ == "__main__":
    unittest.main()
