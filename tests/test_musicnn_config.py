from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pipeline
from pipeline_config import PipelineConfig


class MusicNNConfigTests(unittest.TestCase):
    def _config(self) -> PipelineConfig:
        return PipelineConfig.from_env(
            mode="test",
            max_tracks_override=0,
            enable_genre_override=False,
        )

    def test_musicnn_is_disabled_by_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            config = self._config()

        root = Path(pipeline.__file__).resolve().parent
        self.assertFalse(config.enable_musicnn)
        self.assertEqual(config.musicnn_model_path, root / "models" / "msd-musicnn-1.pb")
        self.assertEqual(config.musicnn_labels_path, root / "models" / "msd-musicnn-1.json")
        self.assertEqual(config.musicnn_model_name, "msd-musicnn")
        self.assertEqual(config.musicnn_model_version, "1")

    def test_musicnn_env_overrides_are_applied(self) -> None:
        with patch.dict(
            os.environ,
            {
                "SONGANALYSER_ENABLE_MUSICNN": "yes",
                "SONGANALYSER_MUSICNN_MODEL": "custom.pb",
                "SONGANALYSER_MUSICNN_LABELS": "custom.json",
                "SONGANALYSER_MUSICNN_MODEL_NAME": "custom-musicnn",
                "SONGANALYSER_MUSICNN_MODEL_VERSION": "2",
            },
            clear=True,
        ):
            config = self._config()

        root = Path(pipeline.__file__).resolve().parent
        self.assertTrue(config.enable_musicnn)
        self.assertEqual(config.musicnn_model_path, root / "models" / "custom.pb")
        self.assertEqual(config.musicnn_labels_path, root / "models" / "custom.json")
        self.assertEqual(config.musicnn_model_name, "custom-musicnn")
        self.assertEqual(config.musicnn_model_version, "2")

    def test_cli_flags_enable_musicnn(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(pipeline.build_config(pipeline.parse_args([])).enable_musicnn)
            for flag in ("--enable-musicnn", "--backfill-musicnn"):
                with self.subTest(flag=flag):
                    config = pipeline.build_config(pipeline.parse_args([flag]))
                    self.assertTrue(config.enable_musicnn)


class MusicNNPreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        self.models = self.root / "models"
        self.models.mkdir()
        self.model = self.models / "msd-musicnn-1.pb"
        self.model.write_bytes(b"fake-musicnn")
        self.labels = self.models / "msd-musicnn-1.json"
        self.labels.write_text(json.dumps([f"tag-{i}" for i in range(50)]), encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _config(self) -> PipelineConfig:
        with patch.dict(os.environ, {}, clear=True):
            base = PipelineConfig.from_env(
                mode="test",
                max_tracks_override=1,
                enable_genre_override=False,
                enable_musicnn_override=True,
            )
        return replace(
            base,
            model_dir=self.models,
            musicnn_model_path=self.model,
            musicnn_labels_path=self.labels,
            worker_script_path=Path(pipeline.__file__).resolve().parent / "inference_worker.py",
            skip_smoke_test=True,
        )

    def test_preflight_accepts_valid_musicnn_files(self) -> None:
        pipeline.preflight_models(self._config())  # must not raise

    def test_preflight_reports_missing_musicnn_model(self) -> None:
        config = replace(self._config(), musicnn_model_path=self.models / "absent.pb")

        with self.assertRaises(pipeline.PipelineInitializationError) as ctx:
            pipeline.preflight_models(config)

        self.assertIn("absent.pb", str(ctx.exception))

    def test_preflight_rejects_wrong_musicnn_label_count(self) -> None:
        self.labels.write_text(json.dumps(["rock", "pop"]), encoding="utf-8")

        with self.assertRaises(pipeline.PipelineInitializationError) as ctx:
            pipeline.preflight_models(self._config())

        self.assertIn("50 labels", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
