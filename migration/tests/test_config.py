from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from migration.config import (
    DEFAULT_CHECKPOINT_MAX_RETRIES,
    DEFAULT_CHECKPOINT_RETRY_DELAY_SECONDS,
    DEFAULT_CHECKPOINT_STALE_SECONDS,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_EMBEDDING_MODEL_NAME,
    DEFAULT_EMBEDDING_MODEL_VERSION,
    DEFAULT_MAX_TRACKS_PER_RUN,
    DEFAULT_TEST_MAX_TRACKS,
    MigrationConfigError,
    PROJECT_ROOT,
    load_config,
    project_path,
)


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.env = {
            "MIGRATION_SOURCE_DB_PATH": str(Path(self.tmp.name) / "source.db"),
            "MIGRATION_TEMP_DIR": str(Path(self.tmp.name) / "temp"),
            "MIGRATION_OUTPUT_DIR": str(Path(self.tmp.name) / "output"),
            "MIGRATION_ACOUSTID_API_KEY": "acoustid-key",
            "MIGRATION_MUSICBRAINZ_USER_AGENT": "SongAnalyserPoC/0.1",
            "MIGRATION_MUSICBRAINZ_CONTACT": "test@example.com",
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _load(self, **overrides: str):
        env = dict(self.env)
        env.update(overrides)
        with patch.dict(os.environ, env, clear=True), patch(
            "migration.config.load_env"
        ) as load_env_mock:
            config = load_config()
        load_env_mock.assert_called_once_with()
        return config

    def test_defaults_and_path_resolution(self) -> None:
        config = self._load()

        self.assertEqual(config.source_db_path, Path(self.env["MIGRATION_SOURCE_DB_PATH"]))
        self.assertEqual(config.temp_dir, Path(self.env["MIGRATION_TEMP_DIR"]))
        self.assertEqual(config.output_dir, Path(self.env["MIGRATION_OUTPUT_DIR"]))
        self.assertEqual(config.fpcalc_binary, "fpcalc")
        self.assertEqual(config.acoustid_api_key, "acoustid-key")
        self.assertEqual(config.acoustid_meta, "recordings releases releasegroups isrcs")
        self.assertIsNone(config.acoustid_user_key)
        self.assertEqual(config.musicbrainz_delay_seconds, 1.0)
        self.assertEqual(config.fingerprint_timeout_seconds, 120.0)
        self.assertEqual(config.download_format, "wav")
        self.assertFalse(config.use_download_endpoint)
        self.assertIsNone(config.database_url)
        self.assertEqual(config.embedding_model_name, DEFAULT_EMBEDDING_MODEL_NAME)
        self.assertEqual(config.embedding_model_version, DEFAULT_EMBEDDING_MODEL_VERSION)
        self.assertEqual(config.embedding_dim, DEFAULT_EMBEDDING_DIM)
        self.assertEqual(
            config.checkpoint_path,
            Path(self.env["MIGRATION_TEMP_DIR"]) / "migration_checkpoint.sqlite3",
        )
        self.assertEqual(config.max_tracks_per_run, DEFAULT_MAX_TRACKS_PER_RUN)
        self.assertEqual(config.test_max_tracks, DEFAULT_TEST_MAX_TRACKS)
        self.assertEqual(config.checkpoint_max_retries, DEFAULT_CHECKPOINT_MAX_RETRIES)
        self.assertEqual(
            config.checkpoint_retry_delay_seconds,
            DEFAULT_CHECKPOINT_RETRY_DELAY_SECONDS,
        )
        self.assertEqual(
            config.checkpoint_stale_seconds,
            DEFAULT_CHECKPOINT_STALE_SECONDS,
        )

    def test_run_mode_limits_and_checkpoint_overrides(self) -> None:
        config = self._load(
            MIGRATION_MAX_TRACKS_PER_RUN="12",
            MIGRATION_TEST_MAX_TRACKS="2",
            MIGRATION_CHECKPOINT_MAX_RETRIES="4",
            MIGRATION_CHECKPOINT_RETRY_DELAY_SECONDS="30",
            MIGRATION_CHECKPOINT_STALE_SECONDS="600",
        )

        self.assertEqual(config.max_tracks_per_run, 12)
        self.assertEqual(config.test_max_tracks, 2)
        self.assertEqual(config.checkpoint_max_retries, 4)
        self.assertEqual(config.checkpoint_retry_delay_seconds, 30)
        self.assertEqual(config.checkpoint_stale_seconds, 600)

    def test_embedding_filter_overrides(self) -> None:
        config = self._load(
            MIGRATION_EMBED_MODEL_NAME="custom-effnet",
            MIGRATION_EMBED_MODEL_VERSION="7",
            MIGRATION_EMBED_DIM="64",
        )

        self.assertEqual(config.embedding_model_name, "custom-effnet")
        self.assertEqual(config.embedding_model_version, "7")
        self.assertEqual(config.embedding_dim, 64)

    def test_checkpoint_path_override(self) -> None:
        config = self._load(MIGRATION_CHECKPOINT_PATH="temp/custom-checkpoint.sqlite3")
        self.assertEqual(
            config.checkpoint_path,
            PROJECT_ROOT / "temp" / "custom-checkpoint.sqlite3",
        )

    def test_invalid_embedding_dim_raises_config_error(self) -> None:
        with self.assertRaises(MigrationConfigError):
            self._load(MIGRATION_EMBED_DIM="0")

    def test_database_url_is_validated_only_when_requested(self) -> None:
        config = self._load()
        self.assertIsNone(config.database_url)
        with self.assertRaises(MigrationConfigError):
            config.validate_database_config()

        invalid = self._load(MIGRATION_DATABASE_URL="mysql://localhost/songanalyser")
        with self.assertRaises(MigrationConfigError):
            invalid.validate_database_config()

        valid = self._load(
            MIGRATION_DATABASE_URL="postgresql://user:pass@localhost:5432/songanalyser"
        )
        valid.validate_database_config()

    def test_plus_separated_acoustid_meta_is_normalized(self) -> None:
        config = self._load(
            MIGRATION_ACOUSTID_META="recordings+releases+releasegroups+isrcs"
        )

        self.assertEqual(config.acoustid_meta, "recordings releases releasegroups isrcs")

    def test_relative_paths_resolve_against_project_root(self) -> None:
        config = self._load(MIGRATION_SOURCE_DB_PATH="temp/custom.db")

        self.assertEqual(config.source_db_path, PROJECT_ROOT / "temp" / "custom.db")

    def test_project_path_accepts_absolute_path(self) -> None:
        absolute = Path(self.tmp.name) / "absolute"
        self.assertEqual(project_path(absolute), absolute)

    def test_validate_api_config_reports_all_missing_values(self) -> None:
        config = self._load(
            MIGRATION_ACOUSTID_API_KEY="",
            MIGRATION_MUSICBRAINZ_USER_AGENT="",
            MIGRATION_MUSICBRAINZ_CONTACT="",
        )

        with self.assertRaises(MigrationConfigError) as context:
            config.validate_api_config()

        message = str(context.exception)
        self.assertIn("MIGRATION_ACOUSTID_API_KEY", message)
        self.assertIn("MIGRATION_MUSICBRAINZ_USER_AGENT", message)
        self.assertIn("MIGRATION_MUSICBRAINZ_CONTACT", message)

    def test_musicbrainz_delay_must_respect_rate_limit(self) -> None:
        config = self._load(MIGRATION_MUSICBRAINZ_DELAY_SECONDS="0.5")

        with self.assertRaises(MigrationConfigError):
            config.validate_api_config()

    def test_invalid_numeric_settings_raise_config_error(self) -> None:
        with self.assertRaises(MigrationConfigError):
            self._load(MIGRATION_MAX_RETRIES="many")
        with self.assertRaises(MigrationConfigError):
            self._load(MIGRATION_DOWNLOAD_MAX_BITRATE="fast")
        with self.assertRaises(MigrationConfigError):
            self._load(MIGRATION_DOWNLOAD_MAX_BITRATE="-1")


if __name__ == "__main__":
    unittest.main()
