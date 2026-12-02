from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from migration.config import (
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
