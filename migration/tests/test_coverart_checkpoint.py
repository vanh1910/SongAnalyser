from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from migration.coverart import config as coverart_config
from migration.coverart.checkpoint import (
    advance_checkpoint,
    initialize_checkpoint,
    read_checkpoint,
)


class CoverArtCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "cover art checkpoint.sqlite3"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_read_missing_checkpoint_returns_none(self) -> None:
        self.assertIsNone(read_checkpoint(self.path))

    def test_initialize_seeds_from_latest_existing_track(self) -> None:
        cursor = initialize_checkpoint(self.path, 137)

        self.assertEqual(cursor, 137)
        self.assertEqual(read_checkpoint(self.path), 137)

    def test_initialize_does_not_replace_existing_cursor(self) -> None:
        initialize_checkpoint(self.path, 137)

        cursor = initialize_checkpoint(self.path, 250)

        self.assertEqual(cursor, 137)

    def test_advance_checkpoint_is_monotonic(self) -> None:
        initialize_checkpoint(self.path, 137)

        self.assertEqual(advance_checkpoint(self.path, 141), 141)
        self.assertEqual(advance_checkpoint(self.path, 139), 141)

    def test_reset_checkpoint_sets_cursor_to_zero(self) -> None:
        initialize_checkpoint(self.path, 137)

        cursor = initialize_checkpoint(self.path, 0, reset=True)

        self.assertEqual(cursor, 0)
        self.assertEqual(advance_checkpoint(self.path, 1), 1)

    def test_config_uses_coverart_checkpoint_override(self) -> None:
        with patch.object(coverart_config, "load_env"), patch.dict(
            os.environ,
            {
                "MIGRATION_COVERART_CHECKPOINT_PATH": str(self.path),
                "MIGRATION_TEMP_DIR": "/tmp/ignored-coverart-temp",
            },
        ):
            config = coverart_config.load_coverart_config()

        self.assertEqual(config.checkpoint_path, self.path)


if __name__ == "__main__":
    unittest.main()
