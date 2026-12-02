from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from migration.fingerprint import (
    FingerprintTimeout,
    FpcalcNotFound,
    InvalidAudioError,
    fingerprint_file,
)


class FingerprintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.audio_path = Path(self.tmp.name) / "sample.mp3"
        self.audio_path.write_bytes(b"fake-audio-bytes")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _completed(self, *, stdout: str, returncode: int = 0, stderr: str = "") -> SimpleNamespace:
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    def test_fingerprint_file_parses_fpcalc_json(self) -> None:
        payload = {"duration": 123.4, "fingerprint": "AQABxyz", "version": 2}
        with patch(
            "migration.fingerprint.subprocess.run",
            return_value=self._completed(stdout=json.dumps(payload)),
        ) as run_mock:
            result = fingerprint_file(self.audio_path, fpcalc_binary="/usr/bin/fpcalc")

        self.assertEqual(result.value, "AQABxyz")
        self.assertEqual(result.duration_seconds, 123)
        self.assertEqual(result.algorithm, "chromaprint")
        self.assertEqual(result.audio_sha256, hashlib.sha256(b"fake-audio-bytes").hexdigest())
        self.assertEqual(result.fpcalc_version, "2")
        self.assertEqual(run_mock.call_args.args[0][:2], ["/usr/bin/fpcalc", "-json"])

    def test_missing_fpcalc_binary(self) -> None:
        with patch("migration.fingerprint.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaises(FpcalcNotFound):
                fingerprint_file(self.audio_path)

    def test_timeout(self) -> None:
        error = subprocess.TimeoutExpired(cmd=["fpcalc"], timeout=1)
        with patch("migration.fingerprint.subprocess.run", side_effect=error):
            with self.assertRaises(FingerprintTimeout):
                fingerprint_file(self.audio_path)

    def test_nonzero_exit_and_malformed_json(self) -> None:
        with patch(
            "migration.fingerprint.subprocess.run",
            return_value=self._completed(stdout="", returncode=1, stderr="bad file"),
        ):
            with self.assertRaises(InvalidAudioError):
                fingerprint_file(self.audio_path)

        with patch(
            "migration.fingerprint.subprocess.run",
            return_value=self._completed(stdout="not-json"),
        ):
            with self.assertRaises(InvalidAudioError):
                fingerprint_file(self.audio_path)

    def test_empty_fingerprint_is_invalid(self) -> None:
        with patch(
            "migration.fingerprint.subprocess.run",
            return_value=self._completed(stdout=json.dumps({"duration": 10, "fingerprint": ""})),
        ):
            with self.assertRaises(InvalidAudioError):
                fingerprint_file(self.audio_path)

    def test_missing_audio_file_is_invalid(self) -> None:
        with self.assertRaises(InvalidAudioError):
            fingerprint_file(Path(self.tmp.name) / "absent.mp3")


if __name__ == "__main__":
    unittest.main()
