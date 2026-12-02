"""Chromaprint fingerprinting for a local audio file.

This module is independent of Navidrome, the source database, and all external
APIs. It only reads a local file and invokes the ``fpcalc`` binary.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from .models import FingerprintResult


class FingerprintError(RuntimeError):
    """Base class for fingerprinting failures."""


class FpcalcNotFound(FingerprintError):
    """Raised when the fpcalc binary is unavailable."""


class FingerprintTimeout(FingerprintError):
    """Raised when fpcalc exceeds the configured timeout."""


class InvalidAudioError(FingerprintError):
    """Raised when the file is missing, unreadable, or not usable by fpcalc."""


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream a file through SHA-256 and return its hex digest."""
    candidate = Path(path)
    digest = hashlib.sha256()
    with candidate.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_file(
    path: str | Path,
    *,
    fpcalc_binary: str = "fpcalc",
    timeout_seconds: float = 120.0,
) -> FingerprintResult:
    """Fingerprint one local audio file with Chromaprint's ``fpcalc``.

    Returns a :class:`FingerprintResult` containing the fingerprint, duration,
    and SHA-256 of the exact bytes that were fingerprinted.
    """
    candidate = Path(path).expanduser()
    if not candidate.is_file():
        raise InvalidAudioError(f"Audio file does not exist: {candidate}")
    if candidate.stat().st_size <= 0:
        raise InvalidAudioError(f"Audio file is empty: {candidate}")

    command = [fpcalc_binary, "-json", str(candidate)]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
        )
    except FileNotFoundError as exc:
        raise FpcalcNotFound(
            f"Could not find fpcalc binary {fpcalc_binary!r}; install Chromaprint "
            "or set MIGRATION_FPCALC_BINARY"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise FingerprintTimeout(
            f"fpcalc timed out after {timeout_seconds:g} seconds for {candidate.name}"
        ) from exc

    if completed.returncode != 0:
        detail = " ".join((completed.stderr or "").split())[:300] or "no stderr output"
        raise InvalidAudioError(
            f"fpcalc failed for {candidate.name} with exit code {completed.returncode}: {detail}"
        )

    try:
        payload = json.loads(completed.stdout or "")
    except json.JSONDecodeError as exc:
        raise InvalidAudioError(
            f"fpcalc returned malformed JSON for {candidate.name}"
        ) from exc

    if not isinstance(payload, dict):
        raise InvalidAudioError(f"fpcalc returned a non-object JSON value for {candidate.name}")

    fingerprint = payload.get("fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise InvalidAudioError(f"fpcalc returned an empty fingerprint for {candidate.name}")

    duration_raw = payload.get("duration")
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError) as exc:
        raise InvalidAudioError(f"fpcalc returned an invalid duration for {candidate.name}") from exc
    if duration <= 0:
        raise InvalidAudioError(f"fpcalc returned a non-positive duration for {candidate.name}")

    version_raw = payload.get("version")
    version = None if version_raw is None else str(version_raw)

    return FingerprintResult(
        value=fingerprint.strip(),
        duration_seconds=int(round(duration)),
        audio_sha256=sha256_file(candidate),
        fpcalc_version=version,
    )


__all__ = [
    "FingerprintError",
    "FpcalcNotFound",
    "InvalidAudioError",
    "FingerprintTimeout",
    "fingerprint_file",
    "sha256_file",
]
