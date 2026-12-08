"""Read-only index of stored PoC output files.

The migration PoC writes one JSON file per random/test run under
``migration/output/``. Each successful track contains the raw MusicBrainz
recording payload, including its releases. Building an in-memory index once
avoids re-reading multi-megabyte files for every target track.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from .transform import ReleaseCandidate, release_candidates_from_raw


logger = logging.getLogger(__name__)


class OutputIndexError(RuntimeError):
    """Raised when the stored-output directory cannot be scanned."""


@dataclass(frozen=True)
class OutputIndex:
    """Releases grouped by lowercase recording MBID."""

    releases_by_recording: dict[str, tuple[ReleaseCandidate, ...]] = field(
        default_factory=dict
    )
    files_scanned: int = 0
    files_failed: int = 0
    tracks_scanned: int = 0
    recordings_indexed: int = 0

    def releases_for(self, recording_mbid: str) -> tuple[ReleaseCandidate, ...]:
        key = str(recording_mbid).strip().lower()
        return self.releases_by_recording.get(key, ())


def build_output_index(output_dir: str | Path) -> OutputIndex:
    """Scan ``output_dir/*.json`` and index releases by recording MBID.

    Malformed files are logged and skipped so one bad export cannot abort the
    whole migration.
    """
    directory = Path(output_dir)
    if not directory.exists():
        return OutputIndex()
    if not directory.is_dir():
        raise OutputIndexError(f"Output path is not a directory: {directory}")

    merged: dict[str, list[ReleaseCandidate]] = {}
    files_scanned = 0
    files_failed = 0
    tracks_scanned = 0

    for path in sorted(directory.glob("*.json")):
        files_scanned += 1
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            files_failed += 1
            logger.warning("Skipping unreadable output file %s: %s", path, exc)
            continue
        if not isinstance(document, dict):
            files_failed += 1
            logger.warning("Skipping output file %s: expected a JSON object", path)
            continue
        for recording_mbid, releases in _iter_recordings(document):
            tracks_scanned += 1
            bucket = merged.setdefault(recording_mbid, [])
            bucket.extend(releases)

    index: dict[str, tuple[ReleaseCandidate, ...]] = {}
    for recording_mbid, releases in merged.items():
        index[recording_mbid] = _dedupe(releases)
    recordings_indexed = sum(1 for values in index.values() if values)

    return OutputIndex(
        releases_by_recording=index,
        files_scanned=files_scanned,
        files_failed=files_failed,
        tracks_scanned=tracks_scanned,
        recordings_indexed=recordings_indexed,
    )


def _iter_recordings(
    document: dict[str, Any],
) -> Iterator[tuple[str, tuple[ReleaseCandidate, ...]]]:
    for track in document.get("tracks") or []:
        if not isinstance(track, dict):
            continue
        musicbrainz = track.get("musicbrainz")
        if not isinstance(musicbrainz, dict):
            continue
        for recording in musicbrainz.get("recordings") or []:
            if not isinstance(recording, dict):
                continue
            raw = recording.get("raw_response")
            if not isinstance(raw, dict):
                continue
            mbid = _text(recording.get("mbid")) or _text(raw.get("id"))
            if not mbid:
                continue
            releases = release_candidates_from_raw(raw.get("releases"))
            if releases:
                yield mbid.lower(), releases


def _dedupe(candidates: list[ReleaseCandidate]) -> tuple[ReleaseCandidate, ...]:
    seen: set[str] = set()
    unique: list[ReleaseCandidate] = []
    for candidate in candidates:
        key = candidate.release_mbid.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return tuple(unique)


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


__all__ = ["OutputIndex", "OutputIndexError", "build_output_index"]
