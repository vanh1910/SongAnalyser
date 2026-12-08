"""Read-only access to target track IDs and primary MBIDs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence


class CoverArtSourceError(RuntimeError):
    """Raised when the target track list cannot be read."""


@dataclass(frozen=True)
class TargetTrack:
    """One target row that needs cover art."""

    track_id: int
    primary_mbid: str


def load_target_tracks(connection: Any) -> list[TargetTrack]:
    """Return target tracks ordered by ``tracks.id``."""
    try:
        cursor = connection.cursor()
        try:
            cursor.execute(
                "SELECT id, primary_mbid::text FROM tracks ORDER BY id"
            )
            rows = cursor.fetchall()
        finally:
            cursor.close()
    except Exception as exc:
        raise CoverArtSourceError(f"Unable to read target tracks: {exc}") from exc

    tracks: list[TargetTrack] = []
    for track_id, mbid in rows:
        text = str(mbid or "").strip().lower()
        if not text:
            continue
        tracks.append(TargetTrack(track_id=int(track_id), primary_mbid=text))
    return tracks


def select_target_tracks(
    tracks: Sequence[TargetTrack],
    requested_track_ids: Sequence[int] | None = None,
) -> tuple[list[TargetTrack], int, int]:
    """Apply an optional target-ID filter and report missing requested IDs."""
    if not requested_track_ids:
        return list(tracks), 0, 0

    requested = {int(value) for value in requested_track_ids}
    selected = [track for track in tracks if track.track_id in requested]
    present = {track.track_id for track in selected}
    return selected, len(requested), len(requested - present)


__all__ = [
    "CoverArtSourceError",
    "TargetTrack",
    "load_target_tracks",
    "select_target_tracks",
]
