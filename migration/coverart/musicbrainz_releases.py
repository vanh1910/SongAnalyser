"""MusicBrainz fallback for release IDs not found in stored PoC output."""

from __future__ import annotations

from ..metadata_provider import MusicBrainzClient
from .config import CoverArtConfig
from .transform import ReleaseCandidate, release_candidates_from_raw


class MusicBrainzReleaseError(RuntimeError):
    """Raised when the fallback MusicBrainz lookup cannot run."""


def build_musicbrainz_client(config: CoverArtConfig) -> MusicBrainzClient:
    """Create a MusicBrainz client that only fetches recording releases."""
    config.validate_musicbrainz_config()
    return MusicBrainzClient(
        config.musicbrainz_user_agent,
        config.musicbrainz_contact,
        delay_seconds=config.musicbrainz_delay_seconds,
        timeout_seconds=config.request_timeout_seconds,
        max_retries=config.max_retries,
        backoff_seconds=config.retry_backoff_seconds,
        fetch_artist_aliases=False,
    )


def lookup_release_candidates(
    client: MusicBrainzClient, recording_mbid: str
) -> tuple[ReleaseCandidate, ...]:
    """Return releases for one recording MBID via a MusicBrainz lookup.

    Returns an empty tuple when the lookup fails or the recording has no
    releases. The caller logs and continues; a single missing recording must not
    abort the whole migration.
    """
    mbid = str(recording_mbid).strip()
    if not mbid:
        return ()
    result = client.lookup_recordings([mbid])
    candidates: list[ReleaseCandidate] = []
    seen: set[str] = set()
    for recording in result.recordings:
        if recording.error is not None:
            continue
        raw = recording.raw_response if isinstance(recording.raw_response, dict) else {}
        for candidate in release_candidates_from_raw(raw.get("releases")):
            key = candidate.release_mbid.strip().lower()
            if key in seen:
                continue
            seen.add(key)
            candidates.append(candidate)
    return tuple(candidates)


__all__ = [
    "MusicBrainzReleaseError",
    "build_musicbrainz_client",
    "lookup_release_candidates",
]
