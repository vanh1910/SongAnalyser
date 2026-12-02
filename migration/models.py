"""Lightweight data structures shared by the identification PoC."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SelectedTrack:
    """Track metadata read from the existing SQLite database."""

    local_id: int
    navidrome_id: str
    title: str
    artist: str | None
    artist_id: str | None
    album: str | None
    duration_seconds: float | None
    year: int | None
    suffix: str | None
    path: str | None
    status: str | None

    def download_payload(self) -> dict[str, Any]:
        """Return the minimum payload accepted by NavidromeClient.download_track."""
        return {
            "id": self.navidrome_id,
            "title": self.title,
            "suffix": self.suffix,
            "path": self.path,
        }


@dataclass(frozen=True)
class FingerprintResult:
    """Result of fingerprinting one local audio file with Chromaprint."""

    value: str
    duration_seconds: int
    audio_sha256: str
    algorithm: str = "chromaprint"
    fpcalc_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "value": self.value,
            "duration": self.duration_seconds,
            "audio_sha256": self.audio_sha256,
            "fpcalc_version": self.fpcalc_version,
        }


@dataclass(frozen=True)
class AcoustIDMatch:
    """One recording returned by AcoustID, retaining its score and raw objects."""

    acoustid_id: str | None
    score: float | None
    recording_mbid: str
    recording_raw: dict[str, Any]
    result_raw: dict[str, Any]


@dataclass(frozen=True)
class AcoustIDLookupResult:
    """All matches and the raw AcoustID response for one fingerprint lookup."""

    status: str
    raw_response: dict[str, Any]
    matches: tuple[AcoustIDMatch, ...] = ()
    request: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MusicBrainzRecordingLookup:
    """One MusicBrainz recording lookup, raw plus extracted convenience fields."""

    mbid: str
    raw_response: dict[str, Any]
    extracted: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class MusicBrainzArtistLookup:
    """Artist lookup used to obtain aliases for recording artist credits."""

    mbid: str
    raw_response: dict[str, Any]
    name: str | None
    aliases: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class MusicBrainzLookupResult:
    """MusicBrainz recordings plus related artist lookups."""

    recordings: tuple[MusicBrainzRecordingLookup, ...] = ()
    artists: tuple[MusicBrainzArtistLookup, ...] = ()


@dataclass
class IdentificationResult:
    """Complete evidence collected for one selected library track."""

    source_track: SelectedTrack
    fingerprint: FingerprintResult | None
    acoustid: AcoustIDLookupResult | None
    musicbrainz: MusicBrainzLookupResult | None
    status: str
    error: str | None
    audio_inspection: dict[str, Any] | None = None
    reason: str | None = None


__all__ = [
    "AcoustIDLookupResult",
    "AcoustIDMatch",
    "FingerprintResult",
    "IdentificationResult",
    "MusicBrainzArtistLookup",
    "MusicBrainzLookupResult",
    "MusicBrainzRecordingLookup",
    "SelectedTrack",
]
