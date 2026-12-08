"""Lightweight data structures shared by the identification PoC."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    embedding_blob: bytes | None = None
    embedding_dim: int | None = None

    def download_payload(self) -> dict[str, Any]:
        """Return the minimum payload accepted by NavidromeClient.download_track."""
        return {
            "id": self.navidrome_id,
            "title": self.title,
            "suffix": self.suffix,
            "path": self.path,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-safe metadata, excluding the internal embedding blob."""
        payload = asdict(self)
        payload.pop("embedding_blob", None)
        return payload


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
    url_rels: tuple[dict[str, str], ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class MusicBrainzLookupResult:
    """MusicBrainz recordings plus related artist lookups."""

    recordings: tuple[MusicBrainzRecordingLookup, ...] = ()
    artists: tuple[MusicBrainzArtistLookup, ...] = ()


@dataclass(frozen=True)
class TrackArtist:
    """One ordered artist credit for a migrated track."""

    mbid: str | None
    name: str
    sort_name: str | None
    join_phrase: str
    position: int
    relations: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True)
class TrackVariant:
    """One AcoustID/MusicBrainz recording candidate for a track."""

    recording_mbid: str
    acoustid_id: str
    acoustid_score: float
    title: str
    artist_display: str
    duration_ms: int | None
    variant_type: str
    releases: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class TransformedTrack:
    """Metadata ready for the PostgreSQL migration tables."""

    primary_mbid: str
    acoustid_id: str | None
    acoustid_score: float | None
    title: str
    artist_display: str
    primary_album: str | None
    duration_ms: int
    release_year: int | None
    norm_title: str
    norm_artist: str
    alias_mbids: tuple[str, ...]
    releases_summary: tuple[dict[str, Any], ...]
    relations: tuple[dict[str, str], ...]
    artists: tuple[TrackArtist, ...]
    variants: tuple[TrackVariant, ...]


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
    "TrackArtist",
    "TrackVariant",
    "TransformedTrack",
]
