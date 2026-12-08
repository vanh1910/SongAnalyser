"""Pure transformation of AcoustID/MusicBrainz evidence into migration rows.

This module does not perform network calls, read SQLite, or write PostgreSQL.
Unmatched or unresolved inputs return an explicit ``no_match`` result.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

from similarity_report import normalize_metadata

from .metadata_provider import simplify_url_relations
from .models import (
    AcoustIDLookupResult,
    AcoustIDMatch,
    IdentificationResult,
    MusicBrainzArtistLookup,
    MusicBrainzLookupResult,
    MusicBrainzRecordingLookup,
    SelectedTrack,
    TrackArtist,
    TrackVariant,
    TransformedTrack,
)


NO_ACOUSTID_MATCHES = "no_acoustid_matches"
NO_RESOLVED_RECORDING_MBID = "no_resolved_recording_mbid"
NO_USABLE_ACOUSTID_MATCH = "no_usable_acoustid_match"


@dataclass(frozen=True)
class TransformResult:
    """Either a migration-ready payload or an explicit skip reason."""

    status: str
    payload: TransformedTrack | None = None
    reason: str | None = None


@dataclass(frozen=True)
class _Candidate:
    recording: MusicBrainzRecordingLookup
    match: AcoustIDMatch
    extracted: dict[str, Any]
    recording_mbid: str
    acoustid_id: str
    score: float
    title: str
    artist_display: str
    credits: tuple[dict[str, Any], ...]
    duration_ms: int | None
    duration_diff: float
    title_match: bool
    artist_match: bool


def transform_identification(result: IdentificationResult) -> TransformResult:
    """Transform one completed identification result."""
    return transform_track(result.source_track, result.acoustid, result.musicbrainz)


def transform_track(
    source_track: SelectedTrack,
    acoustid: AcoustIDLookupResult | None,
    musicbrainz: MusicBrainzLookupResult | None,
) -> TransformResult:
    """Choose a primary recording and build the migration payload."""
    if acoustid is None or not acoustid.matches:
        return TransformResult(status="no_match", reason=NO_ACOUSTID_MATCHES)

    resolved = _resolved_recordings(musicbrainz)
    if not resolved:
        return TransformResult(status="no_match", reason=NO_RESOLVED_RECORDING_MBID)

    candidates = _build_candidates(source_track, acoustid.matches, resolved)
    if not candidates:
        return TransformResult(status="no_match", reason=NO_USABLE_ACOUSTID_MATCH)

    ordered = sorted(candidates, key=_candidate_sort_key)
    primary = ordered[0]
    aliases = tuple(
        candidate.recording_mbid
        for candidate in ordered[1:]
        if candidate.recording_mbid != primary.recording_mbid
    )

    releases_summary = _releases_summary(primary.extracted.get("releases"))
    title = primary.title or _text(source_track.title)
    artist_display = primary.artist_display or _text(source_track.artist)
    duration_ms = primary.duration_ms
    if duration_ms is None:
        duration_ms = _source_duration_ms(source_track)
    if duration_ms is None:
        duration_ms = 0

    artists = _track_artists(primary, musicbrainz)
    variants = tuple(
        _track_variant(candidate, primary) for candidate in ordered
    )

    payload = TransformedTrack(
        primary_mbid=primary.recording_mbid,
        acoustid_id=primary.acoustid_id,
        acoustid_score=primary.score,
        title=title,
        artist_display=artist_display,
        primary_album=(
            releases_summary[0]["title"]
            if releases_summary
            else _optional_text(source_track.album)
        ),
        duration_ms=duration_ms,
        release_year=_release_year(releases_summary, source_track.year),
        norm_title=normalize_metadata(title),
        norm_artist=normalize_metadata(artist_display),
        alias_mbids=aliases,
        releases_summary=releases_summary,
        relations=_candidate_relations(primary),
        artists=artists,
        variants=variants,
    )
    return TransformResult(status="ready", payload=payload)


def _resolved_recordings(
    musicbrainz: MusicBrainzLookupResult | None,
) -> dict[str, MusicBrainzRecordingLookup]:
    if musicbrainz is None:
        return {}
    resolved: dict[str, MusicBrainzRecordingLookup] = {}
    for recording in musicbrainz.recordings:
        if recording.error is not None:
            continue
        mbid = _text(recording.mbid) or _text(
            (recording.raw_response or {}).get("id")
        )
        if not mbid:
            continue
        resolved.setdefault(mbid, recording)
    return resolved


def _build_candidates(
    source_track: SelectedTrack,
    matches: Iterable[AcoustIDMatch],
    recordings: dict[str, MusicBrainzRecordingLookup],
) -> list[_Candidate]:
    source_duration = _source_duration_ms(source_track)
    best_by_mbid: dict[str, _Candidate] = {}
    for match in matches:
        mbid = _text(match.recording_mbid)
        recording = recordings.get(mbid)
        if recording is None:
            continue
        candidate = _build_candidate(
            source_track, source_duration, mbid, match, recording
        )
        if candidate is None:
            continue
        current = best_by_mbid.get(mbid)
        if current is None or _match_sort_key(candidate) < _match_sort_key(current):
            best_by_mbid[mbid] = candidate
    return list(best_by_mbid.values())


def _build_candidate(
    source_track: SelectedTrack,
    source_duration: int | None,
    recording_mbid: str,
    match: AcoustIDMatch,
    recording: MusicBrainzRecordingLookup,
) -> _Candidate | None:
    extracted = recording.extracted if isinstance(recording.extracted, dict) else {}
    result_raw = match.result_raw if isinstance(match.result_raw, dict) else {}
    acoustid_id = _text(match.acoustid_id) or _text(result_raw.get("id"))
    score = _as_float(match.score)
    if score is None:
        score = _as_float(result_raw.get("score"))
    if not acoustid_id or score is None:
        return None

    title = (
        _text(extracted.get("title"))
        or _text((match.recording_raw or {}).get("title"))
        or _text(source_track.title)
    )
    credits = _artist_credits(extracted, match)
    artist_display = _artist_display(credits) or _text(source_track.artist)
    duration_ms = _as_int(extracted.get("length_ms"))
    if duration_ms is not None and duration_ms <= 0:
        duration_ms = None
    duration_diff = (
        float(abs(source_duration - duration_ms))
        if source_duration is not None and duration_ms is not None
        else math.inf
    )
    return _Candidate(
        recording=recording,
        match=match,
        extracted=extracted,
        recording_mbid=recording_mbid,
        acoustid_id=acoustid_id,
        score=score,
        title=title,
        artist_display=artist_display,
        credits=tuple(credits),
        duration_ms=duration_ms,
        duration_diff=duration_diff,
        title_match=normalize_metadata(title) == normalize_metadata(source_track.title),
        artist_match=(
            normalize_metadata(artist_display)
            == normalize_metadata(source_track.artist)
        ),
    )


def _match_sort_key(candidate: _Candidate) -> tuple[float, str]:
    """Prefer the highest-scoring AcoustID result for one recording MBID."""
    return (-candidate.score, candidate.acoustid_id)


def _candidate_sort_key(candidate: _Candidate) -> tuple[float, float, int, int, str]:
    return (
        -candidate.score,
        candidate.duration_diff,
        -int(candidate.title_match),
        -int(candidate.artist_match),
        candidate.recording_mbid,
    )


def _artist_credits(
    extracted: dict[str, Any], match: AcoustIDMatch
) -> list[dict[str, Any]]:
    raw_credits = extracted.get("artist_credit")
    credits: list[dict[str, Any]] = []
    if isinstance(raw_credits, list):
        for entry in raw_credits:
            if not isinstance(entry, dict):
                continue
            name = _text(entry.get("name"))
            if not name:
                continue
            credits.append(
                {
                    "mbid": _optional_text(entry.get("mbid")),
                    "name": name,
                    "sort_name": _optional_text(entry.get("sort_name")),
                    "joinphrase": _raw_text(entry.get("joinphrase")),
                }
            )
    if credits:
        return credits

    for artist in _dict_list((match.recording_raw or {}).get("artists")):
        name = _text(artist.get("name"))
        if name:
            credits.append(
                {
                    "mbid": _optional_text(artist.get("id")),
                    "name": name,
                    "sort_name": None,
                    "joinphrase": "",
                }
            )
    return credits


def _artist_display(credits: Iterable[dict[str, Any]]) -> str:
    return "".join(
        f"{credit['name']}{credit.get('joinphrase', '')}" for credit in credits
    ).strip()


def _track_artists(
    primary: _Candidate,
    musicbrainz: MusicBrainzLookupResult | None,
) -> tuple[TrackArtist, ...]:
    lookups: dict[str, MusicBrainzArtistLookup] = {}
    if musicbrainz is not None:
        for lookup in musicbrainz.artists:
            if lookup.mbid:
                lookups.setdefault(lookup.mbid, lookup)

    artists: list[TrackArtist] = []
    for position, credit in enumerate(primary.credits):
        mbid = credit.get("mbid")
        lookup = lookups.get(mbid) if mbid else None
        relations = _lookup_relations(lookup)
        artists.append(
            TrackArtist(
                mbid=mbid,
                name=str(credit["name"]),
                sort_name=credit.get("sort_name"),
                join_phrase=str(credit.get("joinphrase") or ""),
                position=position,
                relations=relations,
            )
        )
    return tuple(artists)


def _lookup_relations(
    lookup: MusicBrainzArtistLookup | None,
) -> tuple[dict[str, str], ...]:
    if lookup is None:
        return ()
    relations = simplify_url_relations(lookup.url_rels)
    if relations:
        return tuple(relations)
    return tuple(simplify_url_relations((lookup.raw_response or {}).get("relations")))


def _candidate_relations(candidate: _Candidate) -> tuple[dict[str, str], ...]:
    relations = simplify_url_relations(candidate.extracted.get("url_rels"))
    if relations:
        return tuple(relations)
    return tuple(
        simplify_url_relations((candidate.recording.raw_response or {}).get("relations"))
    )


def _track_variant(candidate: _Candidate, primary: _Candidate) -> TrackVariant:
    releases = tuple(
        dict(release)
        for release in _dict_list(candidate.extracted.get("releases"))
    )
    return TrackVariant(
        recording_mbid=candidate.recording_mbid,
        acoustid_id=candidate.acoustid_id,
        acoustid_score=candidate.score,
        title=candidate.title,
        artist_display=candidate.artist_display,
        duration_ms=candidate.duration_ms,
        variant_type=_variant_type(candidate, primary),
        releases=releases,
    )


def _variant_type(candidate: _Candidate, primary: _Candidate) -> str:
    if candidate.recording_mbid == primary.recording_mbid:
        return "primary"
    text = (
        f"{candidate.title} {candidate.extracted.get('disambiguation') or ''}"
    ).casefold()
    if re.search(r"\binstrumental\b", text):
        return "instrumental"
    if re.search(r"\blive\b", text):
        return "live"
    if re.search(r"\bremix(?:ed)?\b", text):
        return "remix"
    if (
        normalize_metadata(candidate.title) == normalize_metadata(primary.title)
        and normalize_metadata(candidate.artist_display)
        == normalize_metadata(primary.artist_display)
    ):
        return "duplicate"
    return "other"


def _releases_summary(value: Any) -> tuple[dict[str, Any], ...]:
    summary: list[dict[str, Any]] = []
    seen: set[tuple[str, str | None]] = set()
    for release in _dict_list(value):
        title = _text(release.get("title"))
        if not title:
            continue
        date = _optional_text(release.get("date"))
        key = (title, date)
        if key in seen:
            continue
        seen.add(key)
        summary.append({"title": title, "date": date})
    return tuple(summary)


def _release_year(
    releases_summary: tuple[dict[str, Any], ...], fallback: int | None
) -> int | None:
    for release in releases_summary:
        date = release.get("date")
        if not date:
            continue
        match = re.match(r"^(\d{4})", str(date))
        if match:
            return int(match.group(1))
    return fallback


def _source_duration_ms(source_track: SelectedTrack) -> int | None:
    duration = _as_float(source_track.duration_seconds)
    if duration is None or duration <= 0:
        return None
    return int(round(duration * 1000))


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, dict)]
    if isinstance(value, dict):
        return [value]
    return []


def _text(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _raw_text(value: Any) -> str:
    return "" if value is None else str(value)


def _optional_text(value: Any) -> str | None:
    text = _text(value)
    return text or None


def _as_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


__all__ = [
    "NO_ACOUSTID_MATCHES",
    "NO_RESOLVED_RECORDING_MBID",
    "NO_USABLE_ACOUSTID_MATCH",
    "TransformResult",
    "transform_identification",
    "transform_track",
]
