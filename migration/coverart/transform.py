"""Pure helpers for cover-art candidate selection.

This module performs no network calls and no database access. It turns raw
MusicBrainz release objects into normalized candidates, groups them by release
title, and builds the row payload stored in PostgreSQL.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from similarity_report import normalize_metadata


class CoverArtTransformError(ValueError):
    """Raised when a cover-art payload cannot be normalized safely."""


@dataclass(frozen=True)
class ReleaseCandidate:
    """One release that can be checked against the Cover Art Archive."""

    release_mbid: str
    release_title: str
    release_artist: str | None = None


@dataclass(frozen=True)
class CoverArtRecord:
    """One release row for a target track (images may be empty)."""

    track_id: int
    release_mbid: str
    release_title: str
    title_norm: str
    release_artist: str | None
    caa_release_url: str
    image_url: str | None
    images: tuple[dict[str, Any], ...]


def normalize_title(value: Any) -> str:
    """Return a stable grouping key for a release title."""
    normalized = normalize_metadata(value)
    if normalized:
        return normalized
    # ``normalize_metadata`` strips punctuation; keep a fallback so a title
    # such as ``"..."`` does not collapse all releases into one group.
    return " ".join(re.split(r"\s+", str(value or "").strip().casefold())).strip()


def release_artist_text(value: Any) -> str | None:
    """Flatten a MusicBrainz release ``artist-credit`` list into display text."""
    entries = value if isinstance(value, (list, tuple)) else [value]
    parts: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        artist = entry.get("artist") if isinstance(entry.get("artist"), dict) else {}
        name = entry.get("name") or artist.get("name")
        if not name:
            continue
        parts.append(str(name))
        joinphrase = entry.get("joinphrase")
        if joinphrase:
            parts.append(str(joinphrase))
    text = "".join(parts).strip()
    return text or None


def release_candidates_from_raw(releases: Any) -> tuple[ReleaseCandidate, ...]:
    """Deduplicate raw MusicBrainz releases by MBID, preserving first-seen order."""
    candidates: list[ReleaseCandidate] = []
    seen: set[str] = set()
    for release in _dict_list(releases):
        mbid = _text(release.get("mbid")) or _text(release.get("id"))
        title = _text(release.get("title"))
        if not mbid or not title:
            continue
        key = mbid.lower()
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            ReleaseCandidate(
                release_mbid=key,
                release_title=title,
                release_artist=release_artist_text(release.get("artist-credit")),
            )
        )
    return tuple(candidates)


def group_candidates(
    candidates: Iterable[ReleaseCandidate],
) -> dict[str, tuple[ReleaseCandidate, ...]]:
    """Group candidates by normalized title with deterministic ordering."""
    groups: dict[str, list[ReleaseCandidate]] = {}
    for candidate in candidates:
        title_norm = normalize_title(candidate.release_title)
        groups.setdefault(title_norm, []).append(candidate)
    return {
        title_norm: tuple(
            sorted(
                _dedupe_by_mbid(values),
                key=lambda item: (item.release_mbid, item.release_title.casefold()),
            )
        )
        for title_norm, values in sorted(groups.items())
    }


def main_image_url(images: Iterable[dict[str, Any]]) -> str | None:
    """Return the front image URL, falling back to the first usable image."""
    usable = [image for image in images if _text(image.get("image"))]
    for image in usable:
        if bool(image.get("front")):
            return _prefer_https(_text(image.get("image")))
    return _prefer_https(_text(usable[0].get("image"))) if usable else None


def _prefer_https(url: str | None) -> str | None:
    """Upgrade Cover Art Archive/Internet Archive URLs to HTTPS when possible."""
    if url is None:
        return None
    for host in ("http://coverartarchive.org/", "http://archive.org/"):
        if url.startswith(host):
            return "https://" + url[len("http://") :]
    return url


def build_cover_record(
    track_id: int,
    candidate: ReleaseCandidate,
    *,
    images: Iterable[dict[str, Any]],
    caa_release_url: str | None = None,
) -> CoverArtRecord:
    """Build one persisted row for a release.

    ``images`` may be empty when the release has no Cover Art Archive artwork;
    ``image_url`` is then ``None`` and the stored ``images`` array is ``[]``.
    """
    image_list = tuple(image for image in images if isinstance(image, dict))
    if int(track_id) <= 0:
        raise CoverArtTransformError("track_id must be > 0")
    if not candidate.release_mbid.strip():
        raise CoverArtTransformError("release_mbid must not be empty")
    if not candidate.release_title.strip():
        raise CoverArtTransformError("release_title must not be empty")

    return CoverArtRecord(
        track_id=int(track_id),
        release_mbid=candidate.release_mbid.strip().lower(),
        release_title=candidate.release_title.strip(),
        title_norm=normalize_title(candidate.release_title),
        release_artist=(
            candidate.release_artist.strip()
            if candidate.release_artist and candidate.release_artist.strip()
            else None
        ),
        caa_release_url=(
            caa_release_url
            or f"https://coverartarchive.org/release/{candidate.release_mbid.strip().lower()}"
        ),
        image_url=main_image_url(image_list),
        images=image_list,
    )


def build_caa_release_url(release_mbid: str) -> str:
    """Return the canonical Cover Art Archive release endpoint for an MBID."""
    return f"https://coverartarchive.org/release/{str(release_mbid).strip().lower()}"


def _dedupe_by_mbid(
    candidates: Iterable[ReleaseCandidate],
) -> list[ReleaseCandidate]:
    seen: set[str] = set()
    unique: list[ReleaseCandidate] = []
    for candidate in candidates:
        key = candidate.release_mbid.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, dict)]
    return []


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


__all__ = [
    "CoverArtRecord",
    "CoverArtTransformError",
    "ReleaseCandidate",
    "build_caa_release_url",
    "build_cover_record",
    "group_candidates",
    "main_image_url",
    "normalize_title",
    "release_artist_text",
    "release_candidates_from_raw",
]
