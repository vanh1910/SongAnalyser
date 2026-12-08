"""AcoustID and MusicBrainz API clients for the identification PoC.

This module performs external API communication only. It does not score match
quality, choose canonical metadata, or write to any database.

Verified API notes:
- AcoustID lookup ``meta`` values include ``recordings``, ``releases``,
  ``releasegroups``, ``isrcs``; ``artists`` is not a valid AcoustID meta value.
  Meta values must be sent space-separated; a literal ``+`` becomes ``%2B``
  in query parameters and AcoustID silently ignores the requested fields.
- MusicBrainz recording lookups can include releases, release groups, media,
  artist credits, genres, tags, ISRCs, and URL relations. Artist aliases are
  fetched with separate ``/artist`` lookups because ``aliases`` is not a
  recording include.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any
from urllib.parse import quote

import requests

from .config import (
    DEFAULT_ACOUSTID_META,
    DEFAULT_MUSICBRAINZ_ARTIST_INCLUDES,
    DEFAULT_MUSICBRAINZ_RECORDING_INCLUDES,
    normalize_acoustid_meta,
)
from .models import (
    AcoustIDLookupResult,
    AcoustIDMatch,
    MusicBrainzArtistLookup,
    MusicBrainzLookupResult,
    MusicBrainzRecordingLookup,
)


ACOUSTID_LOOKUP_URL = "https://api.acoustid.org/v2/lookup"
MUSICBRAINZ_API_ROOT = "https://musicbrainz.org/ws/2"
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
CONFIG_STATUSES = frozenset({401, 403})
CONFIG_ERROR_TOKENS = (
    "api key",
    "api_key",
    "client key",
    "client_key",
    "user key",
    "user_key",
    "unauthorized",
    "authentication",
)


class APIError(RuntimeError):
    """Base class for external API failures."""


class APIConfigError(APIError):
    """Configuration/auth failure; should abort the whole run."""


class APIResponseError(APIError):
    """Malformed or non-retryable API response."""


class APITransientError(APIError):
    """Retryable timeout, rate limit, or server error."""


class _RateLimiter:
    """Serialize requests with a minimum delay between calls."""

    def __init__(
        self,
        delay_seconds: float,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.delay_seconds = max(0.0, float(delay_seconds))
        self._sleep = sleep
        self._clock = clock
        self._last_call: float | None = None

    def wait(self) -> None:
        if self.delay_seconds <= 0:
            return
        now = self._clock()
        if self._last_call is not None:
            remaining = self.delay_seconds - (now - self._last_call)
            if remaining > 0:
                self._sleep(remaining)
        self._last_call = self._clock()


def _retry_after_seconds(headers: Any, default: float) -> float:
    items = getattr(headers, "items", None)
    if items is None:
        return default
    for key, value in items():
        if str(key).lower() != "retry-after":
            continue
        try:
            return max(0.0, float(str(value).strip()))
        except (TypeError, ValueError):
            return default
    return default


def _compact_text(value: Any) -> str:
    return " ".join(str(value).split())


def _payload_error_message(payload: Any) -> str:
    """Extract a useful error message from an API JSON body."""
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            for key in ("message", "error", "description"):
                if error.get(key):
                    return _compact_text(error[key])
            return _compact_text(error)
        for key in ("error", "message", "detail"):
            if payload.get(key):
                return _compact_text(payload[key])
        return ""
    return _compact_text(payload) if payload is not None else ""


def _response_error_detail(response: Any) -> str:
    """Return the server-provided explanation for a non-2xx response."""
    try:
        payload = response.json()
    except (AttributeError, ValueError):
        payload = None
    detail = _payload_error_message(payload)
    return detail or _compact_text(getattr(response, "text", ""))


def _is_config_error_message(detail: str) -> bool:
    lowered = _compact_text(detail).lower()
    return bool(lowered) and any(token in lowered for token in CONFIG_ERROR_TOKENS)


def _request_json(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None,
    headers: dict[str, str] | None,
    timeout_seconds: float,
    max_retries: int,
    backoff_seconds: float,
    limiter: _RateLimiter,
    sleep: Callable[[float], None],
) -> dict[str, Any]:
    """Perform one JSON GET with sequential rate limiting and bounded retries."""
    attempts = max_retries + 1
    last_error = "unknown error"

    for attempt in range(attempts):
        limiter.wait()
        response: requests.Response | None = None
        try:
            response = session.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout_seconds,
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_error = f"network error: {type(exc).__name__}"
        else:
            status_code = int(response.status_code)
            if status_code >= 400:
                detail = _response_error_detail(response)
                error_message = f"API returned HTTP {status_code}"
                if detail:
                    error_message = f"{error_message}: {detail}"
            else:
                detail = ""
                error_message = ""

            if status_code in CONFIG_STATUSES or _is_config_error_message(detail):
                raise APIConfigError(error_message or f"API rejected configuration (HTTP {status_code})")
            if status_code in TRANSIENT_STATUSES:
                last_error = error_message
            elif status_code >= 400:
                raise APIResponseError(error_message)
            else:
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise APIResponseError("API returned malformed JSON") from exc
                if not isinstance(payload, dict):
                    raise APIResponseError("API returned a non-object JSON value")
                return payload

        if attempt >= max_retries:
            raise APITransientError(last_error)

        retry_delay = _retry_after_seconds(
            getattr(response, "headers", {}) if response is not None else {},
            backoff_seconds,
        )
        if retry_delay > 0:
            sleep(retry_delay)

    raise APITransientError(last_error)


def _to_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, dict)]
    return []


def _named_items(value: Any, key: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for entry in _dict_list(value):
        inner = entry.get(key)
        if isinstance(inner, dict) and inner.get("name"):
            items.append({"name": str(inner["name"]), "mbid": inner.get("id"), "raw": inner})
        elif isinstance(entry, dict) and entry.get("name"):
            items.append({"name": str(entry["name"]), "mbid": entry.get("id"), "raw": entry})
    return items


def _artist_credit(value: Any) -> list[dict[str, Any]]:
    credits: list[dict[str, Any]] = []
    for entry in _dict_list(value):
        artist = entry.get("artist") if isinstance(entry.get("artist"), dict) else {}
        name = entry.get("name") or artist.get("name")
        if not name:
            continue
        credits.append(
            {
                "name": str(name),
                "mbid": artist.get("id"),
                "sort_name": artist.get("sort-name"),
                "joinphrase": entry.get("joinphrase"),
            }
        )
    return credits


def _extract_recording(payload: dict[str, Any]) -> dict[str, Any]:
    artist_credit_value = payload.get("artist-credit")
    credits = _artist_credit(artist_credit_value)
    artist_mbids = list(
        dict.fromkeys(str(item["mbid"]) for item in credits if item.get("mbid"))
    )

    releases: list[dict[str, Any]] = []
    for release in _dict_list(payload.get("releases")):
        release_group = release.get("release-group")
        releases.append(
            {
                "mbid": release.get("id"),
                "title": release.get("title"),
                "date": release.get("date"),
                "country": release.get("country"),
                "status": release.get("status"),
                "release_group_mbid": (
                    release_group.get("id") if isinstance(release_group, dict) else None
                ),
            }
        )

    release_groups: list[dict[str, Any]] = []
    for group in _dict_list(payload.get("release-groups")):
        release_groups.append(
            {
                "mbid": group.get("id"),
                "title": group.get("title"),
                "first_release_date": group.get("first-release-date"),
                "primary_type": group.get("primary-type"),
                "secondary_types": group.get("secondary-types") or [],
            }
        )

    media: list[dict[str, Any]] = []
    for medium in _dict_list(payload.get("media")):
        tracks: list[dict[str, Any]] = []
        for track in _dict_list(medium.get("tracks")):
            recording = track.get("recording") if isinstance(track.get("recording"), dict) else {}
            tracks.append(
                {
                    "mbid": track.get("id"),
                    "number": track.get("number"),
                    "position": track.get("position"),
                    "title": track.get("title") or recording.get("title"),
                    "length_ms": track.get("length"),
                }
            )
        media.append(
            {
                "position": medium.get("position"),
                "format": medium.get("format"),
                "track_count": medium.get("track-count"),
                "tracks": tracks,
            }
        )

    return {
        "mbid": payload.get("id"),
        "title": payload.get("title"),
        "length_ms": payload.get("length"),
        "disambiguation": payload.get("disambiguation"),
        "artist_credit": credits,
        "artists": [item for item in credits if item["mbid"]],
        "artist_mbids": artist_mbids,
        "releases": releases,
        "release_groups": release_groups,
        "media": media,
        "genres": _named_items(payload.get("genres"), "genre"),
        "tags": _named_items(payload.get("tags"), "tag"),
        "url_rels": simplify_url_relations(payload.get("relations")),
        "isrcs": payload.get("isrcs") or [],
        "artist_aliases": {},
    }


def simplify_url_relations(value: Any) -> list[dict[str, str]]:
    """Reduce MusicBrainz relations to unique, non-ended URL relations.

    Accepts either raw MusicBrainz relations (``url`` is an object with a
    ``resource`` field) or already-simplified ``{"type", "url"}`` entries.
    """
    relations: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for relation in _dict_list(value):
        if relation.get("ended"):
            continue
        url_value = relation.get("url")
        if isinstance(url_value, dict):
            if str(relation.get("target-type") or "").lower() != "url":
                continue
            url = str(url_value.get("resource") or "").strip()
        else:
            url = str(url_value or "").strip()
        if not url:
            continue
        relation_type = str(relation.get("type") or "").strip()
        key = (relation_type, url)
        if key in seen:
            continue
        seen.add(key)
        relations.append({"type": relation_type, "url": url})
    return relations


def distinct_mbids(values: Iterable[str | None]) -> list[str]:
    """Deduplicate MBIDs while preserving first-seen order."""
    return list(dict.fromkeys(str(value) for value in values if value))


def distinct_recording_mbids(matches: Iterable[AcoustIDMatch]) -> list[str]:
    """Collect unique recording MBIDs from all AcoustID matches."""
    return distinct_mbids(match.recording_mbid for match in matches)


class AcoustIDClient:
    """Client for AcoustID lookup by Chromaprint fingerprint and duration."""

    def __init__(
        self,
        api_key: str,
        *,
        user_key: str | None = None,
        meta: str = DEFAULT_ACOUSTID_META,
        delay_seconds: float = 0.5,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: _RateLimiter | None = None,
    ) -> None:
        if not api_key or not str(api_key).strip():
            raise APIConfigError("MIGRATION_ACOUSTID_API_KEY is required")
        normalized_meta = normalize_acoustid_meta(meta)
        if not normalized_meta:
            raise APIConfigError("AcoustID meta must not be empty")

        self.api_key = str(api_key).strip()
        self.user_key = str(user_key).strip() if user_key else None
        self.meta = normalized_meta
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.session = session or requests.Session()
        self.sleep = sleep
        self.limiter = limiter or _RateLimiter(delay_seconds, sleep=sleep)

    def lookup(self, fingerprint: str, duration_seconds: int | float) -> AcoustIDLookupResult:
        """Look up all recordings associated with one Chromaprint fingerprint."""
        if not fingerprint or not fingerprint.strip():
            raise ValueError("fingerprint must not be empty")
        try:
            duration = int(round(float(duration_seconds)))
        except (TypeError, ValueError) as exc:
            raise ValueError("duration_seconds must be numeric") from exc
        if duration <= 0:
            raise ValueError("duration_seconds must be positive")

        headers = {
            "Accept": "application/json",
            "Acoustid-App-Key": self.api_key,
        }
        if self.user_key:
            headers["Acoustid-User-Key"] = self.user_key

        params = {
            "format": "json",
            "duration": duration,
            "fingerprint": fingerprint.strip(),
            "meta": self.meta,
        }

        payload = _request_json(
            self.session,
            ACOUSTID_LOOKUP_URL,
            params=params,
            headers=headers,
            timeout_seconds=self.timeout_seconds,
            max_retries=self.max_retries,
            backoff_seconds=self.backoff_seconds,
            limiter=self.limiter,
            sleep=self.sleep,
        )

        status = str(payload.get("status") or "")
        if status.lower() == "error":
            message = _payload_error_message(payload) or "AcoustID returned an error"
            if _is_config_error_message(message):
                raise APIConfigError(f"AcoustID rejected configuration: {message}")
            raise APIResponseError(f"AcoustID error: {message}")
        if status.lower() != "ok":
            raise APIResponseError(f"Unexpected AcoustID status: {status or '<missing>'}")

        results = payload.get("results")
        if results is None:
            results = []
        if not isinstance(results, list):
            raise APIResponseError("AcoustID results must be a list")

        matches: list[AcoustIDMatch] = []
        for result in results:
            if not isinstance(result, dict):
                continue
            acoustid_id = result.get("id")
            score = _to_float_or_none(result.get("score"))
            recordings = result.get("recordings") or []
            if not isinstance(recordings, list):
                continue
            for recording in recordings:
                if not isinstance(recording, dict) or not recording.get("id"):
                    continue
                matches.append(
                    AcoustIDMatch(
                        acoustid_id=str(acoustid_id) if acoustid_id is not None else None,
                        score=score,
                        recording_mbid=str(recording["id"]),
                        recording_raw=recording,
                        result_raw=result,
                    )
                )

        return AcoustIDLookupResult(
            status=status,
            raw_response=payload,
            matches=tuple(matches),
            request={"duration": duration, "meta": self.meta},
        )


class MusicBrainzClient:
    """Client for MusicBrainz recording lookups and artist alias follow-ups."""

    def __init__(
        self,
        user_agent: str,
        contact: str,
        *,
        recording_includes: str = DEFAULT_MUSICBRAINZ_RECORDING_INCLUDES,
        artist_includes: str = DEFAULT_MUSICBRAINZ_ARTIST_INCLUDES,
        delay_seconds: float = 1.0,
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: _RateLimiter | None = None,
        fetch_artist_aliases: bool = True,
    ) -> None:
        if not user_agent or not str(user_agent).strip():
            raise APIConfigError("MIGRATION_MUSICBRAINZ_USER_AGENT is required")
        if not contact or not str(contact).strip():
            raise APIConfigError("MIGRATION_MUSICBRAINZ_CONTACT is required")
        if float(delay_seconds) < 1.0:
            raise APIConfigError("MusicBrainz delay must be at least 1.0 seconds")

        user_agent = str(user_agent).strip()
        contact = str(contact).strip()
        effective_user_agent = user_agent if contact in user_agent else f"{user_agent} ({contact})"
        self.headers = {
            "Accept": "application/json",
            "User-Agent": effective_user_agent,
        }
        self.recording_includes = str(recording_includes).strip()
        self.artist_includes = str(artist_includes).strip()
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.backoff_seconds = float(backoff_seconds)
        self.session = session or requests.Session()
        self.sleep = sleep
        self.limiter = limiter or _RateLimiter(delay_seconds, sleep=sleep)
        self.fetch_artist_aliases = bool(fetch_artist_aliases)

    def _lookup_entity(
        self,
        entity_type: str,
        mbid: str,
        includes: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        url = f"{MUSICBRAINZ_API_ROOT}/{entity_type}/{quote(str(mbid), safe='')}"
        params: dict[str, Any] = {"fmt": "json"}
        if includes:
            params["inc"] = includes
        try:
            payload = _request_json(
                self.session,
                url,
                params=params,
                headers=self.headers,
                timeout_seconds=self.timeout_seconds,
                max_retries=self.max_retries,
                backoff_seconds=self.backoff_seconds,
                limiter=self.limiter,
                sleep=self.sleep,
            )
        except APIConfigError:
            raise
        except APIError as exc:
            return None, f"{type(exc).__name__}: {exc}"
        return payload, None

    def lookup_recordings(self, mbids: Sequence[str] | Iterable[str]) -> MusicBrainzLookupResult:
        """Look up each distinct recording MBID and related artist aliases."""
        unique_mbids = distinct_mbids(mbids)
        pending: list[tuple[str, dict[str, Any], dict[str, Any], str | None]] = []

        for mbid in unique_mbids:
            payload, error = self._lookup_entity("recording", mbid, self.recording_includes)
            if error is not None:
                extracted = {"artist_mbids": [], "artist_aliases": {}}
            else:
                extracted = _extract_recording(payload or {})
            pending.append((mbid, payload or {}, extracted, error))

        artist_mbids: list[str] = []
        for _, _, extracted, error in pending:
            if error is not None:
                continue
            for artist_mbid in extracted.get("artist_mbids") or []:
                if artist_mbid and artist_mbid not in artist_mbids:
                    artist_mbids.append(str(artist_mbid))

        artist_lookups: list[MusicBrainzArtistLookup] = []
        aliases_by_mbid: dict[str, tuple[str, ...]] = {}
        if self.fetch_artist_aliases:
            for artist_mbid in artist_mbids:
                payload, error = self._lookup_entity("artist", artist_mbid, self.artist_includes)
                artist_payload = payload or {}
                aliases = tuple(
                    str(item["name"])
                    for item in _dict_list(artist_payload.get("aliases"))
                    if item.get("name")
                )
                aliases_by_mbid[artist_mbid] = aliases
                artist_lookups.append(
                    MusicBrainzArtistLookup(
                        mbid=artist_mbid,
                        raw_response=artist_payload,
                        name=artist_payload.get("name"),
                        aliases=aliases,
                        url_rels=tuple(
                            simplify_url_relations(artist_payload.get("relations"))
                        ),
                        error=error,
                    )
                )

        recordings: list[MusicBrainzRecordingLookup] = []
        for mbid, payload, extracted, error in pending:
            if error is None:
                extracted["artist_aliases"] = {
                    artist_mbid: list(aliases_by_mbid.get(artist_mbid, ()))
                    for artist_mbid in extracted.get("artist_mbids") or []
                }
            recordings.append(
                MusicBrainzRecordingLookup(
                    mbid=mbid,
                    raw_response=payload,
                    extracted=extracted,
                    error=error,
                )
            )

        return MusicBrainzLookupResult(
            recordings=tuple(recordings),
            artists=tuple(artist_lookups),
        )


__all__ = [
    "APIConfigError",
    "APIError",
    "APIResponseError",
    "APITransientError",
    "AcoustIDClient",
    "MusicBrainzClient",
    "distinct_mbids",
    "distinct_recording_mbids",
    "simplify_url_relations",
]
