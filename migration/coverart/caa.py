"""Minimal Cover Art Archive client.

Only the release-level JSON endpoint is used. An empty or missing ``images``
array means the release has no cover art; transient rate-limit/server errors
are retried with bounded backoff.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import requests

from .transform import build_caa_release_url


CAA_RELEASE_ROOT = "https://coverartarchive.org/release"
TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
NO_COVER_STATUSES = frozenset({400, 404})


class CAAError(RuntimeError):
    """Raised for an unexpected or malformed Cover Art Archive response."""


class CAATransientError(CAAError):
    """Raised when retries are exhausted for a transient CAA failure."""


@dataclass(frozen=True)
class CAALookupResult:
    """A verified CAA release payload with at least one image."""

    release_mbid: str
    caa_release_url: str
    release_url: str | None
    images: tuple[dict[str, Any], ...]


class RateLimiter:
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


def fetch_cover(
    session: requests.Session,
    release_mbid: str,
    *,
    user_agent: str,
    timeout_seconds: float = 20.0,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
    limiter: RateLimiter | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> CAALookupResult | None:
    """Return CAA images for one release, or ``None`` when it has no cover.

    ``400``/``404`` are treated as "no cover". ``429``/``5xx``/network errors
    are retried. Any other non-2xx response or malformed JSON raises
    :class:`CAAError`.
    """
    mbid = str(release_mbid).strip().lower()
    if not mbid:
        raise CAAError("release_mbid must not be empty")

    url = f"{CAA_RELEASE_ROOT}/{mbid}"
    headers = {
        "Accept": "application/json",
        "User-Agent": user_agent,
    }
    attempts = max(0, int(max_retries)) + 1
    last_error = "unknown error"
    limiter = limiter or RateLimiter(0.0)

    for attempt in range(attempts):
        limiter.wait()
        response: requests.Response | None = None
        try:
            response = session.get(
                url,
                headers=headers,
                timeout=float(timeout_seconds),
                allow_redirects=True,
            )
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_error = f"network error: {type(exc).__name__}"
        else:
            status_code = int(response.status_code)
            if status_code in NO_COVER_STATUSES:
                return None
            if status_code in TRANSIENT_STATUSES:
                last_error = f"CAA returned HTTP {status_code}"
            elif status_code >= 400:
                raise CAAError(f"CAA returned HTTP {status_code} for {mbid}")
            else:
                payload = _parse_payload(response, mbid)
                images = tuple(
                    image
                    for image in payload.get("images") or []
                    if isinstance(image, dict)
                )
                if not images:
                    return None
                return CAALookupResult(
                    release_mbid=mbid,
                    caa_release_url=build_caa_release_url(mbid),
                    release_url=_text(payload.get("release")),
                    images=images,
                )

        if attempt >= attempts - 1:
            break
        delay = _retry_after_seconds(
            getattr(response, "headers", {}) if response is not None else {},
            backoff_seconds,
        )
        if delay > 0:
            sleep(delay)

    raise CAATransientError(f"Cover Art Archive request failed for {mbid}: {last_error}")


def _parse_payload(response: requests.Response, mbid: str) -> dict[str, Any]:
    try:
        payload = response.json()
    except ValueError as exc:
        raise CAAError(f"CAA returned malformed JSON for {mbid}") from exc
    if not isinstance(payload, dict):
        raise CAAError(f"CAA returned a non-object JSON value for {mbid}")
    return payload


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


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


__all__ = [
    "CAAError",
    "CAALookupResult",
    "CAATransientError",
    "RateLimiter",
    "fetch_cover",
]
