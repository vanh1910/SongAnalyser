"""Navidrome library manager helpers.

This module provides a small Subsonic client for interacting with a Navidrome
server and for managing local temporary downloads created during library scans.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

import requests


def _load_environment_from_dotenv() -> None:
    """Load project environment variables from a local .env file when available."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return

    try:
        from dotenv import load_dotenv # type: ignore
    except ImportError:
        with env_path.open("r", encoding="utf-8") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)
    else:
        load_dotenv(env_path, override=False)


_load_environment_from_dotenv()

logger = logging.getLogger(__name__)


class NavidromeConfigError(ValueError):
    """Raised when a required environment configuration is missing."""


class NavidromeAuthenticationError(PermissionError):
    """Raised when Navidrome rejects the supplied credentials."""


class NavidromeAPIError(RuntimeError):
    """Raised when Navidrome returns an unsuccessful Subsonic response."""


class NavidromeNetworkError(ConnectionError):
    """Raised when the HTTP request fails due to network or timeout issues."""


class NavidromeDownloadError(RuntimeError):
    """Raised when a track download fails or is interrupted."""


class NavidromeClient:
    """Small Subsonic client for accessing a Navidrome music library."""

    API_VERSION = "1.16.1"
    CLIENT_ID = "songanalyser"
    REQUEST_TIMEOUT = 15

    def __init__(self) -> None:
        _load_environment_from_dotenv()
        self.base_url = self._get_required_env("NAVIDROME_URL").rstrip("/")
        self.username = self._get_required_env("NAVIDROME_USERNAME")
        self.password = self._get_required_env("NAVIDROME_PASSWORD")
        self.session = requests.Session()
        self.temp_dir = self._resolve_temp_dir()

    @staticmethod
    def _get_required_env(name: str) -> str:
        value = os.getenv(name)
        if value is None or not value.strip():
            raise NavidromeConfigError(f"Missing environment variable: {name}")
        return value.strip()

    @staticmethod
    def _sanitize_url_for_log(url: str | None) -> str:
        if not url:
            return "<unknown-url>"
        parsed = url.split("?", 1)
        return parsed[0]

    def _build_url(self, endpoint: str) -> str:
        return f"{self.base_url}/rest/{endpoint.lstrip('/')}"

    def _request(
        self,
        endpoint: str,
        params: dict[str, Any] | None = None,
        *,
        stream: bool = False,
        expect_json: bool = True,
    ) -> requests.Response:
        query = {
            "u": self.username,
            "p": self.password,
            "c": self.CLIENT_ID,
            "v": self.API_VERSION,
            "f": "json",
        }
        if params:
            query.update(params)

        try:
            response = self.session.get(
                self._build_url(endpoint),
                params=query,
                timeout=self.REQUEST_TIMEOUT,
                stream=stream,
            )
        except requests.exceptions.Timeout as exc:
            raise NavidromeNetworkError("Navidrome request timed out.") from exc
        except requests.exceptions.RequestException as exc:
            raise NavidromeNetworkError(
                "Network error while contacting Navidrome."
            ) from exc

        if response.status_code == 401:
            raise NavidromeAuthenticationError("Invalid Navidrome credentials.")

        if response.status_code >= 400:
            raise NavidromeAPIError(
                f"Navidrome API returned HTTP status {response.status_code}."
            )

        if not expect_json:
            return response

        try:
            payload = response.json()
        except ValueError as exc:
            raise NavidromeAPIError(
                "Malformed JSON response received from Navidrome."
            ) from exc

        subsonic = payload.get("subsonic-response")
        if not isinstance(subsonic, dict):
            raise NavidromeAPIError("Malformed Subsonic response payload.")

        status = subsonic.get("status")
        if status != "ok":
            error = subsonic.get("error") if isinstance(subsonic.get("error"), dict) else {}
            error_code = error.get("code")
            error_message = error.get("message") or "The Navidrome API request failed."
            if error_code in {40, 41, 50}:
                raise NavidromeAuthenticationError("Invalid Navidrome credentials.")
            raise NavidromeAPIError(error_message)

        return response

    @staticmethod
    def _normalize_single_or_list(value: Any) -> list[dict[str, Any]]:
        if value is None:
            return []
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]
        if isinstance(value, dict):
            return [value]
        return []

    @staticmethod
    def _as_int(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return int(value)
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _as_float(value: Any) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return float(value)
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _as_str(value: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            return value
        return str(value)

    def _resolve_temp_dir(self) -> Path:
        project_root = Path(__file__).resolve().parent.parent
        temp_dir = project_root / "temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        return temp_dir.resolve()

    @staticmethod
    def _sanitize_filename(value: str) -> str:
        text = re.sub(r"[^A-Za-z0-9._ -]", "_", value or "track")
        text = text.strip().strip(".")
        return text or "track"

    @staticmethod
    def _safe_extension(value: str | None) -> str:
        if not value:
            return ".tmp"
        cleaned = value.strip().lower().lstrip(".")
        if not cleaned:
            return ".tmp"
        if re.fullmatch(r"[A-Za-z0-9]+", cleaned):
            return f".{cleaned}"
        return ".tmp"

    def test_connection(self) -> bool:
        """Check that Navidrome is reachable and credentials are valid."""
        try:
            response = self._request("ping")
        except (NavidromeConfigError, NavidromeAuthenticationError, NavidromeAPIError, NavidromeNetworkError):
            raise

        if response.status_code != 200:
            raise NavidromeAPIError("Connection test failed: unexpected HTTP response.")
        return True

    def get_all_albums(self) -> list[dict[str, Any]]:
        """Return all albums available in the Navidrome library."""
        offset = 0
        size = 200
        albums: list[dict[str, Any]] = []
        album_types = ("alphabetical", "newest")
        last_error: Exception | None = None

        for album_type in album_types:
            offset = 0
            albums = []
            while True:
                try:
                    response = self._request(
                        "getAlbumList2",
                        params={"type": album_type, "size": size, "offset": offset},
                    )
                except NavidromeAPIError as exc:
                    last_error = exc
                    if "not implemented" in str(exc).lower():
                        logger.warning(
                            "Album list type '%s' is not implemented by Navidrome; trying fallback.",
                            album_type,
                        )
                        break
                    raise

                payload = response.json()
                subsonic = payload.get("subsonic-response") or {}
                album_section = subsonic.get("albumList2") or {}
                album_items = self._normalize_single_or_list(album_section.get("album"))

                if not album_items:
                    return albums

                for album in album_items:
                    albums.append(
                        {
                            "id": self._as_str(album.get("id")) or "",
                            "name": self._as_str(album.get("name")) or "",
                            "artist": self._as_str(album.get("artist")) or "",
                            "artist_id": self._as_str(album.get("artistId")) or self._as_str(album.get("artist_id")) or None,
                            "year": self._as_int(album.get("year")),
                            "song_count": self._as_int(album.get("songCount")) or self._as_int(album.get("song_count")),
                        }
                    )

                if len(album_items) < size:
                    return albums
                offset += len(album_items)

        if last_error is not None:
            raise last_error
        return albums

    def get_album_tracks(self, album_id: str) -> list[dict[str, Any]]:
        """Return all tracks for a given album ID."""
        if not album_id:
            raise ValueError("album_id must not be empty")

        response = self._request("getAlbum", params={"id": album_id})
        payload = response.json()
        subsonic = payload.get("subsonic-response") or {}
        album_data = subsonic.get("album") or {}
        track_items = self._normalize_single_or_list(album_data.get("song"))

        tracks: list[dict[str, Any]] = []
        for track in track_items:
            tracks.append(
                {
                    "id": self._as_str(track.get("id")) or "",
                    "title": self._as_str(track.get("title")) or "",
                    "artist": self._as_str(track.get("artist")) or None,
                    "artist_id": self._as_str(track.get("artistId")) or self._as_str(track.get("artist_id")) or None,
                    "album_id": album_id,
                    "album": self._as_str(track.get("album")) or self._as_str(album_data.get("name")) or None,
                    "duration": self._as_float(track.get("duration")),
                    "year": self._as_int(track.get("year")) or self._as_int(album_data.get("year")),
                    "suffix": self._as_str(track.get("suffix")) or None,
                    "path": self._as_str(track.get("path")) or None,
                }
            )

        return tracks

    def download_track(self, track: dict[str, Any], temp_dir: str | Path | None = None) -> str:
        """Download a single track to a temporary directory and return the saved path."""
        track_id = self._as_str(track.get("id")) or ""
        if not track_id:
            raise NavidromeDownloadError("Track is missing an id and cannot be downloaded.")

        suffix = self._as_str(track.get("suffix")) or ""
        if not suffix:
            path_value = self._as_str(track.get("path")) or ""
            if path_value:
                suffix = Path(path_value).suffix
        extension = self._safe_extension(suffix)

        base_dir = Path(temp_dir) if temp_dir is not None else self.temp_dir
        target_dir = Path(base_dir).expanduser().resolve(strict=False)
        target_dir.mkdir(parents=True, exist_ok=True)

        safe_track_name = self._sanitize_filename(
            self._as_str(track.get("title")) or self._as_str(track.get("name")) or f"track-{track_id}"
        )
        final_path = target_dir / f"{safe_track_name}_{track_id}{extension}"
        temp_path = target_dir / f"{safe_track_name}_{track_id}.download" 

        try:
            response = self._request(
                "stream",
                params={"id": track_id},
                stream=True,
                expect_json=False,
            )

            content_length = response.headers.get("Content-Length")
            if response.status_code == 200 and content_length is not None:
                pass

            with temp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        handle.write(chunk)

            if temp_path.exists():
                temp_path.replace(final_path)
            return str(final_path.resolve())
        except Exception as exc:  # pragma: no cover - re-raised below for clarity.
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    logger.warning("Failed to remove partial download: %s", temp_path)
            if final_path.exists():
                try:
                    final_path.unlink()
                except OSError:
                    logger.warning("Failed to remove incomplete final download: %s", final_path)
            if isinstance(exc, (NavidromeAuthenticationError, NavidromeAPIError, NavidromeNetworkError)):
                raise
            raise NavidromeDownloadError(f"Failed to download track {track_id}.") from exc

    def cleanup_temp_file(self, file_path: str | Path | None) -> bool:
        """Delete a file inside the configured temporary directory if it exists."""
        if not file_path:
            return False

        candidate = Path(file_path).expanduser().resolve(strict=False)
        temp_root = self.temp_dir.resolve()

        try:
            candidate.relative_to(temp_root)
        except ValueError:
            logger.warning("Refusing to delete file outside the temp directory: %s", file_path)
            return False

        if candidate.exists() and candidate.is_file():
            candidate.unlink()
            return True

        return False

    def close(self) -> None:
        """Close the underlying requests session."""
        self.session.close()


__all__ = [
    "NavidromeClient",
    "NavidromeConfigError",
    "NavidromeAuthenticationError",
    "NavidromeAPIError",
    "NavidromeNetworkError",
    "NavidromeDownloadError",
]
