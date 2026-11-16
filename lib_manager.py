"""Navidrome library manager helpers.

This module provides a small Subsonic client for interacting with a Navidrome
server and for managing local temporary downloads created during library scans.
"""

from __future__ import annotations

import logging
import os
import re
import wave
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests


_PROJECT_ROOT = Path(__file__).resolve().parent

# Servers may ignore a requested transcode format and return their configured
# default. Map the delivered content type to a truthful file extension so the
# pipeline can decide whether ffmpeg normalization is required.
_CONTENT_TYPE_EXTENSIONS = {
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-wav": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/ogg": ".ogg",
    "application/ogg": ".ogg",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/aac": ".aac",
}
_WAV_CONTENT_TYPES = {"audio/wav", "audio/wave", "audio/x-wav"}


def _looks_like_wav(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            header = handle.read(12)
    except OSError:
        return False
    return len(header) == 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"


def _load_environment_from_dotenv() -> None:
    """Load project environment variables from a local .env file when available."""
    env_path = _PROJECT_ROOT / ".env"
    if not env_path.exists():
        return

    try:
        from dotenv import load_dotenv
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
        override = os.getenv("SONGANALYSER_TEMP_DIR")
        temp_dir = Path(override).expanduser() if override else _PROJECT_ROOT / "temp"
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

    @staticmethod
    def _extract_subsonic_error(payload_text: str) -> str | None:
        text = (payload_text or "").strip()
        if not text:
            return None

        try:
            root = ET.fromstring(text)
        except ET.ParseError:
            return None

        for element in root.iter():
            if element.tag.lower().endswith("error"):
                code = element.attrib.get("code")
                message = element.attrib.get("message")
                if message:
                    if code:
                        return f"[{code}] {message}"
                    return message
        return None

    def _raise_if_binary_error_payload(
        self,
        response: requests.Response,
        *,
        track_id: str,
        endpoint: str,
    ) -> None:
        content_type = (response.headers.get("Content-Type") or "").lower()
        if not any(token in content_type for token in ("xml", "json", "text")):
            return

        body = response.content
        body_text = body.decode("utf-8", errors="replace") if body else ""
        subsonic_error = self._extract_subsonic_error(body_text)
        if subsonic_error:
            raise NavidromeDownloadError(
                f"Navidrome returned an error payload while downloading track {track_id} via {endpoint}: {subsonic_error}"
            )

        preview = body_text.strip().replace("\n", " ")[:200]
        raise NavidromeDownloadError(
            f"Navidrome returned non-audio payload while downloading track {track_id} via {endpoint}. "
            f"content_type={content_type or '<missing>'} preview={preview or '<empty>'}"
        )

    @staticmethod
    def _validate_wav_file(file_path: Path) -> None:
        try:
            with wave.open(str(file_path), "rb") as wav_file:
                channels = wav_file.getnchannels()
                sample_rate = wav_file.getframerate()
                frames = wav_file.getnframes()
        except wave.Error as exc:
            raise NavidromeDownloadError("Downloaded WAV file is invalid or corrupted.") from exc

        if channels <= 0 or sample_rate <= 0 or frames <= 0:
            raise NavidromeDownloadError("Downloaded WAV file has invalid audio metadata.")

    def inspect_audio_file(self, file_path: str | Path) -> dict[str, Any]:
        candidate = Path(file_path).expanduser().resolve(strict=False)
        info: dict[str, Any] = {
            "path": str(candidate),
            "exists": candidate.exists(),
            "suffix": candidate.suffix.lower(),
        }

        if not candidate.exists() or not candidate.is_file():
            return info

        info["size_bytes"] = candidate.stat().st_size

        if candidate.suffix.lower() == ".wav":
            try:
                with wave.open(str(candidate), "rb") as wav_file:
                    channels = wav_file.getnchannels()
                    sample_rate = wav_file.getframerate()
                    frames = wav_file.getnframes()
                    duration_seconds = frames / sample_rate if sample_rate > 0 else None
            except wave.Error:
                info["valid"] = False
                info["format"] = "wav"
                return info

            info.update(
                {
                    "valid": True,
                    "format": "wav",
                    "channels": channels,
                    "sample_rate": sample_rate,
                    "frames": frames,
                    "duration_seconds": duration_seconds,
                }
            )
            return info

        info["valid"] = info["size_bytes"] > 0
        return info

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

    def download_track(
        self,
        track: dict[str, Any],
        temp_dir: str | Path | None = None,
        *,
        format: str | None = None,
        max_bitrate: int | None = None,
        use_download_endpoint: bool = False,
        chunk_size: int = 8192,
    ) -> str:
        """Download a single track to a temporary directory and return the saved path.

        Args:
            track: Track dictionary containing at least an ``id`` key.
            temp_dir: Optional destination directory. Defaults to configured temp dir.
            format: Optional server-side target format (for example ``wav``).
            max_bitrate: Optional Subsonic ``maxBitRate`` in kbps.
            use_download_endpoint: Use ``download`` endpoint instead of ``stream``.
            chunk_size: Streaming chunk size in bytes.
        """
        track_id = self._as_str(track.get("id")) or ""
        if not track_id:
            raise NavidromeDownloadError("Track is missing an id and cannot be downloaded.")

        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if max_bitrate is not None and max_bitrate < 0:
            raise ValueError("max_bitrate must be >= 0")

        requested_format = self._as_str(format)
        endpoint = "download" if use_download_endpoint else "stream"
        query_params: dict[str, Any] = {"id": track_id}
        if requested_format:
            query_params["format"] = requested_format
        if max_bitrate is not None:
            query_params["maxBitRate"] = int(max_bitrate)

        suffix = self._as_str(track.get("suffix")) or ""
        if not suffix:
            path_value = self._as_str(track.get("path")) or ""
            if path_value:
                suffix = Path(path_value).suffix
        extension = self._safe_extension(requested_format if requested_format else suffix)

        base_dir = Path(temp_dir) if temp_dir is not None else self.temp_dir
        target_dir = Path(base_dir).expanduser().resolve(strict=False)
        target_dir.mkdir(parents=True, exist_ok=True)

        safe_track_name = self._sanitize_filename(
            self._as_str(track.get("title")) or self._as_str(track.get("name")) or f"track-{track_id}"
        )
        final_path: Path | None = None
        temp_path = target_dir / f"{safe_track_name}_{track_id}.download"

        response: requests.Response | None = None

        try:
            response = self._request(
                endpoint,
                params=query_params,
                stream=True,
                expect_json=False,
            )
            self._raise_if_binary_error_payload(response, track_id=track_id, endpoint=endpoint)

            expected_bytes: int | None = None
            content_length = response.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                expected_bytes = int(content_length)

            bytes_written = 0

            with temp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        handle.write(chunk)
                        bytes_written += len(chunk)

            if bytes_written <= 0 or not temp_path.exists() or temp_path.stat().st_size <= 0:
                raise NavidromeDownloadError(f"Downloaded file for track {track_id} is empty.")

            if expected_bytes is not None and bytes_written < expected_bytes:
                raise NavidromeDownloadError(
                    f"Download for track {track_id} appears incomplete ({bytes_written}/{expected_bytes} bytes)."
                )

            delivered_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if requested_format:
                delivered_extension = _CONTENT_TYPE_EXTENSIONS.get(delivered_type)
                if delivered_extension is not None:
                    extension = delivered_extension

            if requested_format and requested_format.strip().lower().lstrip(".") == "wav":
                if delivered_type in _WAV_CONTENT_TYPES or _looks_like_wav(temp_path):
                    self._validate_wav_file(temp_path)
                else:
                    logger.warning(
                        "Server did not return WAV for track %s (Content-Type: %s); "
                        "using delivered %s for downstream normalization.",
                        track_id,
                        delivered_type or "unknown",
                        extension,
                    )

            final_path = target_dir / f"{safe_track_name}_{track_id}{extension}"
            if temp_path.exists():
                temp_path.replace(final_path)
            return str(final_path.resolve())
        except Exception as exc:  # pragma: no cover - re-raised below for clarity.
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    logger.warning("Failed to remove partial download: %s", temp_path)
            if final_path is not None and final_path.exists():
                try:
                    final_path.unlink()
                except OSError:
                    logger.warning("Failed to remove incomplete final download: %s", final_path)
            if isinstance(exc, (NavidromeAuthenticationError, NavidromeAPIError, NavidromeNetworkError, NavidromeDownloadError)):
                raise
            raise NavidromeDownloadError(f"Failed to download track {track_id}.") from exc
        finally:
            if response is not None:
                response.close()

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
