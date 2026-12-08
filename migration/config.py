"""Environment-only configuration for the migration identification PoC.

This module deliberately does not use the main application config loader. It
follows the same convention (environment variables, project-root-relative
paths) while keeping the PoC isolated from the processing pipeline.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_DB_PATH = PROJECT_ROOT / "temp" / "songanalyser.db"
DEFAULT_TEMP_DIR = PROJECT_ROOT / "temp"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "migration" / "output"

DEFAULT_EMBEDDING_MODEL_NAME = "discogs-effnet-bs64"
DEFAULT_EMBEDDING_MODEL_VERSION = "1"
DEFAULT_EMBEDDING_DIM = 1280

DEFAULT_MAX_TRACKS_PER_RUN = 0
DEFAULT_TEST_MAX_TRACKS = 5
DEFAULT_CHECKPOINT_MAX_RETRIES = 3
DEFAULT_CHECKPOINT_RETRY_DELAY_SECONDS = 60
DEFAULT_CHECKPOINT_STALE_SECONDS = 1800

DEFAULT_ACOUSTID_META = "recordings releases releasegroups isrcs"
DEFAULT_MUSICBRAINZ_RECORDING_INCLUDES = (
    "artist-credits+isrcs+releases+release-groups+media+genres+tags+url-rels"
)
DEFAULT_MUSICBRAINZ_ARTIST_INCLUDES = "aliases+url-rels"


class MigrationConfigError(ValueError):
    """Raised when PoC configuration is missing or invalid."""


def load_env(env_path: str | Path | None = None) -> None:
    """Load the project .env file without overriding real environment values."""
    path = Path(env_path) if env_path is not None else PROJECT_ROOT / ".env"
    if not path.is_file():
        return

    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    else:
        load_dotenv(path, override=False)


def project_path(value: str | Path, base: Path = PROJECT_ROOT) -> Path:
    """Resolve absolute paths as-is and relative paths against the project root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def normalize_acoustid_meta(value: str) -> str:
    """Normalize AcoustID meta values to the space-separated wire form.

    AcoustID treats ``+`` as a separator, but ``requests`` encodes a literal
    ``+`` as ``%2B`` in query parameters. Accepting both forms in config avoids
    silently losing recording/release data.
    """
    return " ".join(str(value).replace("+", " ").split())


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_int(name: str, default: int, *, minimum: int | None = None) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise MigrationConfigError(f"{name} must be an integer, got {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise MigrationConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


def _get_float(name: str, default: float, *, minimum: float | None = None) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise MigrationConfigError(f"{name} must be a number, got {raw!r}") from exc
    if minimum is not None and value < minimum:
        raise MigrationConfigError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class PoCConfig:
    source_db_path: Path
    temp_dir: Path
    output_dir: Path
    fpcalc_binary: str

    acoustid_api_key: str
    acoustid_user_key: str | None
    acoustid_meta: str
    acoustid_delay_seconds: float
    acoustid_timeout_seconds: float
    acoustid_max_retries: int
    acoustid_retry_backoff_seconds: float

    musicbrainz_user_agent: str
    musicbrainz_contact: str
    musicbrainz_delay_seconds: float
    musicbrainz_recording_includes: str
    musicbrainz_artist_includes: str
    request_timeout_seconds: float
    fingerprint_timeout_seconds: float
    max_retries: int
    retry_backoff_seconds: float

    download_format: str | None
    download_max_bitrate: int | None
    use_download_endpoint: bool
    log_level: str

    database_url: str | None = None
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME
    embedding_model_version: str = DEFAULT_EMBEDDING_MODEL_VERSION
    embedding_dim: int = DEFAULT_EMBEDDING_DIM
    checkpoint_path: Path | None = None
    max_tracks_per_run: int = DEFAULT_MAX_TRACKS_PER_RUN
    test_max_tracks: int = DEFAULT_TEST_MAX_TRACKS
    checkpoint_max_retries: int = DEFAULT_CHECKPOINT_MAX_RETRIES
    checkpoint_retry_delay_seconds: int = DEFAULT_CHECKPOINT_RETRY_DELAY_SECONDS
    checkpoint_stale_seconds: int = DEFAULT_CHECKPOINT_STALE_SECONDS

    def validate_database_config(self) -> None:
        """Validate PostgreSQL settings for commands that use the target DB."""
        if not self.database_url:
            raise MigrationConfigError(
                "MIGRATION_DATABASE_URL is required for PostgreSQL commands"
            )
        parsed = urlsplit(self.database_url)
        if parsed.scheme not in {"postgres", "postgresql"}:
            raise MigrationConfigError(
                "MIGRATION_DATABASE_URL must use a postgres:// or postgresql:// URL"
            )

    def validate_api_config(self) -> None:
        """Validate settings needed for live AcoustID/MusicBrainz calls."""
        missing: list[str] = []
        if not self.acoustid_api_key.strip():
            missing.append("MIGRATION_ACOUSTID_API_KEY")
        if not self.musicbrainz_user_agent.strip():
            missing.append("MIGRATION_MUSICBRAINZ_USER_AGENT")
        if not self.musicbrainz_contact.strip():
            missing.append("MIGRATION_MUSICBRAINZ_CONTACT")
        if missing:
            raise MigrationConfigError("Missing required environment variables: " + ", ".join(missing))
        if self.musicbrainz_delay_seconds < 1.0:
            raise MigrationConfigError(
                "MIGRATION_MUSICBRAINZ_DELAY_SECONDS must be at least 1.0 "
                "to respect MusicBrainz rate limits"
            )


def load_config() -> PoCConfig:
    """Build config from environment variables, loading .env first."""
    load_env()

    source_db_raw = os.getenv("MIGRATION_SOURCE_DB_PATH") or os.getenv(
        "SONGANALYSER_DB_PATH", str(DEFAULT_SOURCE_DB_PATH)
    )
    temp_dir_raw = os.getenv("MIGRATION_TEMP_DIR") or os.getenv(
        "SONGANALYSER_TEMP_DIR", str(DEFAULT_TEMP_DIR)
    )
    temp_dir = project_path(temp_dir_raw)
    checkpoint_raw = os.getenv("MIGRATION_CHECKPOINT_PATH")
    checkpoint_path = (
        project_path(checkpoint_raw)
        if checkpoint_raw
        else temp_dir / "migration_checkpoint.sqlite3"
    )

    download_bitrate_raw = os.getenv("MIGRATION_DOWNLOAD_MAX_BITRATE") or os.getenv(
        "SONGANALYSER_DOWNLOAD_MAX_BITRATE"
    )
    if download_bitrate_raw:
        try:
            download_max_bitrate = int(download_bitrate_raw)
        except ValueError as exc:
            raise MigrationConfigError(
                f"download max bitrate must be an integer, got {download_bitrate_raw!r}"
            ) from exc
        if download_max_bitrate < 0:
            raise MigrationConfigError("download max bitrate must be >= 0")
    else:
        download_max_bitrate = None

    timeout = _get_float("MIGRATION_REQUEST_TIMEOUT_SECONDS", 15.0, minimum=0.1)
    fingerprint_timeout = _get_float(
        "MIGRATION_FINGERPRINT_TIMEOUT_SECONDS", 120.0, minimum=0.1
    )
    max_retries = _get_int("MIGRATION_MAX_RETRIES", 3, minimum=0)
    backoff = _get_float("MIGRATION_RETRY_BACKOFF_SECONDS", 1.0, minimum=0.0)

    return PoCConfig(
        source_db_path=project_path(source_db_raw),
        temp_dir=temp_dir,
        output_dir=project_path(
            os.getenv("MIGRATION_OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR))
        ),
        fpcalc_binary=os.getenv("MIGRATION_FPCALC_BINARY", "fpcalc"),
        acoustid_api_key=os.getenv("MIGRATION_ACOUSTID_API_KEY", "").strip(),
        acoustid_user_key=os.getenv("MIGRATION_ACOUSTID_USER_KEY", "").strip() or None,
        acoustid_meta=normalize_acoustid_meta(
            os.getenv("MIGRATION_ACOUSTID_META", DEFAULT_ACOUSTID_META)
        ),
        acoustid_delay_seconds=_get_float(
            "MIGRATION_ACOUSTID_DELAY_SECONDS", 0.5, minimum=0.0
        ),
        acoustid_timeout_seconds=_get_float(
            "MIGRATION_ACOUSTID_TIMEOUT_SECONDS", timeout, minimum=0.1
        ),
        acoustid_max_retries=_get_int(
            "MIGRATION_ACOUSTID_MAX_RETRIES", max_retries, minimum=0
        ),
        acoustid_retry_backoff_seconds=_get_float(
            "MIGRATION_ACOUSTID_RETRY_BACKOFF_SECONDS", backoff, minimum=0.0
        ),
        musicbrainz_user_agent=os.getenv("MIGRATION_MUSICBRAINZ_USER_AGENT", "").strip(),
        musicbrainz_contact=os.getenv("MIGRATION_MUSICBRAINZ_CONTACT", "").strip(),
        musicbrainz_delay_seconds=_get_float(
            "MIGRATION_MUSICBRAINZ_DELAY_SECONDS", 1.0, minimum=0.0
        ),
        musicbrainz_recording_includes=os.getenv(
            "MIGRATION_MUSICBRAINZ_RECORDING_INCLUDES",
            DEFAULT_MUSICBRAINZ_RECORDING_INCLUDES,
        ).strip(),
        musicbrainz_artist_includes=os.getenv(
            "MIGRATION_MUSICBRAINZ_ARTIST_INCLUDES",
            DEFAULT_MUSICBRAINZ_ARTIST_INCLUDES,
        ).strip(),
        request_timeout_seconds=timeout,
        fingerprint_timeout_seconds=fingerprint_timeout,
        max_retries=max_retries,
        retry_backoff_seconds=backoff,
        download_format=os.getenv("MIGRATION_DOWNLOAD_FORMAT")
        or os.getenv("SONGANALYSER_DOWNLOAD_FORMAT", "wav"),
        download_max_bitrate=download_max_bitrate,
        use_download_endpoint=_as_bool(
            os.getenv("MIGRATION_USE_DOWNLOAD_ENDPOINT")
            or os.getenv("SONGANALYSER_USE_DOWNLOAD_ENDPOINT"),
            False,
        ),
        log_level=os.getenv("MIGRATION_LOG_LEVEL", "INFO").upper(),
        database_url=os.getenv("MIGRATION_DATABASE_URL", "").strip() or None,
        embedding_model_name=(
            os.getenv("MIGRATION_EMBED_MODEL_NAME", "").strip()
            or DEFAULT_EMBEDDING_MODEL_NAME
        ),
        embedding_model_version=(
            os.getenv("MIGRATION_EMBED_MODEL_VERSION", "").strip()
            or DEFAULT_EMBEDDING_MODEL_VERSION
        ),
        embedding_dim=_get_int(
            "MIGRATION_EMBED_DIM", DEFAULT_EMBEDDING_DIM, minimum=1
        ),
        checkpoint_path=checkpoint_path,
        max_tracks_per_run=_get_int(
            "MIGRATION_MAX_TRACKS_PER_RUN", DEFAULT_MAX_TRACKS_PER_RUN, minimum=0
        ),
        test_max_tracks=_get_int(
            "MIGRATION_TEST_MAX_TRACKS", DEFAULT_TEST_MAX_TRACKS, minimum=1
        ),
        checkpoint_max_retries=_get_int(
            "MIGRATION_CHECKPOINT_MAX_RETRIES",
            DEFAULT_CHECKPOINT_MAX_RETRIES,
            minimum=0,
        ),
        checkpoint_retry_delay_seconds=_get_int(
            "MIGRATION_CHECKPOINT_RETRY_DELAY_SECONDS",
            DEFAULT_CHECKPOINT_RETRY_DELAY_SECONDS,
            minimum=0,
        ),
        checkpoint_stale_seconds=_get_int(
            "MIGRATION_CHECKPOINT_STALE_SECONDS",
            DEFAULT_CHECKPOINT_STALE_SECONDS,
            minimum=1,
        ),
    )


__all__ = [
    "DEFAULT_CHECKPOINT_MAX_RETRIES",
    "DEFAULT_CHECKPOINT_RETRY_DELAY_SECONDS",
    "DEFAULT_CHECKPOINT_STALE_SECONDS",
    "DEFAULT_EMBEDDING_DIM",
    "DEFAULT_EMBEDDING_MODEL_NAME",
    "DEFAULT_EMBEDDING_MODEL_VERSION",
    "DEFAULT_MAX_TRACKS_PER_RUN",
    "DEFAULT_TEST_MAX_TRACKS",
    "MigrationConfigError",
    "PoCConfig",
    "load_config",
    "load_env",
    "normalize_acoustid_meta",
    "project_path",
]
