"""Environment-only configuration for the cover-art migration.

Only the settings needed by the cover-art pipeline are read here. Relative
paths and ``.env`` loading reuse the helpers from :mod:`migration.config` so
the pipeline behaves like the other migration commands.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ..config import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_TEMP_DIR,
    MigrationConfigError,
    load_env,
    project_path,
)


DEFAULT_CAA_DELAY_SECONDS = 1.0
DEFAULT_CAA_TIMEOUT_SECONDS = 20.0
DEFAULT_CAA_MAX_RETRIES = 3
DEFAULT_CAA_RETRY_BACKOFF_SECONDS = 1.0
DEFAULT_COVERART_USER_AGENT = "SongAnalyserCoverArt/0.1"


@dataclass(frozen=True)
class CoverArtConfig:
    """Settings shared by the cover-art migration commands."""

    database_url: str | None
    output_dir: Path = DEFAULT_OUTPUT_DIR
    checkpoint_path: Path = DEFAULT_TEMP_DIR / "coverart_checkpoint.sqlite3"
    caa_delay_seconds: float = DEFAULT_CAA_DELAY_SECONDS
    caa_timeout_seconds: float = DEFAULT_CAA_TIMEOUT_SECONDS
    caa_max_retries: int = DEFAULT_CAA_MAX_RETRIES
    caa_retry_backoff_seconds: float = DEFAULT_CAA_RETRY_BACKOFF_SECONDS
    musicbrainz_user_agent: str = ""
    musicbrainz_contact: str = ""
    musicbrainz_delay_seconds: float = 1.0
    request_timeout_seconds: float = 15.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    log_level: str = "INFO"

    def validate_database_config(self) -> None:
        """Validate PostgreSQL settings for commands that use the target DB."""
        if not self.database_url:
            raise MigrationConfigError(
                "MIGRATION_DATABASE_URL or --database-url is required for "
                "cover-art migration commands"
            )
        parsed = urlsplit(self.database_url)
        if parsed.scheme not in {"postgres", "postgresql"}:
            raise MigrationConfigError(
                "MIGRATION_DATABASE_URL must use a postgres:// or postgresql:// URL"
            )

    def validate_musicbrainz_config(self) -> None:
        """Validate the MusicBrainz fallback configuration."""
        if not self.musicbrainz_user_agent.strip():
            raise MigrationConfigError(
                "MIGRATION_MUSICBRAINZ_USER_AGENT is required when a "
                "cover-art release must be looked up from MusicBrainz"
            )
        if not self.musicbrainz_contact.strip():
            raise MigrationConfigError(
                "MIGRATION_MUSICBRAINZ_CONTACT is required when a "
                "cover-art release must be looked up from MusicBrainz"
            )
        if self.musicbrainz_delay_seconds < 1.0:
            raise MigrationConfigError(
                "MIGRATION_MUSICBRAINZ_DELAY_SECONDS must be at least 1.0"
            )

    def caa_user_agent(self) -> str:
        """Return the User-Agent sent to the Cover Art Archive."""
        user_agent = self.musicbrainz_user_agent.strip() or DEFAULT_COVERART_USER_AGENT
        contact = self.musicbrainz_contact.strip()
        if contact and contact not in user_agent:
            return f"{user_agent} ({contact})"
        return user_agent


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


def load_coverart_config() -> CoverArtConfig:
    """Build cover-art migration config from the environment, loading ``.env``."""
    load_env()

    output_raw = os.getenv("MIGRATION_OUTPUT_DIR", "").strip() or str(
        DEFAULT_OUTPUT_DIR
    )
    temp_dir_raw = (
        os.getenv("MIGRATION_TEMP_DIR", "").strip()
        or os.getenv("SONGANALYSER_TEMP_DIR", "").strip()
        or str(DEFAULT_TEMP_DIR)
    )
    checkpoint_raw = os.getenv("MIGRATION_COVERART_CHECKPOINT_PATH", "").strip()
    checkpoint_path = (
        project_path(checkpoint_raw)
        if checkpoint_raw
        else project_path(temp_dir_raw) / "coverart_checkpoint.sqlite3"
    )

    return CoverArtConfig(
        database_url=os.getenv("MIGRATION_DATABASE_URL", "").strip() or None,
        output_dir=project_path(output_raw),
        checkpoint_path=checkpoint_path,
        caa_delay_seconds=_get_float(
            "MIGRATION_CAA_DELAY_SECONDS",
            DEFAULT_CAA_DELAY_SECONDS,
            minimum=0.0,
        ),
        caa_timeout_seconds=_get_float(
            "MIGRATION_CAA_TIMEOUT_SECONDS",
            DEFAULT_CAA_TIMEOUT_SECONDS,
            minimum=0.0,
        ),
        caa_max_retries=_get_int(
            "MIGRATION_CAA_MAX_RETRIES",
            DEFAULT_CAA_MAX_RETRIES,
            minimum=0,
        ),
        caa_retry_backoff_seconds=_get_float(
            "MIGRATION_CAA_RETRY_BACKOFF_SECONDS",
            DEFAULT_CAA_RETRY_BACKOFF_SECONDS,
            minimum=0.0,
        ),
        musicbrainz_user_agent=os.getenv(
            "MIGRATION_MUSICBRAINZ_USER_AGENT", ""
        ).strip(),
        musicbrainz_contact=os.getenv(
            "MIGRATION_MUSICBRAINZ_CONTACT", ""
        ).strip(),
        musicbrainz_delay_seconds=_get_float(
            "MIGRATION_MUSICBRAINZ_DELAY_SECONDS", 1.0, minimum=1.0
        ),
        request_timeout_seconds=_get_float(
            "MIGRATION_REQUEST_TIMEOUT_SECONDS", 15.0, minimum=0.0
        ),
        max_retries=_get_int("MIGRATION_MAX_RETRIES", 3, minimum=0),
        retry_backoff_seconds=_get_float(
            "MIGRATION_RETRY_BACKOFF_SECONDS", 1.0, minimum=0.0
        ),
        log_level=os.getenv("MIGRATION_LOG_LEVEL", "INFO").upper(),
    )


__all__ = [
    "CoverArtConfig",
    "DEFAULT_CAA_DELAY_SECONDS",
    "DEFAULT_CAA_MAX_RETRIES",
    "DEFAULT_CAA_RETRY_BACKOFF_SECONDS",
    "DEFAULT_CAA_TIMEOUT_SECONDS",
    "DEFAULT_COVERART_USER_AGENT",
    "load_coverart_config",
]
