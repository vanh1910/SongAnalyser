"""Environment-only configuration for the genre-prediction migration.

Only the settings needed by the genre pipeline are read here. The module still
reuses the project-root path helpers from :mod:`migration.config` so relative
paths and ``.env`` loading behave like the main migration runner.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ..config import (
    DEFAULT_SOURCE_DB_PATH,
    DEFAULT_TEMP_DIR,
    MigrationConfigError,
    load_env,
    project_path,
)


DEFAULT_GENRE_MODEL_NAME = "genre-discogs400-discogs-effnet"
DEFAULT_GENRE_MODEL_VERSION = "1"


@dataclass(frozen=True)
class GenreConfig:
    """Settings shared by the read-only genre migration commands."""

    source_db_path: Path
    checkpoint_path: Path
    database_url: str | None
    genre_model_name: str = DEFAULT_GENRE_MODEL_NAME
    genre_model_version: str = DEFAULT_GENRE_MODEL_VERSION
    log_level: str = "INFO"

    def validate_database_config(self) -> None:
        """Validate PostgreSQL settings for commands that use the target DB."""
        if not self.database_url:
            raise MigrationConfigError(
                "MIGRATION_DATABASE_URL or --database-url is required for "
                "genre migration commands"
            )
        parsed = urlsplit(self.database_url)
        if parsed.scheme not in {"postgres", "postgresql"}:
            raise MigrationConfigError(
                "MIGRATION_DATABASE_URL must use a postgres:// or postgresql:// URL"
            )

    def genre_model_version_int(self) -> int:
        """Return the validated ``SMALLINT`` model version."""
        try:
            value = int(self.genre_model_version)
        except (TypeError, ValueError) as exc:
            raise MigrationConfigError(
                "MIGRATION_GENRE_MODEL_VERSION must be an integer, got "
                f"{self.genre_model_version!r}"
            ) from exc
        if not 1 <= value <= 32767:
            raise MigrationConfigError(
                "MIGRATION_GENRE_MODEL_VERSION must be between 1 and 32767"
            )
        return value


def load_genre_config() -> GenreConfig:
    """Build genre-migration config from the environment, loading ``.env``."""
    load_env()

    source_raw = os.getenv("MIGRATION_SOURCE_DB_PATH") or os.getenv(
        "SONGANALYSER_DB_PATH", str(DEFAULT_SOURCE_DB_PATH)
    )
    temp_raw = os.getenv("MIGRATION_TEMP_DIR") or os.getenv(
        "SONGANALYSER_TEMP_DIR", str(DEFAULT_TEMP_DIR)
    )
    temp_dir = project_path(temp_raw)
    checkpoint_raw = os.getenv("MIGRATION_CHECKPOINT_PATH")
    checkpoint_path = (
        project_path(checkpoint_raw)
        if checkpoint_raw
        else temp_dir / "migration_checkpoint.sqlite3"
    )

    return GenreConfig(
        source_db_path=project_path(source_raw),
        checkpoint_path=checkpoint_path,
        database_url=os.getenv("MIGRATION_DATABASE_URL", "").strip() or None,
        genre_model_name=(
            os.getenv("MIGRATION_GENRE_MODEL_NAME", "").strip()
            or DEFAULT_GENRE_MODEL_NAME
        ),
        genre_model_version=(
            os.getenv("MIGRATION_GENRE_MODEL_VERSION", "").strip()
            or DEFAULT_GENRE_MODEL_VERSION
        ),
        log_level=os.getenv("MIGRATION_LOG_LEVEL", "INFO").upper(),
    )


__all__ = [
    "DEFAULT_GENRE_MODEL_NAME",
    "DEFAULT_GENRE_MODEL_VERSION",
    "GenreConfig",
    "load_genre_config",
]
