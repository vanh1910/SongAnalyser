"""Local SQLite high-water mark for resumable cover-art migration runs."""

from __future__ import annotations

import sqlite3
from pathlib import Path


TABLE_NAME = "coverart_checkpoint"


class CoverArtCheckpointError(RuntimeError):
    """Raised when the local cover-art checkpoint cannot be read or written."""


def read_checkpoint(path: str | Path) -> int | None:
    """Read the saved track ID, or return ``None`` if no checkpoint exists."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        return None

    try:
        connection = sqlite3.connect(
            f"{checkpoint_path.resolve().as_uri()}?mode=ro",
            uri=True,
        )
        try:
            row = connection.execute(
                f"SELECT last_track_id FROM {TABLE_NAME} WHERE singleton = 1"
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        # An existing empty SQLite file is equivalent to an uninitialized
        # checkpoint; other database errors are surfaced to avoid silent reset.
        if "no such table" in str(exc).lower():
            return None
        raise CoverArtCheckpointError(
            f"Unable to read cover-art checkpoint {checkpoint_path}: {exc}"
        ) from exc

    return int(row[0]) if row is not None else None


def initialize_checkpoint(
    path: str | Path,
    initial_track_id: int,
    *,
    reset: bool = False,
) -> int:
    """Create the checkpoint if absent, optionally resetting it to zero."""
    checkpoint_path = Path(path)
    if int(initial_track_id) < 0:
        raise CoverArtCheckpointError("initial_track_id must be >= 0")

    try:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(checkpoint_path)
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    last_track_id INTEGER NOT NULL CHECK (last_track_id >= 0)
                )
                """
            )
            if reset:
                connection.execute(
                    f"""INSERT INTO {TABLE_NAME} (singleton, last_track_id)
                        VALUES (1, 0)
                        ON CONFLICT(singleton) DO UPDATE SET last_track_id = 0"""
                )
            else:
                connection.execute(
                    f"""INSERT OR IGNORE INTO {TABLE_NAME}
                        (singleton, last_track_id) VALUES (1, ?)""",
                    (int(initial_track_id),),
                )
            row = connection.execute(
                f"SELECT last_track_id FROM {TABLE_NAME} WHERE singleton = 1"
            ).fetchone()
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
    except (OSError, sqlite3.Error) as exc:
        raise CoverArtCheckpointError(
            f"Unable to initialize cover-art checkpoint {checkpoint_path}: {exc}"
        ) from exc

    if row is None:
        raise CoverArtCheckpointError(
            f"Cover-art checkpoint {checkpoint_path} has no cursor row"
        )
    return int(row[0])


def advance_checkpoint(path: str | Path, track_id: int) -> int:
    """Advance the cursor monotonically after a target track has succeeded."""
    checkpoint_path = Path(path)
    track_id = int(track_id)
    if track_id < 0:
        raise CoverArtCheckpointError("track_id must be >= 0")

    try:
        connection = sqlite3.connect(checkpoint_path)
        try:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                f"""UPDATE {TABLE_NAME}
                    SET last_track_id = MAX(last_track_id, ?)
                    WHERE singleton = 1""",
                (track_id,),
            )
            if cursor.rowcount != 1:
                raise CoverArtCheckpointError(
                    f"Cover-art checkpoint {checkpoint_path} is not initialized"
                )
            row = connection.execute(
                f"SELECT last_track_id FROM {TABLE_NAME} WHERE singleton = 1"
            ).fetchone()
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
    except CoverArtCheckpointError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise CoverArtCheckpointError(
            f"Unable to advance cover-art checkpoint {checkpoint_path}: {exc}"
        ) from exc

    if row is None:
        raise CoverArtCheckpointError(
            f"Cover-art checkpoint {checkpoint_path} has no cursor row"
        )
    return int(row[0])


__all__ = [
    "CoverArtCheckpointError",
    "TABLE_NAME",
    "advance_checkpoint",
    "initialize_checkpoint",
    "read_checkpoint",
]
