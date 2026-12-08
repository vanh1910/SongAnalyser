"""Read-only checkpoint mapping for the genre migration.

The genre pipeline trusts only the local SQLite migration checkpoint. Each
``MIGRATED`` checkpoint row carries the source Navidrome ID and the resolved
primary MusicBrainz recording MBID; the target ``tracks.primary_mbid`` column
then supplies the foreign-key value.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import quote


STATUS_MIGRATED = "MIGRATED"
CHECKPOINT_COLUMNS = {
    "navidrome_track_id",
    "local_track_id",
    "status",
    "primary_mbid",
}


class GenreMappingError(RuntimeError):
    """Raised when the checkpoint cannot be read or mapped."""


@dataclass(frozen=True)
class CheckpointRow:
    """The checkpoint fields needed by the genre migration."""

    navidrome_track_id: str
    local_track_id: int | None
    status: str
    primary_mbid: str | None


@dataclass(frozen=True)
class GenreTrackMapping:
    """A checkpoint row resolved to a target ``tracks.id``."""

    target_track_id: int
    navidrome_track_id: str
    source_track_id: int
    primary_mbid: str


@dataclass(frozen=True)
class MappingSummary:
    """Counters describing mapping coverage and skipped rows."""

    checkpoint_rows: int
    status_counts: dict[str, int]
    migrated_without_mbid: int
    target_mbid_missing: int
    source_track_missing: int
    local_id_mismatches: int
    candidates: int
    duplicate_target_groups: int
    duplicate_candidates: int

    def to_dict(self) -> dict[str, object]:
        return {
            "checkpoint_rows": self.checkpoint_rows,
            "status_counts": dict(self.status_counts),
            "migrated_without_mbid": self.migrated_without_mbid,
            "target_mbid_missing": self.target_mbid_missing,
            "source_track_missing": self.source_track_missing,
            "local_id_mismatches": self.local_id_mismatches,
            "candidates": self.candidates,
            "duplicate_target_groups": self.duplicate_target_groups,
            "duplicate_candidates": self.duplicate_candidates,
        }


@dataclass(frozen=True)
class MappingResult:
    """Resolved candidates plus coverage counters."""

    candidates: tuple[GenreTrackMapping, ...]
    summary: MappingSummary


def read_checkpoint_rows(path: str | Path) -> list[CheckpointRow]:
    """Read the migration checkpoint in read-only mode."""
    checkpoint = Path(path).expanduser()
    if not checkpoint.is_file():
        raise GenreMappingError(f"Checkpoint does not exist: {checkpoint}")

    uri = f"file:{quote(str(checkpoint.resolve()), safe='/')}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as exc:
        raise GenreMappingError(
            f"Unable to open checkpoint read-only: {checkpoint}"
        ) from exc

    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        _validate_checkpoint(connection)
        rows = connection.execute(
            """
            SELECT navidrome_track_id, local_track_id, status, primary_mbid
            FROM migration_checkpoint
            ORDER BY navidrome_track_id
            """
        ).fetchall()
    except sqlite3.Error as exc:
        raise GenreMappingError(f"Unable to read checkpoint {checkpoint}: {exc}") from exc
    finally:
        connection.close()

    return [
        CheckpointRow(
            navidrome_track_id=str(row["navidrome_track_id"]),
            local_track_id=(
                int(row["local_track_id"])
                if row["local_track_id"] is not None
                else None
            ),
            status=str(row["status"] or ""),
            primary_mbid=(
                str(row["primary_mbid"]).strip()
                if row["primary_mbid"] is not None
                else None
            ),
        )
        for row in rows
    ]


def _validate_checkpoint(connection: sqlite3.Connection) -> None:
    table = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name = 'migration_checkpoint'"
    ).fetchone()
    if table is None:
        raise GenreMappingError(
            "Checkpoint has no migration_checkpoint table; run the main "
            "migration with --apply first"
        )

    columns = {
        str(row["name"])
        for row in connection.execute("PRAGMA table_info(migration_checkpoint)")
    }
    missing = sorted(CHECKPOINT_COLUMNS - columns)
    if missing:
        raise GenreMappingError(
            "Checkpoint migration_checkpoint table is missing columns: "
            + ", ".join(missing)
        )


def build_mapping(
    checkpoint_rows: Sequence[CheckpointRow],
    source_track_ids: Mapping[str, int],
    target_ids_by_mbid: Mapping[str, int],
) -> MappingResult:
    """Resolve checkpoint rows to target track IDs without touching a database.

    Only ``MIGRATED`` rows with a primary MBID that exists in the target
    ``tracks`` table become candidates. ``NO_MATCH``, ``FAILED``, and other
    non-migrated rows are skipped.
    """
    status_counts = Counter(str(row.status or "UNKNOWN") for row in checkpoint_rows)
    migrated_without_mbid = 0
    target_mbid_missing = 0
    source_track_missing = 0
    local_id_mismatches = 0
    candidates: list[GenreTrackMapping] = []

    for row in checkpoint_rows:
        if row.status != STATUS_MIGRATED:
            continue

        navidrome_id = str(row.navidrome_track_id)
        mbid = (row.primary_mbid or "").strip().lower()
        if not mbid:
            migrated_without_mbid += 1
            continue

        target_track_id = target_ids_by_mbid.get(mbid)
        if target_track_id is None:
            target_mbid_missing += 1
            continue

        source_track_id = source_track_ids.get(navidrome_id)
        if source_track_id is None:
            source_track_missing += 1
            continue

        if row.local_track_id is not None and int(row.local_track_id) != int(
            source_track_id
        ):
            local_id_mismatches += 1

        candidates.append(
            GenreTrackMapping(
                target_track_id=int(target_track_id),
                navidrome_track_id=navidrome_id,
                source_track_id=int(source_track_id),
                primary_mbid=mbid,
            )
        )

    grouped: dict[int, list[GenreTrackMapping]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.target_track_id, []).append(candidate)

    duplicate_groups = sum(1 for group in grouped.values() if len(group) > 1)
    duplicate_candidates = sum(
        len(group) - 1 for group in grouped.values() if len(group) > 1
    )

    candidates.sort(
        key=lambda candidate: (
            candidate.target_track_id,
            candidate.source_track_id,
            candidate.navidrome_track_id,
        )
    )
    summary = MappingSummary(
        checkpoint_rows=len(checkpoint_rows),
        status_counts=dict(sorted(status_counts.items())),
        migrated_without_mbid=migrated_without_mbid,
        target_mbid_missing=target_mbid_missing,
        source_track_missing=source_track_missing,
        local_id_mismatches=local_id_mismatches,
        candidates=len(candidates),
        duplicate_target_groups=duplicate_groups,
        duplicate_candidates=duplicate_candidates,
    )
    return MappingResult(candidates=tuple(candidates), summary=summary)


__all__ = [
    "CHECKPOINT_COLUMNS",
    "CheckpointRow",
    "GenreMappingError",
    "GenreTrackMapping",
    "MappingResult",
    "MappingSummary",
    "STATUS_MIGRATED",
    "build_mapping",
    "read_checkpoint_rows",
]
