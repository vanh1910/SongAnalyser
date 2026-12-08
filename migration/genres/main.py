"""CLI orchestration for the read-only genre-prediction migration.

The pipeline uses only stored data:

1. read the local migration checkpoint (read-only);
2. resolve ``primary_mbid`` values against target ``tracks``;
3. read stored genre predictions from the source SQLite database (read-only);
4. extract the top-10 genres per track;
5. optionally replace the target ``track_genres`` rows.

No Navidrome, fingerprint, AcoustID, MusicBrainz, or Essentia code is imported.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Sequence

from ..config import MigrationConfigError, project_path
from ..postgres import MigrationDatabaseError
from .config import GenreConfig, load_genre_config
from .mapping import (
    CheckpointRow,
    GenreMappingError,
    GenreTrackMapping,
    build_mapping,
    read_checkpoint_rows,
)
from .postgres import (
    GenreDatabaseError,
    connect_genre_database,
    connect_read_only,
    ensure_genre_schema,
    initialize_genre_database,
    load_target_track_ids,
    persist_track_genres,
    replace_all_genres,
)
from .source import GenreSourceError, iter_genre_predictions, read_source_track_ids
from .transform import GenrePrediction, GenreTransformError, top_genre_predictions


logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 500


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the genre migration."""
    parser = argparse.ArgumentParser(
        prog="python -m migration.genres",
        description=(
            "Migrate stored top-10 genre predictions from SQLite to PostgreSQL "
            "using the local migration checkpoint for track mapping."
        ),
    )
    parser.add_argument(
        "--source-db",
        default=None,
        help="Override MIGRATION_SOURCE_DB_PATH / SONGANALYSER_DB_PATH.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Override MIGRATION_CHECKPOINT_PATH.",
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Override MIGRATION_DATABASE_URL.",
    )
    parser.add_argument(
        "--genre-model",
        default=None,
        help="Override MIGRATION_GENRE_MODEL_NAME.",
    )
    parser.add_argument(
        "--genre-model-version",
        default=None,
        help="Override MIGRATION_GENRE_MODEL_VERSION.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of target tracks to process; 0 or unset is unlimited.",
    )
    parser.add_argument(
        "--target-track-ids",
        nargs="+",
        type=int,
        metavar="ID",
        help="Explicit target tracks.id values to process.",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Create the additive track_genres table and exit.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write genre rows to PostgreSQL (default is dry-run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Explicitly perform a read-only dry run (the default).",
    )
    parser.add_argument(
        "--replace-all",
        action="store_true",
        help="Delete existing track_genres rows before the --apply rebuild.",
    )
    parser.add_argument(
        "--report",
        default=None,
        help="Optional path for a JSON run summary.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override MIGRATION_LOG_LEVEL.",
    )
    return parser.parse_args(argv)


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, str(level_name).upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _resolve_config(args: argparse.Namespace) -> GenreConfig:
    config = load_genre_config()
    database_url = (
        args.database_url.strip() if args.database_url else config.database_url
    )
    return replace(
        config,
        source_db_path=(
            project_path(args.source_db)
            if args.source_db
            else config.source_db_path
        ),
        checkpoint_path=(
            project_path(args.checkpoint)
            if args.checkpoint
            else config.checkpoint_path
        ),
        database_url=database_url or None,
        genre_model_name=(
            args.genre_model.strip()
            if args.genre_model
            else config.genre_model_name
        ),
        genre_model_version=(
            args.genre_model_version.strip()
            if args.genre_model_version
            else config.genre_model_version
        ),
        log_level=(args.log_level or config.log_level).upper(),
    )


def _validate_args(args: argparse.Namespace) -> str | None:
    if args.apply and args.dry_run:
        return "--apply and --dry-run are mutually exclusive"
    if args.replace_all and not args.apply:
        return "--replace-all requires --apply"
    if args.limit is not None and args.limit < 0:
        return "--limit must be >= 0"
    if args.target_track_ids:
        invalid = [value for value in args.target_track_ids if value <= 0]
        if invalid:
            return "--target-track-ids values must be positive integers"
    if args.init_db and (
        args.apply
        or args.dry_run
        or args.replace_all
        or args.limit is not None
        or args.target_track_ids
        or args.report
    ):
        return (
            "--init-db cannot be combined with --apply, --dry-run, "
            "--replace-all, --limit, --target-track-ids, or --report"
        )
    return None


def _init_db(config: GenreConfig) -> int:
    config.validate_database_config()
    created = initialize_genre_database(config.database_url)  # type: ignore[arg-type]
    print(
        "PostgreSQL genre schema initialized."
        if created
        else "PostgreSQL genre schema already present."
    )
    return 0


def _select_candidates(
    candidates: Sequence[GenreTrackMapping],
    target_track_ids: Sequence[int] | None,
) -> tuple[list[GenreTrackMapping], int, int]:
    """Apply an optional target-ID filter and report missing requested IDs."""
    if not target_track_ids:
        return list(candidates), 0, 0

    requested = {int(value) for value in target_track_ids}
    selected = [
        candidate
        for candidate in candidates
        if candidate.target_track_id in requested
    ]
    present = {candidate.target_track_id for candidate in selected}
    return selected, len(requested), len(requested - present)


def _choose_predictions(
    candidates: Sequence[GenreTrackMapping],
    genre_rows: Sequence[tuple[GenreTrackMapping, list[GenrePrediction]]],
) -> tuple[dict[int, tuple[GenreTrackMapping, list[GenrePrediction]]], int]:
    """Pick one successful source row per target using the deterministic rule."""
    by_target: dict[int, list[tuple[GenreTrackMapping, list[GenrePrediction]]]] = {}
    for candidate, predictions in genre_rows:
        by_target.setdefault(candidate.target_track_id, []).append(
            (candidate, predictions)
        )

    chosen: dict[int, tuple[GenreTrackMapping, list[GenrePrediction]]] = {}
    for target_id, options in by_target.items():
        options.sort(
            key=lambda item: (
                item[0].source_track_id,
                item[0].navidrome_track_id,
            )
        )
        chosen[target_id] = options[0]

    candidate_targets = {candidate.target_track_id for candidate in candidates}
    targets_without_predictions = len(candidate_targets - set(chosen))
    return chosen, targets_without_predictions


def _run(config: GenreConfig, args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    model_version = config.genre_model_version_int()
    mode = "apply" if args.apply else "dry-run"

    connection: Any = None
    try:
        checkpoint_rows: list[CheckpointRow] = read_checkpoint_rows(
            config.checkpoint_path
        )
        source_track_ids = read_source_track_ids(config.source_db_path)

        if args.apply:
            connection = connect_genre_database(config.database_url)  # type: ignore[arg-type]
            ensure_genre_schema(connection)
        else:
            connection = connect_read_only(config.database_url)  # type: ignore[arg-type]

        target_ids_by_mbid = load_target_track_ids(connection)
        if not args.apply:
            connection.close()
            connection = None

        mapping = build_mapping(
            checkpoint_rows,
            source_track_ids,
            target_ids_by_mbid,
        )
        candidates, requested_targets, requested_missing = _select_candidates(
            mapping.candidates, args.target_track_ids
        )
        candidate_by_navidrome = {
            candidate.navidrome_track_id: candidate for candidate in candidates
        }

        genre_rows: list[tuple[GenreTrackMapping, list[GenrePrediction]]] = []
        transform_failures = 0
        genre_rows_read = 0
        for row in iter_genre_predictions(
            config.source_db_path,
            model_name=config.genre_model_name,
            model_version=config.genre_model_version,
            navidrome_ids=set(candidate_by_navidrome),
            batch_size=DEFAULT_BATCH_SIZE,
        ):
            genre_rows_read += 1
            candidate = candidate_by_navidrome.get(row.navidrome_track_id)
            if candidate is None:
                continue
            try:
                predictions = top_genre_predictions(
                    row.labels_json,
                    row.scores_blob,
                    row.scores_len,
                    scores_dtype=row.scores_dtype,
                )
            except GenreTransformError as exc:
                transform_failures += 1
                logger.warning(
                    "Skipping genre row for %s: %s", row.navidrome_track_id, exc
                )
                continue
            genre_rows.append((candidate, predictions))

        chosen, targets_without_predictions = _choose_predictions(
            candidates, genre_rows
        )
        selected_target_ids = sorted(chosen)
        if args.limit is not None and args.limit > 0:
            selected_target_ids = selected_target_ids[: args.limit]

        written_tracks = 0
        written_predictions = 0
        failed_tracks = 0
        deleted_rows = 0
        if args.apply:
            if args.replace_all and selected_target_ids:
                deleted_rows = replace_all_genres(connection)
            for target_id in selected_target_ids:
                _, predictions = chosen[target_id]
                try:
                    count = persist_track_genres(
                        connection, target_id, model_version, predictions
                    )
                except Exception as exc:
                    failed_tracks += 1
                    logger.error(
                        "Failed to persist genre rows for target track %s: %s",
                        target_id,
                        exc,
                    )
                    continue
                written_tracks += 1
                written_predictions += count
        else:
            written_tracks = len(selected_target_ids)
            written_predictions = sum(
                len(chosen[target_id][1]) for target_id in selected_target_ids
            )

        summary: dict[str, Any] = mapping.summary.to_dict()
        summary.update(
            {
                "mode": mode,
                "genre_model": config.genre_model_name,
                "genre_model_version": model_version,
                "candidate_targets": len(
                    {candidate.target_track_id for candidate in candidates}
                ),
                "requested_targets": requested_targets,
                "requested_targets_missing": requested_missing,
                "genre_rows_read": genre_rows_read,
                "transform_failures": transform_failures,
                "targets_without_predictions": targets_without_predictions,
                "selected_targets": len(selected_target_ids),
                "written_tracks": written_tracks,
                "written_predictions": written_predictions,
                "failed_tracks": failed_tracks,
                "deleted_rows": deleted_rows,
            }
        )
        exit_code = (
            1
            if transform_failures
            or failed_tracks
            or targets_without_predictions
            else 0
        )
        return exit_code, summary
    finally:
        if connection is not None:
            connection.close()


def _write_report(path: str, config: GenreConfig, summary: dict[str, Any]) -> str:
    target = project_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": {
            "started_at": summary.get("started_at"),
            "mode": summary.get("mode"),
            "source_db": str(config.source_db_path),
            "checkpoint": str(config.checkpoint_path),
            "genre_model": config.genre_model_name,
            "genre_model_version": config.genre_model_version,
        },
        "summary": summary,
    }
    target.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return str(target)


def _print_summary(summary: dict[str, Any]) -> None:
    print(f"Mode: {summary['mode']}")
    print(f"Checkpoint rows: {summary['checkpoint_rows']}")
    print(f"Checkpoint statuses: {summary['status_counts']}")
    print(f"Resolved candidates: {summary['candidates']}")
    print(
        "Duplicate target groups: "
        f"{summary['duplicate_target_groups']} "
        f"({summary['duplicate_candidates']} extra candidates)"
    )
    print(f"Genre rows read: {summary['genre_rows_read']}")
    print(f"Transform failures: {summary['transform_failures']}")
    print(f"Targets without predictions: {summary['targets_without_predictions']}")
    print(f"Selected target tracks: {summary['selected_targets']}")
    print(f"Written tracks: {summary['written_tracks']}")
    print(f"Written genre rows: {summary['written_predictions']}")
    if summary.get("deleted_rows"):
        print(f"Deleted existing genre rows: {summary['deleted_rows']}")
    if summary.get("failed_tracks"):
        print(f"Failed tracks: {summary['failed_tracks']}")
    if summary.get("requested_targets_missing"):
        print(
            "Requested target IDs without mapping: "
            f"{summary['requested_targets_missing']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the genre migration CLI."""
    args = parse_args(argv)

    error = _validate_args(args)
    if error is not None:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    try:
        config = _resolve_config(args)
        _configure_logging(config.log_level)
        config.validate_database_config()
        if not config.genre_model_name.strip():
            raise MigrationConfigError("genre model name must not be empty")
        config.genre_model_version_int()
    except MigrationConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.init_db:
        try:
            return _init_db(config)
        except (MigrationConfigError, GenreDatabaseError) as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2

    started_at = datetime.now(timezone.utc).isoformat()
    try:
        exit_code, summary = _run(config, args)
    except (
        MigrationConfigError,
        MigrationDatabaseError,
        GenreMappingError,
        GenreSourceError,
        GenreDatabaseError,
        OSError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    summary["started_at"] = started_at
    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    _print_summary(summary)
    if args.report:
        try:
            report_path = _write_report(args.report, config, summary)
        except OSError as exc:
            print(f"Error: unable to write report: {exc}", file=sys.stderr)
            return 2
        print(f"Report written to {report_path}")
    return exit_code


__all__ = ["main", "parse_args"]
