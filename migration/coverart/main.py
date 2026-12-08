"""CLI orchestration for the Cover Art Archive migration.

The pipeline:

1. reads target tracks from PostgreSQL (read-only during dry runs);
2. resolves release candidates from stored ``migration/output/*.json``;
3. falls back to a MusicBrainz recording lookup when needed;
4. verifies candidates against the Cover Art Archive;
5. optionally replaces the target ``track_release_cover_art`` rows.

No Navidrome download, fingerprint, AcoustID, or Essentia code runs here.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Sequence

import requests

from ..config import MigrationConfigError, project_path
from ..postgres import MigrationDatabaseError
from .caa import CAAError, CAATransientError, RateLimiter, fetch_cover
from .checkpoint import (
    CoverArtCheckpointError,
    advance_checkpoint,
    initialize_checkpoint,
    read_checkpoint,
)
from .config import CoverArtConfig, load_coverart_config
from .musicbrainz_releases import (
    build_musicbrainz_client,
    lookup_release_candidates,
)
from .output_index import OutputIndexError, build_output_index
from .postgres import (
    CoverArtDatabaseError,
    connect_coverart_database,
    connect_read_only,
    ensure_coverart_schema,
    initialize_coverart_database,
    max_coverart_track_id,
    persist_track_cover_art,
    replace_all_cover_art,
)
from .source import (
    CoverArtSourceError,
    TargetTrack,
    load_target_tracks,
    select_target_tracks,
)
from .transform import (
    CoverArtTransformError,
    build_caa_release_url,
    build_cover_record,
    group_candidates,
)


logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the cover-art migration."""
    parser = argparse.ArgumentParser(
        prog="python -m migration.coverart",
        description=(
            "Populate Cover Art Archive image rows for target tracks using "
            "stored releases and, when needed, MusicBrainz."
        ),
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Override MIGRATION_DATABASE_URL.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override MIGRATION_OUTPUT_DIR (stored PoC JSON directory).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Override MIGRATION_COVERART_CHECKPOINT_PATH.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of target tracks to process; 0 or unset is unlimited.",
    )
    parser.add_argument(
        "--track-ids",
        nargs="+",
        type=int,
        metavar="ID",
        help="Explicit target tracks.id values to process.",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Create the additive track_release_cover_art table and exit.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write cover-art rows to PostgreSQL (default is dry-run).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Explicitly perform a read-only dry run (the default).",
    )
    parser.add_argument(
        "--replace-all",
        action="store_true",
        help="Delete existing cover-art rows and restart the checkpoint at zero.",
    )
    parser.add_argument(
        "--reset-checkpoint",
        action="store_true",
        help="Restart ordered --apply processing from track ID zero.",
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


def _resolve_config(args: argparse.Namespace) -> CoverArtConfig:
    config = load_coverart_config()
    database_url = (
        args.database_url.strip() if args.database_url else config.database_url
    )
    return replace(
        config,
        database_url=database_url or None,
        output_dir=(
            project_path(args.output_dir)
            if args.output_dir
            else config.output_dir
        ),
        checkpoint_path=(
            project_path(args.checkpoint)
            if args.checkpoint
            else config.checkpoint_path
        ),
        log_level=(args.log_level or config.log_level).upper(),
    )


def _validate_args(args: argparse.Namespace) -> str | None:
    if args.apply and args.dry_run:
        return "--apply and --dry-run are mutually exclusive"
    if args.replace_all and not args.apply:
        return "--replace-all requires --apply"
    if args.reset_checkpoint and not args.apply:
        return "--reset-checkpoint requires --apply"
    if args.limit is not None and args.limit < 0:
        return "--limit must be >= 0"
    if args.track_ids:
        invalid = [value for value in args.track_ids if value <= 0]
        if invalid:
            return "--track-ids values must be positive integers"
    if args.init_db and (
        args.apply
        or args.dry_run
        or args.replace_all
        or args.reset_checkpoint
        or args.checkpoint
        or args.limit is not None
        or args.track_ids
        or args.report
    ):
        return (
            "--init-db cannot be combined with --apply, --dry-run, "
            "--replace-all, --reset-checkpoint, --checkpoint, --limit, "
            "--track-ids, or --report"
        )
    return None


def _init_db(config: CoverArtConfig) -> int:
    config.validate_database_config()
    created = initialize_coverart_database(config.database_url)  # type: ignore[arg-type]
    print(
        "PostgreSQL cover-art schema initialized."
        if created
        else "PostgreSQL cover-art schema already present."
    )
    return 0


def _resolve_candidates(
    track: TargetTrack,
    index: Any,
    *,
    client_getter: Any,
    counters: dict[str, int],
) -> tuple[tuple[Any, ...], bool]:
    """Return release candidates from stored output, then MusicBrainz.

    The boolean is ``True`` when the MusicBrainz fallback itself failed, so the
    caller must not treat an empty candidate list as “this track has no
    releases” and delete existing rows.
    """
    candidates = index.releases_for(track.primary_mbid)
    if candidates:
        counters["output_index_tracks"] += 1
        return candidates, False

    counters["musicbrainz_fallback_tracks"] += 1
    try:
        client = client_getter()
        candidates = lookup_release_candidates(client, track.primary_mbid)
    except MigrationConfigError:
        raise
    except Exception as exc:
        counters["musicbrainz_fallback_failures"] += 1
        logger.warning(
            "MusicBrainz release lookup failed for track %s (%s): %s",
            track.track_id,
            track.primary_mbid,
            exc,
        )
        return (), True
    return candidates, False


def _verify_groups(
    track: TargetTrack,
    groups: dict[str, tuple[Any, ...]],
    *,
    config: CoverArtConfig,
    session: requests.Session,
    limiter: RateLimiter,
    counters: dict[str, int],
) -> tuple[list[Any], bool]:
    """Verify one track's title groups against CAA.

    Returns ``(records, had_failure)``. ``had_failure`` is true when a CAA
    request failed transiently or unexpectedly; callers must not delete the
    track's existing rows in that case.
    """
    records: list[Any] = []
    had_failure = False

    for title_norm, candidates in groups.items():
        counters["title_groups"] += 1
        chosen = None
        group_failed = False
        for candidate in candidates:
            counters["caa_requests"] += 1
            try:
                result = fetch_cover(
                    session,
                    candidate.release_mbid,
                    user_agent=config.caa_user_agent(),
                    timeout_seconds=config.caa_timeout_seconds,
                    max_retries=config.caa_max_retries,
                    backoff_seconds=config.caa_retry_backoff_seconds,
                    limiter=limiter,
                )
            except CAATransientError as exc:
                counters["caa_failures"] += 1
                group_failed = True
                logger.warning(
                    "CAA request failed for track %s release %s: %s",
                    track.track_id,
                    candidate.release_mbid,
                    exc,
                )
                break
            except CAAError as exc:
                counters["caa_failures"] += 1
                group_failed = True
                logger.warning(
                    "CAA error for track %s release %s: %s",
                    track.track_id,
                    candidate.release_mbid,
                    exc,
                )
                break
            if result is None:
                counters["caa_no_cover"] += 1
                continue
            chosen = (candidate, result)
            break

        if group_failed:
            had_failure = True
            continue
        if chosen is None:
            # No candidate in this title group has CAA artwork. Keep the title
            # anyway (first deterministic candidate) so the frontend still sees
            # every distinct release title, with ``image_url`` set to NULL.
            counters["title_groups_without_cover"] += 1
            candidate = candidates[0]
            try:
                records.append(
                    build_cover_record(
                        track.track_id,
                        candidate,
                        images=(),
                        caa_release_url=build_caa_release_url(
                            candidate.release_mbid
                        ),
                    )
                )
            except CoverArtTransformError as exc:
                counters["transform_failures"] += 1
                had_failure = True
                logger.warning(
                    "Skipping malformed no-cover release payload for track %s: %s",
                    track.track_id,
                    exc,
                )
            continue
        candidate, result = chosen
        try:
            records.append(
                build_cover_record(
                    track.track_id,
                    candidate,
                    images=result.images,
                    caa_release_url=result.caa_release_url,
                )
            )
        except CoverArtTransformError as exc:
            counters["transform_failures"] += 1
            had_failure = True
            logger.warning(
                "Skipping malformed cover-art payload for track %s: %s",
                track.track_id,
                exc,
            )
            continue
        counters["title_groups_with_cover"] += 1

    return records, had_failure


def _run(
    config: CoverArtConfig, args: argparse.Namespace
) -> tuple[int, dict[str, Any]]:
    mode = "apply" if args.apply else "dry-run"
    connection: Any = None
    session = requests.Session()

    counters: dict[str, int] = {
        "target_tracks": 0,
        "requested_targets": 0,
        "requested_targets_missing": 0,
        "output_index_tracks": 0,
        "musicbrainz_fallback_tracks": 0,
        "musicbrainz_fallback_failures": 0,
        "title_groups": 0,
        "title_groups_with_cover": 0,
        "title_groups_without_cover": 0,
        "caa_requests": 0,
        "caa_no_cover": 0,
        "caa_failures": 0,
        "transform_failures": 0,
        "targets_without_releases": 0,
        "selected_tracks": 0,
        "written_tracks": 0,
        "written_rows": 0,
        "failed_tracks": 0,
        "deleted_rows": 0,
    }

    try:
        if args.apply:
            connection = connect_coverart_database(config.database_url)  # type: ignore[arg-type]
            ensure_coverart_schema(connection)
        else:
            connection = connect_read_only(config.database_url)  # type: ignore[arg-type]

        all_targets = load_target_tracks(connection)
        counters["target_tracks"] = len(all_targets)
        selected, requested, missing = select_target_tracks(
            all_targets, args.track_ids
        )
        counters["requested_targets"] = requested
        counters["requested_targets_missing"] = missing

        checkpoint_active = not bool(args.track_ids)
        checkpoint_cursor: int | None = None
        checkpoint_seeded_from_table = False
        checkpoint_skipped_tracks = 0
        checkpoint_path = str(config.checkpoint_path)

        if args.replace_all and selected:
            # Reset local progress before deleting target rows. If the process
            # stops between these operations, a later run safely rebuilds from 0.
            checkpoint_cursor = initialize_checkpoint(
                config.checkpoint_path, 0, reset=True
            )
        elif args.reset_checkpoint:
            checkpoint_cursor = initialize_checkpoint(
                config.checkpoint_path, 0, reset=True
            )
        elif not args.track_ids:
            checkpoint_cursor = read_checkpoint(config.checkpoint_path)
            if checkpoint_cursor is None:
                latest_table_track_id = max_coverart_track_id(connection)
                checkpoint_seeded_from_table = True
                if args.apply:
                    checkpoint_cursor = initialize_checkpoint(
                        config.checkpoint_path, latest_table_track_id
                    )
                else:
                    # Dry-runs show the same incremental selection without
                    # creating or changing the local checkpoint file.
                    checkpoint_cursor = latest_table_track_id

            checkpoint_skipped_tracks = sum(
                1 for track in selected if track.track_id <= checkpoint_cursor
            )
            selected = [
                track for track in selected if track.track_id > checkpoint_cursor
            ]

        if args.limit is not None and args.limit > 0:
            selected = selected[: args.limit]

        index = build_output_index(config.output_dir)

        client_holder: dict[str, Any] = {"client": None}

        def get_client() -> Any:
            if client_holder["client"] is None:
                client_holder["client"] = build_musicbrainz_client(config)
            return client_holder["client"]

        limiter = RateLimiter(config.caa_delay_seconds)

        if args.apply and args.replace_all and selected:
            counters["deleted_rows"] = replace_all_cover_art(connection)

        def checkpoint_track(track_id: int) -> bool:
            nonlocal checkpoint_cursor
            if not (args.apply and checkpoint_active):
                return True
            try:
                checkpoint_cursor = advance_checkpoint(
                    config.checkpoint_path, track_id
                )
                return True
            except CoverArtCheckpointError as exc:
                counters["failed_tracks"] += 1
                logger.error(
                    "Unable to save checkpoint after track %s: %s",
                    track_id,
                    exc,
                )
                return False

        checkpoint_start_track_id = checkpoint_cursor
        total_tracks = len(selected)
        processed_tracks = 0
        progress_interval = max(1, (total_tracks + 99) // 100)
        if total_tracks == 0:
            print("Progress: no target tracks selected.", flush=True)
        for position, track in enumerate(selected, start=1):
            processed_tracks = position
            if (
                position == 1
                or position % progress_interval == 0
                or position == total_tracks
            ):
                percent = position * 100 // total_tracks
                print(
                    f"Processing {position}/{total_tracks} tracks "
                    f"({percent}%) — track ID {track.track_id}",
                    flush=True,
                )
            candidates, lookup_failed = _resolve_candidates(
                track,
                index,
                client_getter=get_client,
                counters=counters,
            )
            if lookup_failed:
                counters["failed_tracks"] += 1
                logger.warning(
                    "Keeping existing cover-art rows for track %s after "
                    "MusicBrainz lookup failure",
                    track.track_id,
                )
                if args.apply and checkpoint_active:
                    break
                continue
            groups = group_candidates(candidates)
            if not groups:
                counters["targets_without_releases"] += 1
                if args.apply:
                    try:
                        persist_track_cover_art(connection, track.track_id, [])
                        counters["written_tracks"] += 1
                    except Exception as exc:
                        counters["failed_tracks"] += 1
                        logger.error(
                            "Failed to clear cover-art rows for track %s: %s",
                            track.track_id,
                            exc,
                        )
                        if checkpoint_active:
                            break
                    else:
                        if not checkpoint_track(track.track_id):
                            break
                continue

            records, had_failure = _verify_groups(
                track,
                groups,
                config=config,
                session=session,
                limiter=limiter,
                counters=counters,
            )
            if records:
                counters["selected_tracks"] += 1

            if not args.apply:
                continue
            if had_failure:
                counters["failed_tracks"] += 1
                logger.warning(
                    "Keeping existing cover-art rows for track %s after "
                    "release verification failure",
                    track.track_id,
                )
                if checkpoint_active:
                    break
                continue
            try:
                counters["written_rows"] += persist_track_cover_art(
                    connection, track.track_id, records
                )
                counters["written_tracks"] += 1
            except Exception as exc:
                counters["failed_tracks"] += 1
                logger.error(
                    "Failed to persist cover-art rows for track %s: %s",
                    track.track_id,
                    exc,
                )
                if checkpoint_active:
                    break
            else:
                if not checkpoint_track(track.track_id):
                    break

        checkpoint_run_failed = (
            args.apply and checkpoint_active and counters["failed_tracks"] > 0
        )
        if (
            total_tracks
            and processed_tracks == total_tracks
            and not checkpoint_run_failed
        ):
            print(
                f"Progress complete: {total_tracks}/{total_tracks} tracks.",
                flush=True,
            )
        elif processed_tracks < total_tracks or checkpoint_run_failed:
            print(
                f"Progress stopped: {processed_tracks}/{total_tracks} tracks.",
                flush=True,
            )

        summary: dict[str, Any] = {
            "mode": mode,
            "output_dir": str(config.output_dir),
            "checkpoint_used": checkpoint_active,
            "checkpoint_path": checkpoint_path if checkpoint_active else None,
            "checkpoint_seeded_from_table": checkpoint_seeded_from_table,
            "checkpoint_start_track_id": checkpoint_start_track_id,
            "checkpoint_last_track_id": checkpoint_cursor,
            "checkpoint_skipped_tracks": checkpoint_skipped_tracks,
            "output_files_scanned": index.files_scanned,
            "output_files_failed": index.files_failed,
            "output_recordings_indexed": index.recordings_indexed,
            **counters,
        }
        exit_code = (
            1
            if counters["failed_tracks"]
            or counters["caa_failures"]
            or counters["musicbrainz_fallback_failures"]
            or counters["transform_failures"]
            or counters["requested_targets_missing"]
            else 0
        )
        return exit_code, summary
    finally:
        session.close()
        if connection is not None:
            connection.close()


def _write_report(
    path: str, config: CoverArtConfig, summary: dict[str, Any]
) -> str:
    target = project_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run": {
            "started_at": summary.get("started_at"),
            "mode": summary.get("mode"),
            "output_dir": str(config.output_dir),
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
    if summary.get("checkpoint_used"):
        print(f"Checkpoint: {summary['checkpoint_path']}")
        print(
            "Checkpoint track ID: "
            f"{summary['checkpoint_last_track_id']} "
            f"(started at {summary['checkpoint_start_track_id']})"
        )
        print(
            "Tracks skipped by checkpoint: "
            f"{summary['checkpoint_skipped_tracks']}"
        )
        if summary.get("checkpoint_seeded_from_table"):
            note = (
                " (inferred only; dry-run did not create it)"
                if summary["mode"] == "dry-run"
                else " (initialized from the cover-art table)"
            )
            print(f"Checkpoint seed: latest table track ID{note}")
    print(f"Stored output files scanned: {summary['output_files_scanned']}")
    print(f"Stored recordings indexed: {summary['output_recordings_indexed']}")
    print(f"Target tracks: {summary['target_tracks']}")
    print(f"Selected target tracks: {summary['selected_tracks']}")
    print(f"Tracks resolved from stored output: {summary['output_index_tracks']}")
    print(
        "MusicBrainz fallback tracks: "
        f"{summary['musicbrainz_fallback_tracks']}"
    )
    print(f"Release title groups: {summary['title_groups']}")
    print(f"Groups with cover: {summary['title_groups_with_cover']}")
    print(
        "Groups without cover (saved without images): "
        f"{summary['title_groups_without_cover']}"
    )
    print(f"CAA requests: {summary['caa_requests']}")
    print(f"CAA failures: {summary['caa_failures']}")
    print(f"Written tracks: {summary['written_tracks']}")
    print(f"Written cover-art rows: {summary['written_rows']}")
    if summary.get("deleted_rows"):
        print(f"Deleted existing cover-art rows: {summary['deleted_rows']}")
    if summary.get("failed_tracks"):
        print(f"Failed tracks: {summary['failed_tracks']}")
    if summary.get("requested_targets_missing"):
        print(
            "Requested target IDs without a track: "
            f"{summary['requested_targets_missing']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the cover-art migration CLI."""
    args = parse_args(argv)

    error = _validate_args(args)
    if error is not None:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    try:
        config = _resolve_config(args)
        _configure_logging(config.log_level)
        config.validate_database_config()
    except MigrationConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.init_db:
        try:
            return _init_db(config)
        except (MigrationConfigError, CoverArtDatabaseError) as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2

    started_at = datetime.now(timezone.utc).isoformat()
    try:
        exit_code, summary = _run(config, args)
    except (
        MigrationConfigError,
        CoverArtCheckpointError,
        MigrationDatabaseError,
        CoverArtDatabaseError,
        CoverArtSourceError,
        OutputIndexError,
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
