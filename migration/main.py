"""CLI orchestration for the external music identification PoC.

The workflow processes one track at a time: select from SQLite, download one
temporary audio file via the existing Navidrome client, fingerprint it, query
AcoustID and MusicBrainz, optionally persist the transformed track to
PostgreSQL, export JSON, and clean up the audio in ``finally``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import uuid
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from lib_manager import (
    NavidromeAPIError,
    NavidromeAuthenticationError,
    NavidromeClient,
    NavidromeConfigError,
    NavidromeDownloadError,
    NavidromeNetworkError,
)

from .checkpoint import (
    CheckpointError,
    CheckpointSelection,
    CheckpointStore,
    open_checkpoint,
)
from .config import (
    MigrationConfigError,
    PoCConfig,
    load_config,
    project_path,
)
from .embeddings import encode_embedding
from .fingerprint import FingerprintError, fingerprint_file
from .metadata_provider import (
    APIConfigError,
    APIError,
    AcoustIDClient,
    MusicBrainzClient,
    distinct_recording_mbids,
)
from .models import IdentificationResult
from .postgres import (
    MigrationDatabaseError,
    connect_database,
    ensure_schema,
    initialize_database,
    persist_track,
)
from .track_selector import TrackSelectionError, iter_tracks
from .transform import transform_track


logger = logging.getLogger(__name__)

SELECTION_BATCH_SIZE = 100


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the migration runner."""
    parser = argparse.ArgumentParser(
        prog="python -m migration",
        description=(
            "Download Navidrome tracks, fingerprint/identify them, and "
            "optionally migrate matched metadata to PostgreSQL."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("full", "test"),
        default="full",
        help="Run mode: full processes all eligible tracks; test applies a small cap.",
    )
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=None,
        help=(
            "Maximum number of tracks to process. In full mode 0/unset means "
            "unlimited; in test mode 0/unset uses MIGRATION_TEST_MAX_TRACKS."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Deprecated alias for --max-tracks.",
    )
    parser.add_argument(
        "--track-ids",
        nargs="+",
        metavar="ID",
        help="Explicit Navidrome track IDs; overrides --max-tracks.",
    )
    parser.add_argument(
        "--select-only",
        action="store_true",
        help="Print selected track metadata without downloading or API calls.",
    )
    parser.add_argument(
        "--init-db",
        action="store_true",
        help="Create the PostgreSQL migration schema and exit.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Persist transformed tracks to PostgreSQL and use the checkpoint.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Explicitly disable PostgreSQL writes and checkpointing (the default).",
    )
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument(
        "--checkpoint",
        default=None,
        help="Override the local SQLite resume checkpoint path (requires --apply).",
    )
    checkpoint_group.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable reading/writing the local checkpoint (requires --apply).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Override MIGRATION_OUTPUT_DIR for this run.",
    )
    parser.add_argument(
        "--fpcalc",
        default=None,
        help="Override MIGRATION_FPCALC_BINARY for this run.",
    )
    parser.add_argument(
        "--log-level",
        default=None,
        help="Override MIGRATION_LOG_LEVEL for this run.",
    )
    return parser.parse_args(argv)


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, str(level_name).upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        force=True,
    )


def _resolve_fpcalc(binary: str) -> str:
    candidate = project_path(binary)
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(binary)
    if found:
        return found
    raise MigrationConfigError(
        f"Missing fpcalc binary {binary!r}; install Chromaprint or set MIGRATION_FPCALC_BINARY"
    )


def _embedding_model_version(config: PoCConfig) -> int:
    try:
        value = int(config.embedding_model_version)
    except ValueError as exc:
        raise MigrationConfigError(
            "MIGRATION_EMBED_MODEL_VERSION must be an integer, got "
            f"{config.embedding_model_version!r}"
        ) from exc
    if not 1 <= value <= 32767:
        raise MigrationConfigError(
            "MIGRATION_EMBED_MODEL_VERSION must be between 1 and 32767"
        )
    return value


def _resolve_max_tracks(args: argparse.Namespace, config: PoCConfig) -> int:
    if args.max_tracks is not None and args.limit is not None:
        raise MigrationConfigError("--max-tracks and --limit are mutually exclusive")
    value = args.max_tracks if args.max_tracks is not None else args.limit
    if value is None:
        value = config.max_tracks_per_run
    if value < 0:
        raise MigrationConfigError("--max-tracks must be >= 0")
    if args.mode == "test" and value <= 0:
        value = config.test_max_tracks
    return value


def _error_text(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _error_code(exc: BaseException, stage: str | None = None) -> str:
    if isinstance(exc, NavidromeDownloadError):
        return "download_failed"
    if isinstance(exc, NavidromeAuthenticationError):
        return "auth_error"
    if isinstance(exc, NavidromeNetworkError):
        return "network_error"
    if isinstance(exc, NavidromeAPIError):
        return "navidrome_error"
    if isinstance(exc, MigrationDatabaseError):
        return "postgres_error"
    if isinstance(exc, FingerprintError):
        return "fingerprint_failed"
    if isinstance(exc, APIConfigError):
        return "api_config_error"
    if isinstance(exc, APIError):
        if stage == "acoustid":
            return "acoustid_error"
        if stage == "musicbrainz":
            return "musicbrainz_error"
        return "api_error"
    if isinstance(exc, MigrationConfigError):
        return "config_error"
    if isinstance(exc, CheckpointError):
        return "checkpoint_error"
    return "unknown_error"


def _serialize_track_result(
    result: IdentificationResult,
    migration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "source_track": result.source_track.to_dict(),
        "audio": {"inspection": result.audio_inspection or {}},
        "fingerprint": result.fingerprint.to_dict() if result.fingerprint else None,
        "acoustid": asdict(result.acoustid) if result.acoustid else None,
        "musicbrainz": asdict(result.musicbrainz) if result.musicbrainz else None,
        "status": result.status,
        "error": result.error,
        "reason": result.reason,
    }
    if migration is not None:
        payload["migration"] = migration
    return payload


def _write_output(output_dir: str | os.PathLike[str], payload: dict[str, Any]) -> str:
    directory = project_path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    selection_mode = str(payload["run"]["selection_mode"])
    count = int(payload["summary"]["selected"])
    path = directory / f"poc-{timestamp}-{selection_mode}-{count}.json"
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return str(path)


def _print_summary(payload: dict[str, Any], output_path: str) -> None:
    summary = payload["summary"]
    print(
        f"Processed {summary['processed']}/{summary['selected']} track(s): "
        f"{summary['success']} success, {summary['no_match']} no match, "
        f"{summary['failed']} failed."
    )
    if "migrated" in summary:
        print(f"Persisted to PostgreSQL: {summary['migrated']} track(s).")
    if summary.get("stale_recovered"):
        print(f"Recovered stale checkpoint rows: {summary['stale_recovered']}.")
    if summary.get("skipped_checkpointed"):
        print(f"Skipped checkpointed tracks: {summary['skipped_checkpointed']}.")
    if summary.get("skipped_retry_exhausted"):
        print(f"Skipped retry-exhausted tracks: {summary['skipped_retry_exhausted']}.")
    if summary.get("retry_cooldown"):
        print(f"Skipped tracks still in retry cooldown: {summary['retry_cooldown']}.")
    print(
        f"AcoustID matches: {summary['acoustid_matches']}; "
        f"distinct recording MBIDs: {summary['distinct_recording_mbids']}; "
        f"MusicBrainz recordings resolved: {summary['musicbrainz_recordings_resolved']}."
    )
    for item in payload["tracks"]:
        source = item["source_track"]
        acoustid = item.get("acoustid") or {}
        match_count = len(acoustid.get("matches") or [])
        print(
            f"- [{item['status']}] {source['navidrome_id']} "
            f"{source['title']!r} by {source['artist']!r}: {match_count} AcoustID match(es)"
        )
        if item["error"]:
            print(f"    error: {item['error']}")
        if item.get("reason"):
            print(f"    reason: {item['reason']}")
    print(f"Output: {output_path}")


def _build_summary(
    selected: int,
    results: Sequence[IdentificationResult],
    global_failure: bool,
    *,
    mode: str = "full",
    max_tracks: int = 0,
    selection_order: str = "t.id",
    checkpoint_path: str | None = None,
    migrated: int = 0,
    stale_recovered: int = 0,
    skipped_checkpointed: int = 0,
    skipped_retry_exhausted: int = 0,
    retry_cooldown: int = 0,
    retryable_failed: int = 0,
) -> dict[str, Any]:
    acoustid_matches = 0
    distinct_mbids = 0
    mb_recordings = 0
    mb_resolved = 0
    for result in results:
        if result.acoustid is not None:
            matches = list(result.acoustid.matches)
            acoustid_matches += len(matches)
            distinct_mbids += len(distinct_recording_mbids(matches))
        if result.musicbrainz is not None:
            recordings = list(result.musicbrainz.recordings)
            mb_recordings += len(recordings)
            mb_resolved += sum(
                1 for recording in recordings if recording.error is None and recording.raw_response
            )

    success = sum(1 for result in results if result.status == "success")
    no_match = sum(1 for result in results if result.status == "no_match")
    return {
        "mode": mode,
        "max_tracks": max_tracks,
        "selection_order": selection_order,
        "checkpoint_path": checkpoint_path,
        "selected": selected,
        "processed": len(results),
        "success": success,
        "no_match": no_match,
        "failed": len(results) - success - no_match,
        "migrated": migrated,
        "stale_recovered": stale_recovered,
        "skipped_checkpointed": skipped_checkpointed,
        "skipped_retry_exhausted": skipped_retry_exhausted,
        "retry_cooldown": retry_cooldown,
        "retryable_failed": retryable_failed,
        "acoustid_matches": acoustid_matches,
        "distinct_recording_mbids": distinct_mbids,
        "musicbrainz_recordings": mb_recordings,
        "musicbrainz_recordings_resolved": mb_resolved,
        "global_failure": global_failure,
    }


def _cleanup_track_artifacts(
    client: NavidromeClient,
    download_path: str | None,
    run_dir: Any,
) -> None:
    if download_path:
        try:
            client.cleanup_temp_file(download_path)
        except Exception as exc:  # cleanup must not hide the primary error
            logger.warning("Failed to clean downloaded file %s: %s", download_path, exc)
    if run_dir is not None and run_dir.exists():
        try:
            shutil.rmtree(run_dir)
        except OSError as exc:
            logger.warning("Failed to remove temporary run directory %s: %s", run_dir, exc)


def _resolve_checkpoint_path(
    args: argparse.Namespace, config: PoCConfig
) -> Path | None:
    if args.no_checkpoint:
        return None
    if args.checkpoint:
        return project_path(args.checkpoint)
    return config.checkpoint_path


def _legacy_checkpoint_path(config: PoCConfig) -> Path:
    return config.temp_dir / "migration_checkpoint.jsonl"


def _safe_checkpoint_call(description: str, callback: Any, *args: Any, **kwargs: Any) -> None:
    """Checkpoint updates are best-effort and must not change a track outcome."""
    try:
        callback(*args, **kwargs)
    except Exception as exc:
        logger.warning("Unable to update checkpoint while %s: %s", description, exc)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the migration workflow and return a process exit code."""
    args = parse_args(argv)
    try:
        config: PoCConfig = load_config()
    except MigrationConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    if args.output_dir:
        config = replace(config, output_dir=project_path(args.output_dir))
    if args.fpcalc:
        config = replace(config, fpcalc_binary=args.fpcalc)
    if args.log_level:
        config = replace(config, log_level=args.log_level.upper())
    _configure_logging(config.log_level)

    if args.apply and args.dry_run:
        print("Configuration error: --apply and --dry-run are mutually exclusive", file=sys.stderr)
        return 2
    if args.select_only and args.apply:
        print("Configuration error: --select-only cannot be combined with --apply", file=sys.stderr)
        return 2
    if args.init_db and (args.apply or args.dry_run or args.select_only):
        print(
            "Configuration error: --init-db cannot be combined with "
            "--apply, --dry-run, or --select-only",
            file=sys.stderr,
        )
        return 2
    if (args.checkpoint or args.no_checkpoint) and not args.apply:
        print(
            "Configuration error: checkpoint options require --apply",
            file=sys.stderr,
        )
        return 2

    try:
        max_tracks = _resolve_max_tracks(args, config)
    except MigrationConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.init_db:
        try:
            config.validate_database_config()
            created = initialize_database(config.database_url)  # type: ignore[arg-type]
        except (MigrationConfigError, MigrationDatabaseError) as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
        print(
            "PostgreSQL migration schema initialized."
            if created
            else "PostgreSQL migration schema already present."
        )
        return 0

    checkpoint_path = _resolve_checkpoint_path(args, config) if args.apply else None

    if args.select_only:
        try:
            if not config.source_db_path.is_file():
                raise MigrationConfigError(
                    f"Source database does not exist: {config.source_db_path}"
                )
            tracks = list(
                iter_tracks(
                    config.source_db_path,
                    limit=max_tracks,
                    track_ids=args.track_ids,
                    embedding_model_name=config.embedding_model_name,
                    embedding_model_version=config.embedding_model_version,
                    embedding_dim=config.embedding_dim,
                    batch_size=SELECTION_BATCH_SIZE,
                )
            )
        except (MigrationConfigError, TrackSelectionError) as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
        print(json.dumps([track.to_dict() for track in tracks], indent=2, ensure_ascii=False))
        return 0

    fpcalc_binary: str | None = None
    embedding_model_version: int | None = None
    try:
        config.validate_api_config()
        fpcalc_binary = _resolve_fpcalc(config.fpcalc_binary)
        config.temp_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        # NavidromeClient resolves SONGANALYSER_TEMP_DIR at construction time.
        os.environ["SONGANALYSER_TEMP_DIR"] = str(config.temp_dir)
        if args.apply:
            config.validate_database_config()
            embedding_model_version = _embedding_model_version(config)
    except (MigrationConfigError, OSError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    db_connection: Any = None
    checkpoint: CheckpointStore | None = None
    checkpoint_state = CheckpointSelection((), 0, 0, 0, 0)
    stale_recovered = 0
    client: NavidromeClient | None = None
    results: list[IdentificationResult] = []
    migration_notes: list[dict[str, Any]] = []
    global_failure = False
    selected = 0
    started_at = datetime.now(timezone.utc).isoformat()
    mode = "apply" if args.apply else "dry-run"
    exit_code = 0

    try:
        if args.apply:
            try:
                db_connection = connect_database(config.database_url)  # type: ignore[arg-type]
                ensure_schema(db_connection)
                if checkpoint_path is not None:
                    checkpoint = open_checkpoint(
                        checkpoint_path,
                        legacy_jsonl_path=_legacy_checkpoint_path(config),
                    )
                    stale_recovered = checkpoint.recover_stale_processing(
                        config.checkpoint_stale_seconds
                    )
                    checkpoint_state = checkpoint.selection_state(
                        max_retries=config.checkpoint_max_retries
                    )
                    if args.track_ids:
                        # Explicit IDs ignore resume state but still update the checkpoint.
                        checkpoint_state = CheckpointSelection((), 0, 0, 0, 0)
                    if stale_recovered:
                        logger.info(
                            "Recovered %d stale PROCESSING checkpoint row(s)",
                            stale_recovered,
                        )
            except (MigrationConfigError, MigrationDatabaseError, CheckpointError) as exc:
                print(f"Configuration error: {exc}", file=sys.stderr)
                return 2

        if not config.source_db_path.is_file():
            print(
                f"Configuration error: Source database does not exist: {config.source_db_path}",
                file=sys.stderr,
            )
            return 2

        try:
            client = NavidromeClient()
            client.test_connection()
        except (
            NavidromeConfigError,
            NavidromeAuthenticationError,
            NavidromeAPIError,
            NavidromeNetworkError,
        ) as exc:
            print(f"Navidrome preflight failed: {exc}", file=sys.stderr)
            return 2

        try:
            acoustid_client = AcoustIDClient(
                config.acoustid_api_key,
                user_key=config.acoustid_user_key,
                meta=config.acoustid_meta,
                delay_seconds=config.acoustid_delay_seconds,
                timeout_seconds=config.acoustid_timeout_seconds,
                max_retries=config.acoustid_max_retries,
                backoff_seconds=config.acoustid_retry_backoff_seconds,
            )
            musicbrainz_client = MusicBrainzClient(
                config.musicbrainz_user_agent,
                config.musicbrainz_contact,
                recording_includes=config.musicbrainz_recording_includes,
                artist_includes=config.musicbrainz_artist_includes,
                delay_seconds=config.musicbrainz_delay_seconds,
                timeout_seconds=config.request_timeout_seconds,
                max_retries=config.max_retries,
                backoff_seconds=config.retry_backoff_seconds,
            )
        except APIConfigError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2

        try:
            track_iterator = iter_tracks(
                config.source_db_path,
                limit=max_tracks,
                track_ids=args.track_ids,
                embedding_model_name=config.embedding_model_name,
                embedding_model_version=config.embedding_model_version,
                embedding_dim=config.embedding_dim,
                exclude_navidrome_ids=checkpoint_state.excluded_ids,
                batch_size=SELECTION_BATCH_SIZE,
            )
            excluded_ids = set(checkpoint_state.excluded_ids)
            for track in track_iterator:
                if track.navidrome_id in excluded_ids:
                    continue
                selected += 1
                result = IdentificationResult(
                    source_track=track,
                    fingerprint=None,
                    acoustid=None,
                    musicbrainz=None,
                    status="failed",
                    error=None,
                )
                migration_note: dict[str, Any] = {
                    "mode": mode,
                    "status": "processing",
                }
                download_path: str | None = None
                run_dir: Any = None
                stage = "download"

                if checkpoint is not None:
                    _safe_checkpoint_call(
                        "marking processing",
                        checkpoint.mark_processing,
                        track.navidrome_id,
                        track.local_id,
                    )

                try:
                    safe_id = "".join(
                        char if char.isalnum() or char in "-_" else "_"
                        for char in track.navidrome_id
                    )[:80] or "track"
                    run_dir = client.temp_dir / "migration" / f"{safe_id}-{uuid.uuid4().hex[:8]}"
                    run_dir.mkdir(parents=True, exist_ok=False)

                    download_path = client.download_track(
                        track.download_payload(),
                        temp_dir=run_dir,
                        format=config.download_format,
                        max_bitrate=config.download_max_bitrate,
                        use_download_endpoint=config.use_download_endpoint,
                    )
                    inspection = client.inspect_audio_file(download_path)
                    result.audio_inspection = inspection
                    if inspection.get("exists") is False or inspection.get("valid") is False:
                        raise RuntimeError(f"Downloaded audio is invalid: {download_path}")

                    stage = "fingerprint"
                    fingerprint = fingerprint_file(
                        download_path,
                        fpcalc_binary=fpcalc_binary,
                        timeout_seconds=config.fingerprint_timeout_seconds,
                    )
                    result.fingerprint = fingerprint

                    stage = "acoustid"
                    acoustid_result = acoustid_client.lookup(
                        fingerprint.value, fingerprint.duration_seconds
                    )
                    result.acoustid = acoustid_result

                    recording_mbids = distinct_recording_mbids(acoustid_result.matches)
                    stage = "musicbrainz"
                    result.musicbrainz = musicbrainz_client.lookup_recordings(recording_mbids)
                    if not acoustid_result.matches:
                        logger.info(
                            "Track %s had no AcoustID matches; MusicBrainz output will be empty",
                            track.navidrome_id,
                        )

                    transform_result = transform_track(
                        track, acoustid_result, result.musicbrainz
                    )
                    if transform_result.status != "ready" or transform_result.payload is None:
                        result.status = "no_match"
                        result.reason = transform_result.reason
                        migration_note.update(
                            status="no_match", reason=transform_result.reason
                        )
                        if checkpoint is not None:
                            _safe_checkpoint_call(
                                "marking no-match",
                                checkpoint.mark_no_match,
                                track.navidrome_id,
                                transform_result.reason,
                                track.local_id,
                            )
                    else:
                        transformed = transform_result.payload
                        if track.embedding_blob is None:
                            raise RuntimeError(
                                "Selected track is missing its pooled embedding blob"
                            )
                        encoded = encode_embedding(
                            track.embedding_blob,
                            dim=track.embedding_dim or config.embedding_dim,
                        )
                        if args.apply:
                            assert db_connection is not None
                            assert embedding_model_version is not None
                            db_track_id = persist_track(
                                db_connection,
                                transformed,
                                encoded,
                                model_version=embedding_model_version,
                            )
                            migration_note.update(
                                status="persisted",
                                primary_mbid=transformed.primary_mbid,
                                track_id=db_track_id,
                            )
                            if checkpoint is not None:
                                _safe_checkpoint_call(
                                    "marking migrated",
                                    checkpoint.mark_migrated,
                                    track.navidrome_id,
                                    transformed.primary_mbid,
                                    track.local_id,
                                )
                        else:
                            migration_note.update(
                                status="ready",
                                primary_mbid=transformed.primary_mbid,
                            )
                        result.status = "success"
                except (
                    APIConfigError,
                    CheckpointError,
                    MigrationConfigError,
                    MigrationDatabaseError,
                    NavidromeAuthenticationError,
                    NavidromeConfigError,
                ) as exc:
                    result.error = _error_text(exc)
                    migration_note.update(status="failed", error=result.error)
                    logger.error(
                        "Global failure while processing %s: %s", track.navidrome_id, exc
                    )
                    global_failure = True
                    if checkpoint is not None:
                        _safe_checkpoint_call(
                            "resetting failed track",
                            checkpoint.reset_pending,
                            track.navidrome_id,
                        )
                except Exception as exc:
                    result.error = _error_text(exc)
                    migration_note.update(status="failed", error=result.error)
                    logger.warning("Track %s failed: %s", track.navidrome_id, exc)
                    if checkpoint is not None:
                        _safe_checkpoint_call(
                            "recording failure",
                            checkpoint.mark_failed,
                            track.navidrome_id,
                            result.error,
                            config.checkpoint_retry_delay_seconds,
                            error_code=_error_code(exc, stage),
                            local_track_id=track.local_id,
                        )
                finally:
                    assert client is not None
                    _cleanup_track_artifacts(client, download_path, run_dir)

                results.append(result)
                migration_notes.append(migration_note)
                if global_failure:
                    break
        except TrackSelectionError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            exit_code = 2
    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:  # closing the session must not crash reporting
                logger.warning("Failed to close Navidrome client: %s", exc)
        if checkpoint is not None:
            try:
                checkpoint.close()
            except Exception as exc:
                logger.warning("Failed to close checkpoint: %s", exc)
        if db_connection is not None:
            try:
                db_connection.close()
            except Exception as exc:
                logger.warning("Failed to close PostgreSQL connection: %s", exc)

    if exit_code != 0:
        return exit_code

    migrated = sum(
        1 for note in migration_notes if note.get("status") == "persisted"
    )
    payload = {
        "run": {
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "run_mode": args.mode,
            "mode": mode,
            "max_tracks": max_tracks,
            "selection_mode": "explicit" if args.track_ids else "ordered",
            "selection_order": "t.id",
            "track_ids": args.track_ids or [],
            "source_db": str(config.source_db_path),
            "temp_dir": str(config.temp_dir),
            "output_dir": str(config.output_dir),
            "fpcalc_binary": fpcalc_binary,
            "acoustid_meta": config.acoustid_meta,
            "musicbrainz_recording_includes": config.musicbrainz_recording_includes,
            "musicbrainz_artist_includes": config.musicbrainz_artist_includes,
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
            "checkpoint_enabled": checkpoint is not None,
            "embedding_model_version": embedding_model_version,
        },
        "summary": _build_summary(
            selected,
            results,
            global_failure,
            mode=args.mode,
            max_tracks=max_tracks,
            selection_order="t.id",
            checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
            migrated=migrated,
            stale_recovered=stale_recovered,
            skipped_checkpointed=checkpoint_state.terminal,
            skipped_retry_exhausted=checkpoint_state.retry_exhausted,
            retry_cooldown=checkpoint_state.cooldown,
            retryable_failed=checkpoint_state.retryable,
        ),
        "tracks": [
            _serialize_track_result(result, note)
            for result, note in zip(results, migration_notes)
        ],
    }
    output_path = _write_output(config.output_dir, payload)
    _print_summary(payload, output_path)

    if global_failure:
        return 2
    return 1 if payload["summary"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
