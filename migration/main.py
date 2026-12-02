"""CLI orchestration for the external music identification PoC.

The workflow processes one track at a time: select from SQLite, download one
temporary audio file via the existing Navidrome client, fingerprint it, query
AcoustID and MusicBrainz, export JSON, and clean up the audio in ``finally``.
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
from typing import Any, Sequence

from lib_manager import (
    NavidromeAPIError,
    NavidromeAuthenticationError,
    NavidromeClient,
    NavidromeConfigError,
    NavidromeNetworkError,
)

from .config import (
    MigrationConfigError,
    PoCConfig,
    load_config,
    project_path,
)
from .fingerprint import fingerprint_file
from .metadata_provider import (
    APIConfigError,
    AcoustIDClient,
    MusicBrainzClient,
    distinct_recording_mbids,
)
from .models import IdentificationResult
from .track_selector import TrackSelectionError, select_tracks


logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the PoC."""
    parser = argparse.ArgumentParser(
        prog="python -m migration",
        description=(
            "PoC: download a few Navidrome tracks, fingerprint them, query "
            "AcoustID/MusicBrainz, and export raw responses to JSON."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of random tracks to process (default: 5).",
    )
    parser.add_argument(
        "--track-ids",
        nargs="+",
        metavar="ID",
        help="Explicit Navidrome track IDs; overrides --limit and --seed.",
    )
    parser.add_argument(
        "--select-only",
        action="store_true",
        help="Print selected track metadata without downloading or API calls.",
    )
    parser.add_argument(
        "--seed",
        default=None,
        help="Seed for deterministic random selection.",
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


def _error_text(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _serialize_track_result(result: IdentificationResult) -> dict[str, Any]:
    return {
        "source_track": asdict(result.source_track),
        "audio": {"inspection": result.audio_inspection or {}},
        "fingerprint": result.fingerprint.to_dict() if result.fingerprint else None,
        "acoustid": asdict(result.acoustid) if result.acoustid else None,
        "musicbrainz": asdict(result.musicbrainz) if result.musicbrainz else None,
        "status": result.status,
        "error": result.error,
        "reason": result.reason,
    }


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
    tracks: Sequence[Any],
    results: Sequence[IdentificationResult],
    global_failure: bool,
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
        "selected": len(tracks),
        "processed": len(results),
        "success": success,
        "no_match": no_match,
        "failed": len(results) - success - no_match,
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run the PoC and return a process exit code."""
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

    try:
        if not config.source_db_path.is_file():
            raise MigrationConfigError(f"Source database does not exist: {config.source_db_path}")
        tracks = select_tracks(
            config.source_db_path,
            limit=args.limit,
            track_ids=args.track_ids,
            seed=args.seed,
        )
    except (MigrationConfigError, TrackSelectionError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.select_only:
        print(json.dumps([asdict(track) for track in tracks], indent=2, ensure_ascii=False))
        return 0

    try:
        config.validate_api_config()
        fpcalc_binary = _resolve_fpcalc(config.fpcalc_binary)
        config.temp_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir.mkdir(parents=True, exist_ok=True)
        # NavidromeClient resolves SONGANALYSER_TEMP_DIR at construction time.
        os.environ["SONGANALYSER_TEMP_DIR"] = str(config.temp_dir)
    except (MigrationConfigError, OSError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    client: NavidromeClient | None = None
    results: list[IdentificationResult] = []
    global_failure = False
    started_at = datetime.now(timezone.utc).isoformat()

    try:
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

        for track in tracks:
            result = IdentificationResult(
                source_track=track,
                fingerprint=None,
                acoustid=None,
                musicbrainz=None,
                status="failed",
                error=None,
            )
            download_path: str | None = None
            run_dir: Any = None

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

                fingerprint = fingerprint_file(
                    download_path,
                    fpcalc_binary=fpcalc_binary,
                    timeout_seconds=config.fingerprint_timeout_seconds,
                )
                result.fingerprint = fingerprint

                acoustid_result = acoustid_client.lookup(fingerprint.value, fingerprint.duration_seconds)
                result.acoustid = acoustid_result

                recording_mbids = distinct_recording_mbids(acoustid_result.matches)
                result.musicbrainz = musicbrainz_client.lookup_recordings(recording_mbids)
                if acoustid_result.matches:
                    result.status = "success"
                else:
                    result.status = "no_match"
                    result.reason = "no_acoustid_matches"
                    logger.info(
                        "Track %s had no AcoustID matches; MusicBrainz output will be empty",
                        track.navidrome_id,
                    )
            except (
                APIConfigError,
                MigrationConfigError,
                NavidromeAuthenticationError,
                NavidromeConfigError,
            ) as exc:
                result.error = _error_text(exc)
                logger.error("Global failure while processing %s: %s", track.navidrome_id, exc)
                global_failure = True
            except Exception as exc:
                result.error = _error_text(exc)
                logger.warning("Track %s failed: %s", track.navidrome_id, exc)
            finally:
                assert client is not None
                _cleanup_track_artifacts(client, download_path, run_dir)

            results.append(result)
            if global_failure:
                break
    finally:
        if client is not None:
            try:
                client.close()
            except Exception as exc:  # closing the session must not crash reporting
                logger.warning("Failed to close Navidrome client: %s", exc)

    payload = {
        "run": {
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "selection_mode": "explicit" if args.track_ids else "random",
            "limit": args.limit,
            "track_ids": args.track_ids or [],
            "seed": args.seed,
            "source_db": str(config.source_db_path),
            "temp_dir": str(config.temp_dir),
            "output_dir": str(config.output_dir),
            "fpcalc_binary": fpcalc_binary,
            "acoustid_meta": config.acoustid_meta,
            "musicbrainz_recording_includes": config.musicbrainz_recording_includes,
            "musicbrainz_artist_includes": config.musicbrainz_artist_includes,
        },
        "summary": _build_summary(tracks, results, global_failure),
        "tracks": [_serialize_track_result(result) for result in results],
    }
    output_path = _write_output(config.output_dir, payload)
    _print_summary(payload, output_path)

    if global_failure:
        return 2
    return 1 if payload["summary"]["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
