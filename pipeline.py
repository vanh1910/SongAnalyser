"""SongAnalyser processing pipeline.

Phase A (implemented) handles initialization: configuration, database setup,
stale-job recovery, model preflight, Navidrome connectivity, temporary
workspace preparation, and an optional synthetic-audio inference smoke test.

Phase B (implemented) synchronizes album and track metadata from Navidrome
into SQLite, failing per album instead of aborting the whole run.

Phase C (implemented) selects eligible tracks in bounded batches: PENDING,
cooldown-eligible FAILED, retry-cap enforcement, and an optional repair pass
for COMPLETED tracks missing embeddings for the current model version.

Phase D (implemented) processes one track at a time: download, audio
preparation, isolated inference, output validation, persistence, status
lifecycle, and temporary-file cleanup.

Phases E/F (implemented) provide per-track failure isolation, graceful
SIGTERM/`Ctrl-C` shutdown that resets the in-flight track, stale workspace
recovery at startup, and a final run summary.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
import wave
from array import array
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from db_manager import DatabaseManager, TrackStatus
from lib_manager import (
    NavidromeAPIError,
    NavidromeAuthenticationError,
    NavidromeClient,
    NavidromeConfigError,
    NavidromeDownloadError,
    NavidromeNetworkError,
)
from pipeline_config import PipelineConfig

LOGGER = logging.getLogger("songanalyser.pipeline")

EMBEDDING_DIM = 1280
GENRE_CLASSES = 400
SMOKE_TEST_SECONDS = 10.0
SMOKE_TEST_FREQUENCY = 440.0
OUTPUT_TAIL_LIMIT = 2000
SYNC_LOG_EVERY = 25
MAX_SELECTION_WINDOW = 2000
MAX_ERROR_MESSAGE = 2000
AUDIO_PREP_TIMEOUT_SECONDS = 300
MIN_STALE_WORKSPACE_SECONDS = 3600

EXIT_OK = 0
EXIT_UNEXPECTED = 1
EXIT_CONFIG = 2
EXIT_AUTH = 3


class PipelineInitializationError(RuntimeError):
    """Raised when the pipeline cannot start safely."""


class TrackProcessingError(RuntimeError):
    """Raised when a single track fails with an explicit error code."""

    def __init__(self, error_code: str, message: str) -> None:
        super().__init__(message)
        self.error_code = error_code


@dataclass(frozen=True)
class WorkerResult:
    success: bool
    exit_code: int | None
    embedding_path: Path | None
    genre_path: Path | None
    payload: dict[str, Any] | None
    stdout: str
    stderr: str
    duration_seconds: float
    error: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class PipelineRuntime:
    config: PipelineConfig
    db: DatabaseManager
    client: NavidromeClient
    temp_root: Path
    recovered_tracks: int


@dataclass(frozen=True)
class SyncSummary:
    albums_synced: int
    tracks_synced: int
    albums_failed: int
    albums_skipped: int
    duration_seconds: float


@dataclass
class SelectionStats:
    selected_primary: int = 0
    selected_repair: int = 0
    skipped_retry_exhausted: int = 0

    @property
    def selected(self) -> int:
        return self.selected_primary + self.selected_repair


@dataclass(frozen=True)
class TrackOutcome:
    track_id: int
    navidrome_track_id: str
    success: bool
    error_code: str | None = None
    error_message: str | None = None
    duration_seconds: float = 0.0


@dataclass
class ProcessingStats:
    attempted: int = 0
    completed: int = 0
    failed: int = 0
    repaired: int = 0
    duration_seconds: float = 0.0


def _tail(value: str | bytes | None, limit: int = OUTPUT_TAIL_LIMIT) -> str:
    if value is None:
        return ""
    text = value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
    text = text.strip()
    return text[-limit:] if len(text) > limit else text


def _import_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise PipelineInitializationError(
            "numpy is required to validate inference outputs. Install it with: pip install numpy"
        ) from exc
    return np


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SongAnalyser processing pipeline")
    parser.add_argument("--mode", choices=("full", "test"), default="full")
    parser.add_argument(
        "--max-tracks",
        type=int,
        default=None,
        help="Maximum tracks to process this run (0 or omitted: use configuration).",
    )
    parser.add_argument("--no-genre", action="store_true", help="Disable genre prediction.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip Navidrome metadata sync.")
    parser.add_argument("--skip-smoke-test", action="store_true", help="Skip the synthetic-audio smoke test.")
    parser.add_argument(
        "--repair-missing",
        action="store_true",
        help="Also reprocess COMPLETED tracks missing embeddings for the current model version.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Override the configured log level.",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> PipelineConfig:
    config = PipelineConfig.from_env(
        mode=args.mode,
        max_tracks_override=args.max_tracks,
        enable_genre_override=False if args.no_genre else None,
    )
    if config.mode == "test" and config.max_tracks_per_run <= 0:
        config = replace(config, max_tracks_per_run=config.test_mode_max_tracks)
    return config


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _load_genre_labels(path: Path) -> list[str]:
    """Load the 400 class labels from Essentia metadata or a plain JSON list."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PipelineInitializationError(f"Unable to read genre labels file: {path}") from exc

    labels = payload.get("classes") if isinstance(payload, dict) else payload
    if not isinstance(labels, list) or len(labels) != GENRE_CLASSES:
        raise PipelineInitializationError(
            f"Genre labels file must contain {GENRE_CLASSES} labels: {path}"
        )
    return [str(label) for label in labels]


def preflight_models(config: PipelineConfig) -> None:
    """Fail fast when required model or worker files are unavailable."""
    missing: list[str] = []

    if not config.effnet_model_path.is_file():
        missing.append(f"embedding model: {config.effnet_model_path}")

    if config.enable_genre:
        if not config.genre_model_path.is_file():
            missing.append(f"genre model: {config.genre_model_path}")
        if not config.genre_labels_path.is_file():
            missing.append(f"genre labels: {config.genre_labels_path}")

    if not config.worker_script_path.is_file():
        missing.append(f"inference worker: {config.worker_script_path}")

    if missing:
        details = "\n".join(f"  - {item}" for item in missing)
        raise PipelineInitializationError(
            "Missing required file(s):\n"
            f"{details}\n"
            "Download Essentia models from https://essentia.upf.edu/models/ and set "
            "SONGANALYSER_MODEL_DIR to their directory."
        )

    if config.enable_genre:
        _load_genre_labels(config.genre_labels_path)


def sync_library(config: PipelineConfig, db: DatabaseManager, client: NavidromeClient) -> SyncSummary:
    """Synchronize Navidrome album/track metadata into SQLite, per-album isolated."""
    started = time.perf_counter()
    albums = client.get_all_albums()
    LOGGER.info("Retrieved %d album(s) from Navidrome", len(albums))

    seen_album_ids: set[str] = set()
    albums_synced = 0
    tracks_synced = 0
    albums_failed = 0
    albums_skipped = 0

    for index, album in enumerate(albums, start=1):
        album_id = str(album.get("id") or "").strip()
        album_name = album.get("name") or "<unnamed>"

        if not album_id:
            albums_skipped += 1
            LOGGER.warning("Skipping album without a Navidrome id: %s", album_name)
            continue
        if album_id in seen_album_ids:
            albums_skipped += 1
            LOGGER.debug("Skipping duplicate album entry: %s (%s)", album_id, album_name)
            continue
        seen_album_ids.add(album_id)

        try:
            db.upsert_album(album)
            tracks = client.get_album_tracks(album_id)
            db.upsert_tracks_bulk(tracks)
        except (NavidromeAuthenticationError, NavidromeConfigError):
            raise
        except (NavidromeAPIError, NavidromeNetworkError) as exc:
            albums_failed += 1
            LOGGER.warning("Skipping album %s (%s): %s", album_id, album_name, exc)
            continue
        except Exception:  # keep a single bad album from aborting the sync
            albums_failed += 1
            LOGGER.exception("Failed to synchronize album %s (%s)", album_id, album_name)
            continue

        albums_synced += 1
        tracks_synced += len(tracks)

        if index % SYNC_LOG_EVERY == 0:
            LOGGER.info(
                "Sync progress: %d/%d albums, %d track(s) synchronized",
                index,
                len(albums),
                tracks_synced,
            )

    duration = time.perf_counter() - started
    LOGGER.info(
        "Library sync complete in %.1fs: albums=%d tracks=%d failed_albums=%d skipped_albums=%d",
        duration,
        albums_synced,
        tracks_synced,
        albums_failed,
        albums_skipped,
    )
    return SyncSummary(
        albums_synced=albums_synced,
        tracks_synced=tracks_synced,
        albums_failed=albums_failed,
        albums_skipped=albums_skipped,
        duration_seconds=duration,
    )


def _iter_queue(
    fetch: Callable[[int], list[dict[str, Any]]],
    *,
    batch_size: int,
    skip_ids: set[int],
    predicate: Callable[[dict[str, Any]], bool] | None = None,
) -> Iterator[dict[str, Any]]:
    """Iterate queue rows in growing windows so skipped rows cannot clog the queue.

    Callers are expected to move each yielded track out of the eligible state
    (PROCESSING/COMPLETED/FAILED) as they process it. Rows that stay eligible
    but must not be processed (for example retry-exhausted tracks) are tracked
    in ``skip_ids``; when a fetch window contains nothing new, the window grows
    until it can see past them.
    """
    window = batch_size
    while True:
        batch = fetch(window)
        fresh = [
            track
            for track in batch
            if int(track["id"]) not in skip_ids
            and (predicate is None or predicate(track))
        ]

        if not fresh:
            if len(batch) < window:
                return
            if window >= MAX_SELECTION_WINDOW:
                LOGGER.warning(
                    "Selection window saturated at %d rows with no new candidates; "
                    "remaining tracks are deferred to the next run",
                    window,
                )
                return
            window = min(window * 2, MAX_SELECTION_WINDOW)
            continue

        for track in fresh:
            skip_ids.add(int(track["id"]))
            yield track

        window = batch_size


def iter_eligible_tracks(
    config: PipelineConfig,
    db: DatabaseManager,
    *,
    repair_missing: bool = False,
    stats: SelectionStats | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield tracks eligible for processing, one batch at a time."""
    stats = stats if stats is not None else SelectionStats()
    batch_size = max(1, config.batch_size)
    limit = config.max_tracks_per_run
    skip_ids: set[int] = set()
    emitted = 0

    LOGGER.info(
        "Selecting tracks: batch_size=%d limit=%s repair_missing=%s max_retries=%d",
        batch_size,
        "unlimited" if limit <= 0 else limit,
        repair_missing,
        config.max_retries,
    )

    for track in _iter_queue(
        lambda window: db.get_unprocessed_tracks(limit=window),
        batch_size=batch_size,
        skip_ids=skip_ids,
    ):
        attempts = int(track.get("processing_attempts") or 0)
        if track.get("status") == TrackStatus.FAILED.value and attempts >= config.max_retries:
            stats.skipped_retry_exhausted += 1
            LOGGER.warning(
                "Skipping track %s (%s): retry limit reached (%d/%d)",
                track.get("navidrome_track_id"),
                track.get("title") or "<untitled>",
                attempts,
                config.max_retries,
            )
            continue

        stats.selected_primary += 1
        emitted += 1
        yield track
        if limit > 0 and emitted >= limit:
            return

    if repair_missing:
        for track in _iter_queue(
            lambda window: db.get_tracks_missing_embedding(
                model_name=config.embedding_model_name,
                model_version=config.embedding_model_version,
                embedding_kind="frame",
                limit=window,
            ),
            batch_size=batch_size,
            skip_ids=skip_ids,
            predicate=lambda row: row.get("status") == TrackStatus.COMPLETED.value,
        ):
            stats.selected_repair += 1
            emitted += 1
            yield track
            if limit > 0 and emitted >= limit:
                return

    LOGGER.info(
        "Selection exhausted: primary=%d repair=%d skipped_retry_exhausted=%d",
        stats.selected_primary,
        stats.selected_repair,
        stats.skipped_retry_exhausted,
    )


def _synth_smoke_wav(path: Path) -> None:
    """Write a short mono PCM16 sine wave for an end-to-end worker smoke test."""
    sample_rate = 16000
    frame_count = int(sample_rate * SMOKE_TEST_SECONDS)
    amplitude = 0.25 * 32767
    samples = array(
        "h",
        (
            int(amplitude * math.sin(2 * math.pi * SMOKE_TEST_FREQUENCY * i / sample_rate))
            for i in range(frame_count)
        ),
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())


def _worker_command(
    config: PipelineConfig,
    *,
    audio_path: Path,
    output_dir: Path,
    enable_genre: bool,
) -> tuple[list[str], Path, Path | None, Path]:
    embedding_path = output_dir / "embedding.npy"
    genre_path = output_dir / "genre.npy" if enable_genre else None
    result_path = output_dir / "result.json"

    command = [
        config.worker_python,
        str(config.worker_script_path),
        "--audio-path",
        str(audio_path),
        "--effnet-model",
        str(config.effnet_model_path),
        "--embedding-output",
        str(embedding_path),
        "--result-json",
        str(result_path),
        "--threads",
        str(config.threads),
        "--target-sr",
        str(config.target_sample_rate),
        "--max-seconds",
        str(config.max_seconds),
    ]
    if enable_genre and genre_path is not None:
        command.extend(
            [
                "--genre-model",
                str(config.genre_model_path),
                "--genre-output",
                str(genre_path),
                "--enable-genre",
            ]
        )
    return command, embedding_path, genre_path, result_path


def _read_result_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def run_worker(
    config: PipelineConfig,
    *,
    audio_path: Path,
    output_dir: Path,
    timeout_seconds: int,
    enable_genre: bool,
) -> WorkerResult:
    """Run the isolated Essentia worker and return a structured result."""
    command, embedding_path, genre_path, result_path = _worker_command(
        config,
        audio_path=audio_path,
        output_dir=output_dir,
        enable_genre=enable_genre,
    )
    env = {**os.environ, **config.thread_env()}
    started = time.perf_counter()

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return WorkerResult(
            success=False,
            exit_code=None,
            embedding_path=None,
            genre_path=None,
            payload=None,
            stdout=_tail(exc.stdout),
            stderr=_tail(exc.stderr),
            duration_seconds=time.perf_counter() - started,
            error=f"inference worker timed out after {timeout_seconds}s",
            error_code="inference_timeout",
        )
    except OSError as exc:
        return WorkerResult(
            success=False,
            exit_code=None,
            embedding_path=None,
            genre_path=None,
            payload=None,
            stdout="",
            stderr="",
            duration_seconds=time.perf_counter() - started,
            error=f"failed to launch inference worker: {exc}",
            error_code="worker_launch_failed",
        )

    duration = time.perf_counter() - started
    payload = _read_result_json(result_path)
    stdout = _tail(completed.stdout)
    stderr = _tail(completed.stderr)

    error: str | None = None
    error_code: str | None = None
    if completed.returncode != 0:
        error = (payload or {}).get("error") or stderr or f"worker exited with code {completed.returncode}"
        error_code = "inference_failed"
    elif payload is None:
        error = "inference worker did not produce a readable result file"
        error_code = "inference_failed"
    elif payload.get("success") is not True:
        error = str(payload.get("error") or "inference worker reported failure")
        error_code = "inference_failed"
    elif not embedding_path.is_file() or embedding_path.stat().st_size <= 0:
        error = f"embedding output is missing or empty: {embedding_path}"
        error_code = "invalid_output"
    elif genre_path is not None and (not genre_path.is_file() or genre_path.stat().st_size <= 0):
        error = f"genre output is missing or empty: {genre_path}"
        error_code = "invalid_output"

    if error is not None:
        return WorkerResult(
            success=False,
            exit_code=completed.returncode,
            embedding_path=None,
            genre_path=None,
            payload=payload,
            stdout=stdout,
            stderr=stderr,
            duration_seconds=duration,
            error=error,
            error_code=error_code,
        )

    return WorkerResult(
        success=True,
        exit_code=completed.returncode,
        embedding_path=embedding_path,
        genre_path=genre_path,
        payload=payload,
        stdout=stdout,
        stderr=stderr,
        duration_seconds=duration,
    )


def validate_embedding_file(path: Path) -> Any:
    np = _import_numpy()
    try:
        emb = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise PipelineInitializationError(f"Unable to read embedding output: {path}") from exc

    if emb.ndim != 2 or emb.shape[0] == 0 or emb.shape[1] != EMBEDDING_DIM:
        raise PipelineInitializationError(
            f"Unexpected embedding shape: {emb.shape}, expected (N, {EMBEDDING_DIM})"
        )
    if emb.dtype != np.float32:
        raise PipelineInitializationError(f"Unexpected embedding dtype: {emb.dtype}, expected float32")
    if not np.isfinite(emb).all():
        raise PipelineInitializationError("Embedding output contains non-finite values")
    return emb


def validate_genre_file(path: Path, *, expected_frames: int) -> Any:
    np = _import_numpy()
    try:
        preds = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise PipelineInitializationError(f"Unable to read genre output: {path}") from exc

    if preds.ndim != 2 or preds.shape[1] != GENRE_CLASSES:
        raise PipelineInitializationError(
            f"Unexpected genre prediction shape: {preds.shape}, expected (N, {GENRE_CLASSES})"
        )
    if preds.shape[0] != expected_frames:
        raise PipelineInitializationError(
            f"Genre rows ({preds.shape[0]}) do not match embedding rows ({expected_frames})"
        )
    if preds.dtype != np.float32:
        raise PipelineInitializationError(f"Unexpected genre dtype: {preds.dtype}, expected float32")
    if not np.isfinite(preds).all():
        raise PipelineInitializationError("Genre prediction output contains non-finite values")
    return preds


def _cleanup_artifacts(client: NavidromeClient, paths: list[Path | None], run_dir: Path | None = None) -> None:
    for path in paths:
        if path is None:
            continue
        try:
            client.cleanup_temp_file(path)
        except OSError as exc:  # pragma: no cover - best effort cleanup
            LOGGER.warning("Failed to remove temporary file %s: %s", path, exc)

    if run_dir is not None:
        try:
            run_dir.rmdir()
        except OSError:
            LOGGER.debug("Temporary run directory is not empty: %s", run_dir)


def _cleanup_stale_workspaces(client: NavidromeClient, *, max_age_seconds: int) -> int:
    """Remove per-track run directories left behind by crashed or killed runs."""
    runs_dir = Path(client.temp_dir) / "runs"
    if not runs_dir.is_dir():
        return 0

    cutoff = time.time() - max_age_seconds
    removed = 0

    for entry in runs_dir.iterdir():
        try:
            if not entry.is_dir() or entry.stat().st_mtime > cutoff:
                continue

            files = [path for path in entry.rglob("*") if path.is_file()]
            for path in files:
                client.cleanup_temp_file(path)

            directories = sorted(
                (path for path in entry.rglob("*") if path.is_dir()),
                key=lambda path: len(path.parts),
                reverse=True,
            )
            for directory in directories:
                directory.rmdir()
            entry.rmdir()
            removed += 1
        except OSError as exc:
            LOGGER.warning("Unable to remove stale workspace %s: %s", entry, exc)

    return removed


def _ffmpeg_normalize(config: PipelineConfig, source: Path, destination: Path) -> Path:
    command = [
        config.ffmpeg_binary,
        "-y",
        "-i",
        str(source),
        "-ac",
        str(config.target_channels),
        "-ar",
        str(config.target_sample_rate),
        "-c:a",
        "pcm_s16le",
        str(destination),
    ]

    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=AUDIO_PREP_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise TrackProcessingError(
            "audio_prep_failed", f"ffmpeg binary not found: {config.ffmpeg_binary}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise TrackProcessingError(
            "audio_prep_failed", f"ffmpeg timed out after {AUDIO_PREP_TIMEOUT_SECONDS}s"
        ) from exc

    if completed.returncode != 0 or not destination.is_file() or destination.stat().st_size <= 0:
        detail = _tail(completed.stderr, 500) or f"exit code {completed.returncode}"
        raise TrackProcessingError("audio_prep_failed", f"ffmpeg conversion failed: {detail}")

    return destination


def _prepare_audio(
    config: PipelineConfig,
    client: NavidromeClient,
    audio_path: Path,
    run_dir: Path,
) -> Path:
    """Validate the download and fall back to ffmpeg only when required."""
    info = client.inspect_audio_file(audio_path)
    if not info.get("exists") or int(info.get("size_bytes") or 0) <= 0:
        raise TrackProcessingError(
            "audio_invalid", f"Downloaded audio is missing or empty: {audio_path}"
        )

    is_wav = str(info.get("format") or "").lower() == "wav"
    if is_wav and info.get("valid", True):
        return audio_path

    destination = run_dir / "prepared.wav"
    if is_wav:
        LOGGER.warning("Downloaded WAV is invalid; normalizing with ffmpeg: %s", audio_path.name)
    else:
        LOGGER.info(
            "Downloaded audio is not WAV (%s); normalizing with ffmpeg",
            audio_path.suffix or "<no suffix>",
        )
    return _ffmpeg_normalize(config, audio_path, destination)


def _classify_failure(exc: BaseException) -> tuple[str, str]:
    if isinstance(exc, TrackProcessingError):
        return exc.error_code, str(exc)
    if isinstance(exc, NavidromeAuthenticationError):
        return "auth_error", str(exc)
    if isinstance(exc, NavidromeDownloadError):
        return "download_failed", str(exc)
    if isinstance(exc, NavidromeNetworkError):
        return "network_error", str(exc)
    if isinstance(exc, NavidromeAPIError):
        return "navidrome_error", str(exc)
    if isinstance(exc, PipelineInitializationError):
        return "invalid_output", str(exc)
    if isinstance(exc, sqlite3.Error):
        return "db_error", str(exc)
    return "unknown_error", f"{type(exc).__name__}: {exc}"


def _reset_track_pending(db: DatabaseManager, track_id: int) -> None:
    try:
        db.update_processing_status(track_id, TrackStatus.PENDING)
    except Exception:  # pragma: no cover - defensive, DB may be unavailable
        LOGGER.exception("Failed to reset track %s to PENDING", track_id)


def _mark_track_failed(
    config: PipelineConfig,
    db: DatabaseManager,
    track_id: int,
    error_code: str,
    error_message: str,
) -> None:
    try:
        db.mark_track_failed(
            track_id,
            error_message,
            retry_after_seconds=config.retry_delay_seconds,
            error_code=error_code,
        )
    except Exception:  # pragma: no cover - defensive, DB may be unavailable
        LOGGER.exception("Failed to mark track %s as FAILED", track_id)


def _persist_track_results(
    config: PipelineConfig,
    db: DatabaseManager,
    track_id: int,
    embedding: Any,
    predictions: Any | None,
) -> list[str]:
    """Persist frame-level + mean-pooled embeddings and optional genre scores."""
    db.save_embedding(
        track_id=track_id,
        embedding_kind="frame",
        model_name=config.embedding_model_name,
        model_version=config.embedding_model_version,
        values=embedding.tolist(),
        dtype=str(embedding.dtype),
    )

    pooled = embedding.mean(axis=0, dtype=embedding.dtype)
    db.save_embedding(
        track_id=track_id,
        embedding_kind="pooled",
        model_name=config.embedding_model_name,
        model_version=config.embedding_model_version,
        values=pooled.tolist(),
        pooling="mean",
        dtype=str(pooled.dtype),
    )

    if predictions is None:
        return []

    scores = predictions.mean(axis=0, dtype=predictions.dtype)
    labels = _load_genre_labels(config.genre_labels_path)
    if len(labels) != int(scores.shape[0]):
        raise TrackProcessingError(
            "invalid_output",
            f"Genre labels ({len(labels)}) do not match prediction scores ({scores.shape[0]})",
        )

    db.save_genre_predictions(
        track_id=track_id,
        labels=labels,
        scores=scores.tolist(),
        model_name=config.genre_model_name,
        model_version=config.genre_model_version,
        scores_dtype=str(scores.dtype),
    )

    top_n = max(1, min(config.top_n, len(labels)))
    order = scores.argsort()[::-1][:top_n]
    return [str(labels[int(index)]) for index in order]


def process_track(
    config: PipelineConfig,
    db: DatabaseManager,
    client: NavidromeClient,
    track: dict[str, Any],
    *,
    temp_root: Path,
) -> TrackOutcome:
    """Process a single track with per-track error isolation and cleanup."""
    track_id = int(track["id"])
    navidrome_track_id = str(track.get("navidrome_track_id") or "")
    title = str(track.get("title") or "<untitled>")
    started = time.perf_counter()

    run_dir = Path(temp_root) / "runs" / f"{track_id}-{uuid.uuid4().hex[:8]}"
    artifacts: list[Path | None] = []
    timings = {"download": 0.0, "prepare": 0.0, "inference": 0.0, "persist": 0.0}

    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        db.mark_track_processing(track_id)
        LOGGER.info("Processing track %s (%s)", navidrome_track_id, title)

        download_payload = {
            "id": navidrome_track_id,
            "title": track.get("title"),
            "suffix": track.get("suffix"),
            "path": track.get("path"),
        }

        step = time.perf_counter()
        audio_path = Path(
            client.download_track(
                download_payload,
                temp_dir=run_dir,
                format=config.download_format,
                max_bitrate=config.download_max_bitrate,
                use_download_endpoint=config.use_download_endpoint,
            )
        )
        artifacts.append(audio_path)
        timings["download"] = time.perf_counter() - step

        step = time.perf_counter()
        prepared_audio = _prepare_audio(config, client, audio_path, run_dir)
        if prepared_audio != audio_path:
            artifacts.append(prepared_audio)
        timings["prepare"] = time.perf_counter() - step

        _, embedding_path, genre_path, result_path = _worker_command(
            config,
            audio_path=prepared_audio,
            output_dir=run_dir,
            enable_genre=config.enable_genre,
        )
        artifacts.extend([embedding_path, genre_path, result_path])

        result = run_worker(
            config,
            audio_path=prepared_audio,
            output_dir=run_dir,
            timeout_seconds=config.inference_timeout_seconds,
            enable_genre=config.enable_genre,
        )
        timings["inference"] = result.duration_seconds
        if not result.success:
            raise TrackProcessingError(
                result.error_code or "inference_failed",
                result.error or "inference worker failed",
            )

        embedding = validate_embedding_file(embedding_path)
        predictions = None
        if config.enable_genre:
            assert genre_path is not None
            predictions = validate_genre_file(
                genre_path, expected_frames=int(embedding.shape[0])
            )

        step = time.perf_counter()
        top_genres = _persist_track_results(config, db, track_id, embedding, predictions)
        db.mark_track_completed(track_id)
        timings["persist"] = time.perf_counter() - step

        duration = time.perf_counter() - started
        LOGGER.info(
            "Completed track %s in %.1fs (download=%.1fs prepare=%.1fs inference=%.1fs "
            "persist=%.1fs) embedding=%s",
            navidrome_track_id,
            duration,
            timings["download"],
            timings["prepare"],
            timings["inference"],
            timings["persist"],
            tuple(int(value) for value in embedding.shape),
        )
        if top_genres:
            LOGGER.debug("Top genres for %s: %s", navidrome_track_id, ", ".join(top_genres))

        return TrackOutcome(
            track_id=track_id,
            navidrome_track_id=navidrome_track_id,
            success=True,
            duration_seconds=duration,
        )
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted while processing %s; resetting to PENDING", navidrome_track_id)
        _reset_track_pending(db, track_id)
        raise
    except NavidromeAuthenticationError:
        _reset_track_pending(db, track_id)
        raise
    except Exception as exc:
        error_code, message = _classify_failure(exc)
        message = message[:MAX_ERROR_MESSAGE]
        LOGGER.error("Track %s failed [%s]: %s", navidrome_track_id, error_code, message)
        _mark_track_failed(config, db, track_id, error_code, message)
        return TrackOutcome(
            track_id=track_id,
            navidrome_track_id=navidrome_track_id,
            success=False,
            error_code=error_code,
            error_message=message,
            duration_seconds=time.perf_counter() - started,
        )
    finally:
        _cleanup_artifacts(client, artifacts, run_dir)


def process_tracks(
    config: PipelineConfig,
    db: DatabaseManager,
    client: NavidromeClient,
    *,
    temp_root: Path,
    repair_missing: bool = False,
) -> ProcessingStats:
    """Process all eligible tracks sequentially, isolating failures per track."""
    stats = ProcessingStats()
    selection_stats = SelectionStats()
    started = time.perf_counter()

    for track in iter_eligible_tracks(
        config, db, repair_missing=repair_missing, stats=selection_stats
    ):
        outcome = process_track(config, db, client, track, temp_root=temp_root)
        stats.attempted += 1
        if outcome.success:
            stats.completed += 1
        else:
            stats.failed += 1
        LOGGER.info(
            "Progress: attempted=%d completed=%d failed=%d",
            stats.attempted,
            stats.completed,
            stats.failed,
        )

    stats.repaired = selection_stats.selected_repair
    stats.duration_seconds = time.perf_counter() - started
    LOGGER.info(
        "Track processing finished in %.1fs: attempted=%d completed=%d failed=%d repaired=%d",
        stats.duration_seconds,
        stats.attempted,
        stats.completed,
        stats.failed,
        stats.repaired,
    )
    return stats


def run_smoke_test(config: PipelineConfig, client: NavidromeClient) -> None:
    """Verify the worker end-to-end with 10 seconds of synthetic audio."""
    run_dir = Path(client.temp_dir) / "runs" / f"smoke-{uuid.uuid4().hex[:8]}"
    audio_path = run_dir / "smoke.wav"
    _, embedding_path, genre_path, result_path = _worker_command(
        config,
        audio_path=audio_path,
        output_dir=run_dir,
        enable_genre=config.enable_genre,
    )

    started = time.perf_counter()
    try:
        _synth_smoke_wav(audio_path)
        result = run_worker(
            config,
            audio_path=audio_path,
            output_dir=run_dir,
            timeout_seconds=config.smoke_test_timeout_seconds,
            enable_genre=config.enable_genre,
        )
        if not result.success:
            raise PipelineInitializationError(f"Inference smoke test failed: {result.error}")

        emb = validate_embedding_file(embedding_path)
        message = f"Inference smoke test passed in {time.perf_counter() - started:.1f}s: embedding={tuple(emb.shape)}"
        if config.enable_genre and genre_path is not None:
            preds = validate_genre_file(genre_path, expected_frames=int(emb.shape[0]))
            message += f" genre={tuple(preds.shape)}"
        LOGGER.info(message)
    finally:
        _cleanup_artifacts(client, [audio_path, embedding_path, genre_path, result_path], run_dir)


def initialize_pipeline(
    config: PipelineConfig,
    *,
    client: NavidromeClient | None = None,
    db: DatabaseManager | None = None,
) -> PipelineRuntime:
    """Run Phase A: database, recovery, preflight, client, temp dir, smoke test."""
    owns_db = db is None
    owns_client = False
    client: NavidromeClient | None = client

    db = db if db is not None else DatabaseManager(config.db_path)

    try:
        db.connect()
        db.initialize()
        LOGGER.info("Database ready: %s", config.db_path)

        recovered = db.recover_stale_processing(config.stale_processing_seconds)
        LOGGER.info(
            "Recovered %d stale PROCESSING track(s) older than %ds",
            recovered,
            config.stale_processing_seconds,
        )

        preflight_models(config)
        LOGGER.info(
            "Models ready: embedding=%s genre=%s",
            config.effnet_model_path.name,
            config.genre_model_path.name if config.enable_genre else "disabled",
        )

        if client is None:
            client = NavidromeClient()
            owns_client = True

        client.test_connection()
        LOGGER.info("Navidrome connection verified: %s", client.base_url)

        temp_root = Path(client.temp_dir).expanduser().resolve()
        configured_temp = Path(config.temp_dir).expanduser().resolve()
        if temp_root != configured_temp:
            LOGGER.warning(
                "Client temp directory (%s) differs from configured temp directory (%s); "
                "using the client directory",
                temp_root,
                configured_temp,
            )
        (temp_root / "runs").mkdir(parents=True, exist_ok=True)
        LOGGER.info("Temporary workspace ready: %s", temp_root)

        workspace_age = max(
            config.stale_processing_seconds,
            config.inference_timeout_seconds * 2,
            MIN_STALE_WORKSPACE_SECONDS,
        )
        stale_workspaces = _cleanup_stale_workspaces(client, max_age_seconds=workspace_age)
        if stale_workspaces:
            LOGGER.info("Removed %d stale inference workspace(s)", stale_workspaces)

        if config.skip_smoke_test:
            LOGGER.info("Skipping inference smoke test (configured)")
        else:
            run_smoke_test(config, client)

        assert client is not None
        return PipelineRuntime(
            config=config,
            db=db,
            client=client,
            temp_root=temp_root,
            recovered_tracks=recovered,
        )
    except Exception:
        if owns_client and client is not None:
            client.close()
        if owns_db:
            db.close()
        raise


def run(
    config: PipelineConfig,
    *,
    skip_sync: bool = False,
    repair_missing: bool = False,
) -> int:
    started = time.perf_counter()
    runtime = initialize_pipeline(config)
    try:
        if skip_sync:
            LOGGER.info("Skipping library sync (--skip-sync)")
        else:
            sync_library(config, runtime.db, runtime.client)

        processing = process_tracks(
            config,
            runtime.db,
            runtime.client,
            temp_root=runtime.temp_root,
            repair_missing=repair_missing,
        )

        stats = runtime.db.get_processing_stats()
        LOGGER.info(
            "Pipeline run finished in %.1fs (mode=%s, genre=%s, repair_missing=%s): "
            "attempted=%d completed=%d failed=%d repaired=%d | pending=%d processing=%d "
            "completed=%d failed=%d",
            time.perf_counter() - started,
            config.mode,
            "on" if config.enable_genre else "off",
            repair_missing,
            processing.attempted,
            processing.completed,
            processing.failed,
            processing.repaired,
            stats.get("pending", 0),
            stats.get("processing", 0),
            stats.get("completed", 0),
            stats.get("failed", 0),
        )
        return EXIT_OK
    finally:
        runtime.client.close()
        runtime.db.close()


def _handle_sigterm(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt(f"received signal {signum}")


def _install_sigterm_handler() -> Any | None:
    try:
        return signal.signal(signal.SIGTERM, _handle_sigterm)
    except (AttributeError, OSError, ValueError):  # pragma: no cover - platform dependent
        return None


def _restore_signal_handler(previous: Any | None) -> None:
    if previous is None:
        return
    try:
        signal.signal(signal.SIGTERM, previous)
    except (AttributeError, OSError, ValueError):  # pragma: no cover - platform dependent
        pass


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = build_config(args)
    configure_logging(args.log_level or config.log_level)

    previous_handler = _install_sigterm_handler()
    try:
        return _execute(config, skip_sync=args.skip_sync, repair_missing=args.repair_missing)
    finally:
        _restore_signal_handler(previous_handler)


def _execute(config: PipelineConfig, *, skip_sync: bool, repair_missing: bool) -> int:
    try:
        return run(config, skip_sync=skip_sync, repair_missing=repair_missing)
    except (NavidromeConfigError, NavidromeAuthenticationError) as exc:
        LOGGER.error("Navidrome authentication/configuration error: %s", exc)
        return EXIT_AUTH
    except (PipelineInitializationError, NavidromeAPIError, NavidromeNetworkError) as exc:
        LOGGER.error("Pipeline initialization failed: %s", exc)
        return EXIT_CONFIG
    except KeyboardInterrupt:  # pragma: no cover - interactive interruption
        LOGGER.warning("Pipeline interrupted")
        return EXIT_UNEXPECTED
    except Exception:  # pragma: no cover - unexpected failure path
        LOGGER.exception("Unexpected pipeline failure")
        return EXIT_UNEXPECTED


if __name__ == "__main__":
    sys.exit(main())
