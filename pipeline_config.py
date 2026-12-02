from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent


def _project_path(value: str) -> Path:
    """Resolve absolute paths as-is and relative paths against the project root."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (_PROJECT_ROOT / path).resolve()


def _as_bool(value: str | None, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class PipelineConfig:
    mode: str
    db_path: Path
    temp_dir: Path
    model_dir: Path
    effnet_model_path: Path
    genre_model_path: Path
    genre_labels_path: Path
    worker_script_path: Path
    worker_python: str
    enable_genre: bool
    enable_musicnn: bool
    musicnn_model_path: Path
    musicnn_labels_path: Path
    musicnn_model_name: str
    musicnn_model_version: str
    max_tracks_per_run: int
    test_mode_max_tracks: int
    batch_size: int
    inference_timeout_seconds: int
    smoke_test_timeout_seconds: int
    retry_delay_seconds: int
    max_retries: int
    stale_processing_seconds: int
    download_format: str
    download_max_bitrate: int | None
    use_download_endpoint: bool
    target_sample_rate: int
    target_channels: int
    max_seconds: int
    top_n: int
    threads: int
    ffmpeg_binary: str
    skip_smoke_test: bool
    log_level: str
    embedding_model_name: str
    embedding_model_version: str
    genre_model_name: str
    genre_model_version: str

    @staticmethod
    def from_env(
        *,
        mode: str,
        max_tracks_override: int | None,
        enable_genre_override: bool | None,
        enable_musicnn_override: bool | None = None,
    ) -> "PipelineConfig":
        project_root = Path(__file__).resolve().parent
        db_path = _project_path(
            os.getenv("SONGANALYSER_DB_PATH", str(project_root / "temp" / "songanalyser.db"))
        )
        temp_dir = _project_path(os.getenv("SONGANALYSER_TEMP_DIR", str(project_root / "temp")))
        model_dir = _project_path(os.getenv("SONGANALYSER_MODEL_DIR", str(project_root / "models")))

        effnet_model_path = model_dir / os.getenv("SONGANALYSER_EFFNET_MODEL", "discogs-effnet-bs64-1.pb")
        genre_model_path = model_dir / os.getenv("SONGANALYSER_GENRE_MODEL", "genre_discogs400-discogs-effnet-1.pb")
        genre_labels_path = model_dir / os.getenv("SONGANALYSER_GENRE_LABELS", "genre_discogs400-discogs-effnet-1.json")
        musicnn_model_path = model_dir / os.getenv("SONGANALYSER_MUSICNN_MODEL", "msd-musicnn-1.pb")
        musicnn_labels_path = model_dir / os.getenv("SONGANALYSER_MUSICNN_LABELS", "msd-musicnn-1.json")

        default_enable_genre = _as_bool(os.getenv("SONGANALYSER_ENABLE_GENRE"), True)
        enable_genre = enable_genre_override if enable_genre_override is not None else default_enable_genre
        default_enable_musicnn = _as_bool(os.getenv("SONGANALYSER_ENABLE_MUSICNN"), False)
        enable_musicnn = (
            enable_musicnn_override
            if enable_musicnn_override is not None
            else default_enable_musicnn
        )

        env_max_tracks = int(os.getenv("SONGANALYSER_MAX_TRACKS_PER_RUN", "0"))
        max_tracks = max_tracks_override if max_tracks_override is not None else env_max_tracks

        download_max_bitrate_raw = os.getenv("SONGANALYSER_DOWNLOAD_MAX_BITRATE")
        download_max_bitrate = int(download_max_bitrate_raw) if download_max_bitrate_raw else None

        return PipelineConfig(
            mode=mode,
            db_path=db_path,
            temp_dir=temp_dir,
            model_dir=model_dir,
            effnet_model_path=effnet_model_path,
            genre_model_path=genre_model_path,
            genre_labels_path=genre_labels_path,
            worker_script_path=project_root / "inference_worker.py",
            worker_python=os.getenv("SONGANALYSER_WORKER_PYTHON", sys.executable),
            enable_genre=enable_genre,
            enable_musicnn=enable_musicnn,
            musicnn_model_path=musicnn_model_path,
            musicnn_labels_path=musicnn_labels_path,
            musicnn_model_name=os.getenv("SONGANALYSER_MUSICNN_MODEL_NAME", "msd-musicnn"),
            musicnn_model_version=os.getenv("SONGANALYSER_MUSICNN_MODEL_VERSION", "1"),
            max_tracks_per_run=max_tracks,
            test_mode_max_tracks=int(os.getenv("SONGANALYSER_TEST_MAX_TRACKS", "5")),
            batch_size=int(os.getenv("SONGANALYSER_BATCH_SIZE", "50")),
            inference_timeout_seconds=int(os.getenv("SONGANALYSER_TIMEOUT", "600")),
            smoke_test_timeout_seconds=int(os.getenv("SONGANALYSER_SMOKE_TEST_TIMEOUT", "180")),
            retry_delay_seconds=int(os.getenv("SONGANALYSER_RETRY_DELAY_SECONDS", "60")),
            max_retries=int(os.getenv("SONGANALYSER_MAX_RETRIES", "3")),
            stale_processing_seconds=int(os.getenv("SONGANALYSER_STALE_PROCESSING_SECONDS", "1800")),
            download_format=os.getenv("SONGANALYSER_DOWNLOAD_FORMAT", "wav"),
            download_max_bitrate=download_max_bitrate,
            use_download_endpoint=_as_bool(os.getenv("SONGANALYSER_USE_DOWNLOAD_ENDPOINT"), False),
            target_sample_rate=int(os.getenv("SONGANALYSER_TARGET_SR", "16000")),
            target_channels=int(os.getenv("SONGANALYSER_TARGET_CHANNELS", "1")),
            max_seconds=int(os.getenv("SONGANALYSER_MAX_SECONDS", "0")),
            top_n=int(os.getenv("SONGANALYSER_TOP_N", "10")),
            threads=int(os.getenv("SONGANALYSER_THREADS", "1")),
            ffmpeg_binary=os.getenv("SONGANALYSER_FFMPEG", "ffmpeg"),
            skip_smoke_test=_as_bool(os.getenv("SONGANALYSER_SKIP_SMOKE_TEST"), False),
            log_level=os.getenv("SONGANALYSER_LOG_LEVEL", "INFO").upper(),
            embedding_model_name=os.getenv("SONGANALYSER_EMBED_MODEL_NAME", "discogs-effnet-bs64"),
            embedding_model_version=os.getenv("SONGANALYSER_EMBED_MODEL_VERSION", "1"),
            genre_model_name=os.getenv("SONGANALYSER_GENRE_MODEL_NAME", "genre-discogs400-discogs-effnet"),
            genre_model_version=os.getenv("SONGANALYSER_GENRE_MODEL_VERSION", "1"),
        )

    def thread_env(self) -> dict[str, str]:
        value = str(self.threads)
        return {
            "OMP_NUM_THREADS": value,
            "MKL_NUM_THREADS": value,
            "OPENBLAS_NUM_THREADS": value,
            "TF_NUM_INTRAOP_THREADS": value,
            "TF_NUM_INTEROP_THREADS": value,
            "TF_CPP_MIN_LOG_LEVEL": "2",
        }
