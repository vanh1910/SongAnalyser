# Developer & Testing Guide

## Environment Setup

1. Create and activate the virtual environment, installing pre-release `essentia-tensorflow` wheels (`--pre` is required so `essentia-tensorflow>=2.1b6.dev1438` is resolved; plain `essentia` lacks the TensorFlow predict algorithms):

```bash
python -m venv .venv
.venv/bin/pip install --pre -r requirements.txt
cp .env.example .env
```

2. Populate `NAVIDROME_URL`, `NAVIDROME_USERNAME`, and `NAVIDROME_PASSWORD` in `.env`.
   - **Known caveat in `.env.example`**: line 26 currently has `# SONGANALYSER_WORKER_PYTHON=/usr/bin/python3.14SONGANALYSER_MAX_TRACKS_PER_RUN=0`, so `SONGANALYSER_MAX_TRACKS_PER_RUN` is commented out unless moved to its own line.
3. Ensure `ffmpeg` is available on `PATH` (or set `SONGANALYSER_FFMPEG`) as a fallback when Navidrome returns non-WAV or invalid WAV audio.
4. Download Essentia model files from <https://essentia.upf.edu/models/> into `models/` (or point `SONGANALYSER_MODEL_DIR` elsewhere):
   - Required: `discogs-effnet-bs64-1.pb`
   - Required unless `--no-genre`: `genre_discogs400-discogs-effnet-1.pb`, `genre_discogs400-discogs-effnet-1.json`
   - Optional (`--enable-musicnn` / `--backfill-musicnn`): `msd-musicnn-1.pb`, `msd-musicnn-1.json`

## Running Tests

Both test suites use Python's standard library `unittest` (no `pytest` dependency) and mock Navidrome, `inference_worker.py` / Essentia models, `ffmpeg`, and external APIs. `numpy` is required in the test environment.

```bash
# Core pipeline test suite (override .env if SONGANALYSER_ENABLE_MUSICNN=true is set locally)
SONGANALYSER_ENABLE_MUSICNN=false .venv/bin/python -m unittest discover -s tests -p "test_*.py"

# Focus a single test module or test case
SONGANALYSER_ENABLE_MUSICNN=false .venv/bin/python -m unittest tests.test_pipeline_process -k invalid_embedding_shape

# Migration test suite
.venv/bin/python -m unittest discover -s migration/tests -p "test_*.py" -v

# Genre-only migration dry run (read-only SQLite/PostgreSQL; no API calls)
.venv/bin/python -m migration.genres --dry-run --limit 5

# Cover-art dry run (read-only PostgreSQL; probes Cover Art Archive)
.venv/bin/python -m migration.coverart --dry-run --limit 5
```

> **Note on `.env` during tests**: Because `lib_manager` loads `.env` on import with `override=False`, setting `SONGANALYSER_ENABLE_MUSICNN=true` in `.env` leaks into `tests/test_pipeline_process.py` (whose `_success_worker` mock does not accept `model_family`). Prefix the test command with `SONGANALYSER_ENABLE_MUSICNN=false` when that happens.

### Core Test Suite Inventory (`tests/`)

| File | Test Class | Focus |
| --- | --- | --- |
| `tests/test_db_manager.py` | `DatabaseManagerTests` | Schema v2 initialization, upserts, status transitions, stale recovery, binary float32 serialization |
| `tests/test_lib_manager_transcoding.py` | `NavidromeDownloadTests` | Transcode parameter handling, `Content-Type` extension mapping, WAV validation, error payloads |
| `tests/test_pipeline_init.py` | `PipelineInitializationTests` | Config loading, DB/model preflight, Navidrome connectivity, stale workspace cleanup, smoke test |
| `tests/test_pipeline_sync.py` | `PipelineSyncTests` | Album/track sync pagination, per-album error isolation, auth failure propagation |
| `tests/test_pipeline_select.py` | `PipelineSelectionTests` | Queue selection, retry cooldowns, retry-cap exhaustion, `--repair-missing`, adaptive windowing |
| `tests/test_pipeline_process.py` | `PipelineProcessingTests` | Per-track download, ffmpeg fallback, worker invocation, output validation, failure classification, cleanup |
| `tests/test_musicnn_config.py` | `MusicNNConfigTests`, `MusicNNPreflightTests` | MusiCNN env/CLI overrides, label JSON validation (50 classes) |
| `tests/test_musicnn_schema.py` | `MusicNNSchemaTests` | Additive v1 -> v2 `tag_predictions` migration preserving existing rows |
| `tests/test_inference_worker_musicnn.py` | `MusicNNWorkerTests` | Worker `--model-family musicnn` argument parsing and mocked inference output validation |
| `tests/test_musicnn_pipeline.py` | `MusicNNPipelineTests` | Dual-family execution, `--backfill-musicnn`, multi-family smoke test, failure handling |
| `tests/test_similarity_report.py` | `SimilarityReportTests` | Read-only cosine similarity, genre/tag reporting, CLI flags, JSON output |
| `tests/test_similarity_dedupe.py` | `SimilarityReportDedupeTests` | NFKC metadata normalization and duplicate collapsing for `msd-musicnn` |

The `migration/tests/` suite (`test_config.py`, `test_track_selector.py`, `test_fingerprint.py`, `test_metadata_provider.py`, `test_main.py`, `test_checkpoint.py`, `test_sql_schema.py`, `test_transform.py`, `test_embeddings.py`, `test_postgres.py`, `test_genres_*.py`, and `test_coverart_*.py`) covers the migration runner, read-only EffNet-filtered selection, full/test modes, the SQLite checkpoint/retry/stale-recovery state machine, the PostgreSQL DDL, pure metadata/embedding transforms, mocked per-track PostgreSQL upserts/CLI behavior, the separate checkpoint-driven top-10 genre migration, and the stored-output/CAA-driven cover-art migration.

## Operational Notes & Troubleshooting

- **`--mode test` track limit**: Passing `--max-tracks 0` or leaving `SONGANALYSER_MAX_TRACKS_PER_RUN=0` in `--mode test` resolves to `SONGANALYSER_TEST_MAX_TRACKS` (default `5`), not zero tracks.
- **`--skip-sync` still connects to Navidrome**: Initialization still validates `NAVIDROME_*` env vars and runs `client.test_connection()` before processing queued tracks.
- **Re-sync vs `--repair-missing` vs `--backfill-musicnn`**:
  - Library re-sync never resets `COMPLETED` tracks.
  - Use `--repair-missing` to reprocess `COMPLETED` tracks that lack EffNet `frame` embeddings for the configured `SONGANALYSER_EMBED_MODEL_NAME`/`VERSION`.
  - Use `--backfill-musicnn` to run MusiCNN only on `COMPLETED` tracks missing MusiCNN `frame` embeddings without overwriting EffNet/genre rows.
- **Retry exhaustion**: Tracks that reach `SONGANALYSER_MAX_RETRIES` (default `3`) remain `FAILED` and are skipped on future runs without blocking the queue.
- **Smoke test failures**: Startup runs a 10-second synthetic WAV test (`--skip-smoke-test` disables it). Keep it enabled when verifying new environments or model files.
- **Working directory**: Run commands from the repository root (or use absolute paths) so `NavidromeClient`'s CWD-relative `SONGANALYSER_TEMP_DIR` matches `PipelineConfig`'s repo-root-relative path.
