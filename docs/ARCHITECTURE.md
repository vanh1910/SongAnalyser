# Architecture Overview

SongAnalyser is a local, SQLite-backed music analysis pipeline that synchronizes track metadata from a Navidrome server, runs Essentia/TensorFlow inference one track at a time in isolated subprocesses, persists embeddings and predictions to SQLite, and produces read-only similarity, genre, and tag reports.

The repository also contains a separate `migration/` runner for Chromaprint/AcoustID/MusicBrainz track identification and PostgreSQL persistence. It reuses the Navidrome client boundary but keeps its own configuration, schema, and five target tables (see [migration/README.md](../migration/README.md) and [migration/MIGRATION_PLAN.md](../migration/MIGRATION_PLAN.md)).

## Repository Layout

| Path | Role | Documentation |
| --- | --- | --- |
| `pipeline.py` | Main CLI entrypoint and orchestration (Phases A–F) | [CORE_PIPELINE.md](CORE_PIPELINE.md) |
| `pipeline_config.py` | Environment-only `PipelineConfig` loader and thread env builder | [CORE_PIPELINE.md](CORE_PIPELINE.md) |
| `lib_manager.py` | Subsonic `1.16.1` client (`NavidromeClient`), download validation, temp cleanup | [CORE_PIPELINE.md](CORE_PIPELINE.md) |
| `inference_worker.py` | Isolated Essentia/TensorFlow subprocess for EffNet and MusiCNN | [CORE_PIPELINE.md](CORE_PIPELINE.md) |
| `main.py` | Minimal standalone Navidrome probe script (not the pipeline entrypoint) | [CORE_PIPELINE.md](CORE_PIPELINE.md) |
| `db_manager.py` | Raw SQLite persistence layer (`DatabaseManager`, schema v2) | [DATABASE_AND_REPORTING.md](DATABASE_AND_REPORTING.md) |
| `similarity_report.py` | Read-only cosine similarity, genre/tag, and deduplication CLI report | [DATABASE_AND_REPORTING.md](DATABASE_AND_REPORTING.md) |
| `tests/` | `unittest` suite with mocked Navidrome, worker, and ffmpeg | [DEVELOPMENT.md](DEVELOPMENT.md) |
| `MUSICNN_PLAN.md` | Completed phased design record for MusiCNN integration | [../MUSICNN_PLAN.md](../MUSICNN_PLAN.md) |
| `migration/` | EffNet-filtered identification + pure transform + optional PostgreSQL persistence | [../migration/README.md](../migration/README.md) |

## Component & Dependency Map

```mermaid
flowchart LR
    subgraph Root["Core SongAnalyser Codebase"]
        CFG["pipeline_config.py"] --> PIPE["pipeline.py"]
        LIB["lib_manager.py"] --> PIPE
        DB["db_manager.py"] --> PIPE
        PIPE -->|"subprocess + thread env"| WRK["inference_worker.py"]
        DB --> REP["similarity_report.py (mode=ro)"]
        LIB -.->|"one-off probe"| MAIN["main.py"]
    end

    subgraph External["External Dependencies & Storage"]
        NAV["Navidrome (Subsonic 1.16.1)"]
        SQLITE[("SQLite DB (WAL)")]
        TMP["Temp Runs (<temp>/runs/)"]
        MOD["Model Files (.pb / .json)"]
        FFMPEG["ffmpeg (fallback)"]
    end

    LIB <-->|"HTTP / stream / download"| NAV
    DB <-->|"read/write"| SQLITE
    REP -->|"read-only (?mode=ro)"| SQLITE
    PIPE -->|"per-track workspace"| TMP
    PIPE -->|"non-WAV / invalid WAV"| FFMPEG
    WRK -->|"TensorflowPredict*"| MOD

    subgraph Migration["migration/ (Separate Runner)"]
        MIG["migration/ CLI"] -.->|"reuses NavidromeClient"| LIB
        MIG -.->|"reads tracks (?mode=ro)"| SQLITE
        MIG -->|"optional --apply"| PG[("PostgreSQL\n5 target tables")]
    end
```

Dependency boundaries:
- The root pipeline never imports anything from `migration/`.
- `inference_worker.py` never imports `pipeline.py`, `db_manager.py`, or `lib_manager.py`; it receives all inputs via CLI flags and reports outputs via `.npy` files and `result.json`.
- `similarity_report.py` only imports `deserialize_float32_vector` from `db_manager.py`, opens SQLite read-only (`?mode=ro`), and never imports Essentia/TensorFlow or contacts Navidrome.
- `migration/` reuses `lib_manager.NavidromeClient` at its boundary, reads SQLite read-only without modifying the source schema or rows, and writes PostgreSQL only through optional `--apply`/`--init-db` commands.

## End-to-End Processing Flow

```mermaid
flowchart TD
    A["Phase A: initialize_pipeline()"] --> B["Phase B: sync_library()"]
    B --> C["Phase C: iter_eligible_tracks()"]
    C --> D["Phase D: process_track() (one track at a time)"]
    D --> D1["download_track() -> _prepare_audio()"]
    D1 --> D2["run_worker() per enabled model family"]
    D2 --> D3["validate *.npy -> persist to SQLite -> mark COMPLETED"]
    D3 -->|"next track"| C
    D -->|"track error"| E["mark FAILED + retry cooldown -> next track"]
    D3 -->|"finally"| F["_cleanup_artifacts()"]
    E -->|"finally"| F
```

1. **Initialization (`initialize_pipeline`)**: Opens SQLite and migrates/verifies schema v2, recovers stale `PROCESSING` rows, validates model and label files (`preflight_models`), verifies Navidrome connectivity (`test_connection`), prepares `<temp_dir>/runs/`, prunes stale run directories, and runs a 10-second synthetic WAV smoke test unless skipped.
2. **Library sync (`sync_library`)**: Fetches albums via `getAlbumList2` and tracks via `getAlbum`, upserting into `albums` and `tracks`. Per-album API/network/DB errors are logged and skipped without aborting the run; `NavidromeAuthenticationError` and `NavidromeConfigError` abort immediately. Re-sync updates metadata columns without resetting `COMPLETED` status.
3. **Track selection (`iter_eligible_tracks`)**: Yields `PENDING` tracks and cooldown-eligible `FAILED` tracks (up to `max_retries`) in adaptive windows, followed optionally by `--repair-missing` (`COMPLETED` tracks missing EffNet frame embeddings) and `--backfill-musicnn` (`COMPLETED` tracks missing MusiCNN frame embeddings).
4. **Per-track processing (`process_track`)**: Creates `<temp_root>/runs/<track_id>-<uuid>/`, marks `PROCESSING`, downloads audio, inspects and normalizes with `ffmpeg` only if not a valid WAV, invokes `inference_worker.py` once per enabled model family, validates `.npy` shapes/dtypes/finiteness, persists embeddings/genres/tags, marks `COMPLETED`, and deletes temporary files in `finally`.

## Cross-Cutting Invariants

### `.env` Loading Order
- `lib_manager.py` loads `<repo_root>/.env` as an **import side effect** (and again in `NavidromeClient.__init__`) using `dotenv.load_dotenv(..., override=False)` (with a pure-Python fallback parser if `python-dotenv` is absent), so real process environment variables always win.
- `PipelineConfig.from_env()` does **not** load `.env` itself; `pipeline.py` works because it imports `lib_manager` before calling `PipelineConfig.from_env()`. Standalone callers using `PipelineConfig.from_env()` must load `.env` explicitly.
- `similarity_report.py` defines its own `load_env()` and calls it explicitly in `main()`.

### Path Resolution & `SONGANALYSER_TEMP_DIR`
- `pipeline_config._project_path()` resolves relative paths against the repository root (`Path(__file__).resolve().parent`).
- **Caveat**: `NavidromeClient._resolve_temp_dir()` resolves `SONGANALYSER_TEMP_DIR` with `Path(override).expanduser()` (relative to the **current working directory**, not necessarily the repository root). When they differ, `pipeline.initialize_pipeline()` logs a warning and uses `client.temp_dir`. Prefer absolute paths or run commands from the repository root.

### Failure Isolation & Cleanup
- Per-track errors (`download_failed`, `audio_invalid`, `audio_prep_failed`, `inference_timeout`, `worker_launch_failed`, `inference_failed`, `invalid_output`, `db_error`) transition only that track to `FAILED` with a retry cooldown and allow the pipeline to continue.
- `KeyboardInterrupt`, `SIGTERM` (converted to `KeyboardInterrupt` by `_handle_sigterm`), and `NavidromeAuthenticationError` reset the in-flight track back to `PENDING` before exiting so the next run resumes immediately.
- `NavidromeClient.cleanup_temp_file()` refuses to delete any path outside `client.temp_dir`. Leftover `<temp_dir>/runs/` directories older than `max(stale_processing_seconds, inference_timeout_seconds * 2, 3600)` seconds are pruned on startup.
