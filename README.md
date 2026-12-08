# SongAnalyser

## Overview

This project currently includes:

- A Navidrome/Subsonic client in `lib_manager.py` for library access, transcoding-aware downloads, and temporary file cleanup.
- A local SQLite database manager in `db_manager.py` for metadata, processing state, embeddings, optional genre predictions, and optional MusiCNN MSD tags.
- A sequential processing pipeline in `pipeline.py` with isolated Essentia inference in `inference_worker.py`; the worker runs one model family per invocation (EffNet and, optionally, MusiCNN).
- Environment-driven configuration in `pipeline_config.py`.
- A read-only `similarity_report.py` for neighbor, genre, and optional MSD tag reports.
- A migration runner under [`migration/`](migration/README.md) (read-only SQLite selection, Chromaprint/AcoustID/MusicBrainz identification, pure metadata/embedding transforms, and optional idempotent PostgreSQL persistence; separate from the core pipeline).

The database layer is intentionally simple and explicit (no ORM) to keep maintenance easy and behavior predictable.

## Documentation

- [Architecture Overview](docs/ARCHITECTURE.md) — repository layout, module dependencies, end-to-end flow, and `.env`/path invariants.
- [Core Pipeline & Inference Reference](docs/CORE_PIPELINE.md) — `pipeline.py` CLI/exit codes/error taxonomy, all `SONGANALYSER_*` settings, Essentia model/tensor specs (`inference_worker.py`), and `NavidromeClient` (`lib_manager.py`).
- [SQLite Database & Similarity Reporting](docs/DATABASE_AND_REPORTING.md) — `db_manager.py` schema v2, track status lifecycle, binary storage, and `similarity_report.py` CLI/deduplication/JSON schema.
- [Developer & Testing Guide](docs/DEVELOPMENT.md) — environment setup, `unittest` suite inventory, and operational notes.
- [MusiCNN Integration Plan](MUSICNN_PLAN.md) — completed phased design record for MusiCNN embeddings and MSD tags.
- [Migration Runner README](migration/README.md) & [Migration Plan](migration/MIGRATION_PLAN.md) — isolated migration CLI, PostgreSQL schema/persistence, and design record.

## Processing Pipeline

`pipeline.py` is the entry point. It coordinates existing components rather than reimplementing them, and processes **one track at a time**.

Execution phases:

1. **Initialization** — load configuration, open SQLite, recover stale `PROCESSING` jobs, verify model/worker files, verify Navidrome connectivity, prepare the temp workspace, and run a 10-second synthetic-audio smoke test.
2. **Library sync** — page through Navidrome albums, upsert album metadata, fetch and upsert each album's tracks. A failing album is logged and skipped; authentication failures abort the run. Existing `COMPLETED` rows are never reset by re-sync.
3. **Track selection** — read eligible tracks in bounded batches: `PENDING`, plus `FAILED` whose retry cooldown has elapsed. Retry-exhausted `FAILED` tracks are skipped without blocking the queue. `--repair-missing` additionally reprocesses `COMPLETED` tracks that lack embeddings for the configured model version. `--backfill-musicnn` selects `COMPLETED` tracks missing MusiCNN embeddings and routes them through MusiCNN only.
4. **Track processing** — mark `PROCESSING`, request WAV from Navidrome, validate/inspect the file, normalize with ffmpeg when the server returns another format or an invalid WAV, run Essentia in a subprocess per enabled model family, validate outputs, persist results, mark `COMPLETED`, and remove every temporary artifact. Failures mark the track `FAILED` with a retry cooldown.

### Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install --pre -r requirements.txt
cp .env.example .env   # then fill in Navidrome credentials
```

`--pre` is recommended because `essentia-tensorflow` ships as a pre-release wheel. Ensure `ffmpeg` is available on `PATH` (or set `SONGANALYSER_FFMPEG`) as a fallback when Navidrome returns non-WAV or invalid WAV audio.

Install the **`essentia-tensorflow`** build, not plain `essentia`: only the TF-enabled wheel provides `TensorflowPredictEffnetDiscogs`, `TensorflowPredict2D`, and `TensorflowPredictMusiCNN`. It ships CPython 3.14 manylinux wheels (`>=2.1b6.dev1438`), so the pipeline and worker share one environment.

### Model files

Place these in `models/` (or point `SONGANALYSER_MODEL_DIR` elsewhere). Download from <https://essentia.upf.edu/models/>.

| Purpose | Default file | Notes |
| --- | --- | --- |
| Embedding | `discogs-effnet-bs64-1.pb` | `TensorflowPredictEffnetDiscogs`, 1280-dim output |
| Genre (optional) | `genre_discogs400-discogs-effnet-1.pb` | `TensorflowPredict2D`, 400 classes |
| Genre labels | `genre_discogs400-discogs-effnet-1.json` | Official Essentia metadata (`classes` array) or a plain JSON list of exactly 400 labels |
| MusiCNN (optional) | `msd-musicnn-1.pb` | `TensorflowPredictMusiCNN`, 200-d embeddings + 50 MSD tags |
| MusiCNN labels | `msd-musicnn-1.json` | Official Essentia metadata (`classes` array) with exactly 50 labels |

Missing files fail initialization with exit code `2` and the exact expected paths. The MusiCNN files are available at <https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.pb> and <https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.json>. MusiCNN labels are Last.fm/MSD tags, not Discogs genres; they are stored in `tag_predictions` and never overwrite `genre_predictions`.

### Running

```bash
# Full run: sync the library, then process every eligible track
python pipeline.py --mode full

# Test run: sync and process at most SONGANALYSER_TEST_MAX_TRACKS (default 5)
python pipeline.py --mode test

# Validate inference only, without touching Navidrome sync
python pipeline.py --mode test --skip-sync --max-tracks 1

# Embeddings only
python pipeline.py --mode test --no-genre

# Enable MusiCNN alongside EffNet (requires the two model files above)
python pipeline.py --mode test --skip-sync --max-tracks 1 --enable-musicnn

# Backfill MusiCNN results for already COMPLETED tracks (EffNet rows untouched)
python pipeline.py --backfill-musicnn --max-tracks 50

# Reprocess COMPLETED tracks missing embeddings for the current model version
python pipeline.py --mode full --repair-missing

# Skip the startup smoke test (for example on a very slow machine)
python pipeline.py --mode test --skip-smoke-test
```

`--skip-sync` still initializes the Navidrome client and checks connectivity. MusiCNN is opt-in: with no `--enable-musicnn` and no `SONGANALYSER_ENABLE_MUSICNN`, the pipeline behaves exactly as before.

Exit codes: `0` success, `1` unexpected failure, `2` configuration/model/preflight failure, `3` Navidrome authentication/configuration failure.

### Configuration

All settings are environment variables (see `.env.example` and [docs/CORE_PIPELINE.md](docs/CORE_PIPELINE.md) for full details). Relative paths resolve against the project root, except `SONGANALYSER_TEMP_DIR`, which `lib_manager.py` resolves relative to the current working directory—prefer absolute paths or run from the project root.

| Variable | Default | Purpose |
| --- | --- | --- |
| `NAVIDROME_URL`, `NAVIDROME_USERNAME`, `NAVIDROME_PASSWORD` | — | Required Navidrome credentials |
| `SONGANALYSER_DB_PATH` | `temp/songanalyser.db` | SQLite database |
| `SONGANALYSER_TEMP_DIR` | `temp` | Downloads, inference outputs, run directories |
| `SONGANALYSER_MODEL_DIR` | `models` | Model directory |
| `SONGANALYSER_EFFNET_MODEL` | `discogs-effnet-bs64-1.pb` | EffNet embedding graph file |
| `SONGANALYSER_GENRE_MODEL` | `genre_discogs400-discogs-effnet-1.pb` | Discogs 400 genre graph file |
| `SONGANALYSER_GENRE_LABELS` | `genre_discogs400-discogs-effnet-1.json` | 400 Discogs genre labels |
| `SONGANALYSER_MUSICNN_MODEL` | `msd-musicnn-1.pb` | MusiCNN graph file |
| `SONGANALYSER_MUSICNN_LABELS` | `msd-musicnn-1.json` | 50 MSD tag labels |
| `SONGANALYSER_WORKER_PYTHON` | `sys.executable` | Python interpreter used for `inference_worker.py` |
| `SONGANALYSER_ENABLE_GENRE` | `true` | Toggle genre prediction |
| `SONGANALYSER_ENABLE_MUSICNN` | `false` | Toggle opt-in MusiCNN analysis |
| `SONGANALYSER_EMBED_MODEL_NAME` / `VERSION` | `discogs-effnet-bs64` / `1` | Stored model key/version for EffNet embeddings |
| `SONGANALYSER_GENRE_MODEL_NAME` / `VERSION` | `genre-discogs400-discogs-effnet` / `1` | Stored model key/version for Discogs genres |
| `SONGANALYSER_MUSICNN_MODEL_NAME` / `VERSION` | `msd-musicnn` / `1` | Stored model key/version for MusiCNN embeddings/tags |
| `SONGANALYSER_MAX_TRACKS_PER_RUN` | `0` | Limit per run (`0` = unlimited) |
| `SONGANALYSER_TEST_MAX_TRACKS` | `5` | Limit applied in `--mode test` when unset or `0` |
| `SONGANALYSER_BATCH_SIZE` | `50` | Queue/batch fetch size |
| `SONGANALYSER_TIMEOUT` | `600` | Worker inference timeout (seconds) |
| `SONGANALYSER_SMOKE_TEST_TIMEOUT` | `180` | Smoke-test timeout (seconds) |
| `SONGANALYSER_SKIP_SMOKE_TEST` | `false` | Disable the smoke test |
| `SONGANALYSER_RETRY_DELAY_SECONDS` | `60` | Cooldown after a failed track |
| `SONGANALYSER_MAX_RETRIES` | `3` | Retries before a failed track is skipped |
| `SONGANALYSER_STALE_PROCESSING_SECONDS` | `1800` | Age before a `PROCESSING` job is recovered |
| `SONGANALYSER_DOWNLOAD_FORMAT` | `wav` | Server-side transcode target |
| `SONGANALYSER_DOWNLOAD_MAX_BITRATE` | unset | Optional Subsonic `maxBitRate` |
| `SONGANALYSER_USE_DOWNLOAD_ENDPOINT` | `false` | Use `download` instead of `stream` |
| `SONGANALYSER_TARGET_SR` | `16000` | Inference sample rate |
| `SONGANALYSER_TARGET_CHANNELS` | `1` | ffmpeg fallback channel count |
| `SONGANALYSER_MAX_SECONDS` | `0` | Truncate audio before inference (`0` = full track) |
| `SONGANALYSER_FFMPEG` | `ffmpeg` | ffmpeg binary used only as a fallback |
| `SONGANALYSER_TOP_N` | `10` | Top genre/tag labels logged at `DEBUG` level |
| `SONGANALYSER_THREADS` | `1` (`.env.example`: `4`) | TensorFlow/OpenMP thread limit for the worker |
| `SONGANALYSER_LOG_LEVEL` | `INFO` | Logging level |

### Processing status semantics

- `PENDING` → new or recovered tracks.
- `PROCESSING` → in flight; recovered automatically on the next run once older than `SONGANALYSER_STALE_PROCESSING_SECONDS`.
- `COMPLETED` → both frame-level and mean-pooled embeddings (and optional 400-class genre scores) persisted. With MusiCNN enabled, 200-d embeddings and 50 MSD tags are persisted alongside the EffNet rows.
- `FAILED` → error columns populated, `processing_attempts` incremented, `next_retry_at` set to now + `SONGANALYSER_RETRY_DELAY_SECONDS`.

`--backfill-musicnn` temporarily moves selected `COMPLETED` rows to `PROCESSING` and back; existing EffNet/genre rows are not rewritten.

Failures are isolated per track: download, audio validation, ffmpeg, inference timeout/crash, invalid output, and database errors all record an error code and continue with the next track. A track is never marked `COMPLETED` before its results are persisted. Authentication errors and `Ctrl-C` reset the in-flight track to `PENDING` so a corrected run resumes immediately.

Temporary artifacts live under `<temp>/runs/<track_id>-<uuid>/` and are removed in a `finally` block regardless of success or failure. Cleanup is restricted to the configured temp directory. Directories left behind by crashes or `kill -9` are removed at startup once older than the workspace-retention window (at least one hour, or twice the inference timeout). `SIGTERM` and `Ctrl-C` reset the in-flight track to `PENDING` before shutdown, so the next run resumes immediately.

## Database Architecture

`DatabaseManager` is a single entry point responsible for:

- Connection lifecycle (`connect`, `close`, context manager support).
- Schema initialization and indexing (`initialize`).
- Idempotent album/track upserts.
- Processing queue and state transitions.
- Embedding, genre prediction, and MSD tag persistence.
- Recovery of stale `PROCESSING` rows after interruption.

Status lifecycle for each track:

- `PENDING`
- `PROCESSING`
- `COMPLETED`
- `FAILED`

Interrupted runs are recovered with `recover_stale_processing(max_age_seconds)` which converts old `PROCESSING` rows back to `PENDING`.

## Schema

### `albums`

- `id` (PK)
- `navidrome_album_id` (UNIQUE)
- `name`, `artist`, `artist_id`, `year`, `song_count`
- `raw_metadata_json`
- `last_synced_at`, `created_at`, `updated_at`

### `tracks`

- `id` (PK)
- `navidrome_track_id` (UNIQUE)
- `album_id` (FK -> `albums.id`, `ON DELETE CASCADE`)
- `title`, `artist`, `artist_id`, `album_name`, `duration_seconds`, `year`, `suffix`, `path`
- `raw_metadata_json`
- `status` (`PENDING|PROCESSING|COMPLETED|FAILED`)
- `status_updated_at`, `processing_started_at`, `last_processed_at`
- `processing_attempts`, `error_code`, `error_message`, `next_retry_at`
- `created_at`, `updated_at`

### `track_embeddings`

- `id` (PK)
- `track_id` (FK -> `tracks.id`, `ON DELETE CASCADE`)
- `embedding_kind` (`pooled` or `frame`)
- `model_name`, `model_version`, `dtype`
- `dim` (pooled vector length)
- `frames`, `frame_dim` (frame matrix shape)
- `pooling` (for pooled embeddings, e.g. `mean`)
- `embedding_blob` (float32 bytes)
- `created_at`
- Unique key: (`track_id`, `embedding_kind`, `model_name`, `model_version`, `pooling`)

### `genre_predictions` (optional)

- `id` (PK)
- `track_id` (FK -> `tracks.id`, `ON DELETE CASCADE`)
- `model_name`, `model_version`
- `labels_json`
- `scores_blob` (float32 bytes), `scores_dtype`, `scores_len`
- `created_at`
- Unique key: (`track_id`, `model_name`, `model_version`)

### `tag_predictions` (optional, schema v2)

- Same columns and unique key as `genre_predictions`.
- Stores the 50 Last.fm/MSD tags from MusiCNN, separate from Discogs genres.
- Schema v2 adds this table additively; upgrading a v1 database leaves existing rows untouched.

## Embedding Storage Strategy

The database supports storing both:

- Full frame-level matrix (`embedding_kind='frame'`) from EffNet output.
- Mean-pooled vector (`embedding_kind='pooled'`) for fast similarity retrieval.

Trade-offs:

- Storing pooled only:
	- Lower disk usage.
	- Fast reads for nearest-neighbor style similarity.
	- Loses temporal/frame detail.
- Storing frame-level only:
	- Preserves full signal representation for future models.
	- Larger storage and higher read cost.
	- Slower for basic similarity unless pooled at query time.
- Storing both (current design):
	- Best flexibility for future experimentation and production retrieval.
	- Higher storage cost, but avoids recomputation.

EffNet (1280-d) and MusiCNN (200-d) embeddings are keyed by `model_name`/`model_version`, so both families coexist in `track_embeddings` without overwriting each other.

Large numerical arrays are stored as binary float32 bytes, not JSON.

## Similarity report

`similarity_report.py` is read-only: it opens SQLite in `mode=ro`, never contacts Navidrome, and never imports Essentia/TensorFlow.

```bash
# Default: EffNet neighbors + Discogs genres
python similarity_report.py --limit 5

# MusiCNN neighbors + MSD tags
python similarity_report.py --embedding-model msd-musicnn --embedding-version 1 \
  --tag-model msd-musicnn --tag-version 1 --limit 5

# JSON with neighbors/genres off and tags only
python similarity_report.py --embedding-model msd-musicnn --embedding-version 1 \
  --tag-model msd-musicnn --tag-version 1 --neighbors 0 --genres 0 --tags 10 --json
```

Tag reporting is off unless `--tag-model`, `--tag-version`, or `--tags` is given, so existing reports are unchanged when MusiCNN is not used. The model name/version fall back to `SONGANALYSER_MUSICNN_MODEL_NAME` / `SONGANALYSER_MUSICNN_MODEL_VERSION` (`msd-musicnn` / `1` by default); `--tags 0` disables the section even when a tag model is supplied. Genre output remains controlled by `--genre-model`, `--genre-version`, and `--genres`.

The reported tags are Last.fm/MSD tags, not Discogs genres. Genres and tags are read from separate tables (`genre_predictions` and `tag_predictions`).

### Duplicate songs

Duplicate copies of the same song are common when the library contains the same album more than once (for example `ARTIFACTS:VØID` and `ARTIFACTS：VØID`, with different Navidrome IDs and sometimes translated titles or artist aliases). Deduplication is **on by default for the MusiCNN embedding model** (`--embedding-model msd-musicnn`, or the configured `SONGANALYSER_MUSICNN_MODEL_NAME`) and off for EffNet, so existing EffNet reports are unchanged.

- Two tracks are grouped when their cosine similarity is at least `--dedupe-threshold` (default `0.999`), or at least `--dedupe-metadata-threshold` (default `0.99`) *and* their normalized titles match with a matching album or artist. Normalization folds case, Unicode width, and punctuation.
- Only one representative (the lowest local track ID) is reported, with the other copies listed under `Duplicate copies:` / `duplicates`. Duplicate copies are also excluded from every `Similar tracks` list, so neighbors are unique songs. The JSON output includes a `deduplication` summary.
- Use `--no-dedupe` to restore the old behavior, or `--dedupe` to enable it for another embedding model. Thresholds must be between `-1` and `1`.

## Example Usage

```python
from db_manager import DatabaseManager

db = DatabaseManager("temp/songanalyser.db")
db.initialize()

album = {
		"id": "alb-1",
		"name": "Album One",
		"artist": "Artist A",
		"artist_id": "artist-1",
		"year": 2022,
		"song_count": 10,
}

track = {
		"id": "trk-1",
		"title": "Track One",
		"artist": "Artist A",
		"artist_id": "artist-1",
		"album_id": "alb-1",
		"album": "Album One",
		"duration": 212.5,
		"year": 2022,
		"suffix": "mp3",
		"path": "Artist A/Album One/Track One.mp3",
}

db.upsert_album(album)
track_id = db.upsert_track(track)

db.mark_track_processing(track_id)
db.save_embedding(
		track_id=track_id,
		embedding_kind="pooled",
		model_name="discogs-effnet",
		model_version="1.0",
		values=[0.1, 0.2, 0.3],
		pooling="mean",
)
db.mark_track_completed(track_id)

stats = db.get_processing_stats()
print(stats)

db.close()
```

## Running Tests

The test suite uses the Python standard library `unittest` and mocks Navidrome, the inference worker, and ffmpeg, so Essentia and the model files are **not** required:

```bash
.venv/bin/python -m unittest discover -s tests -p "test_*.py"
```

`numpy` is required because embedding/genre/tag outputs are validated in the parent process.

A real end-to-end smoke test runs automatically on the first pipeline invocation; use `--skip-smoke-test` only when you have another way to validate the worker.

## Navidrome Download and Transcoding

`NavidromeClient.download_track` supports server-side transcoding parameters while preserving the existing default behavior.

### API

```python
file_path = client.download_track(
	track,
	format="wav",              # optional Subsonic stream/download format
	max_bitrate=128,            # optional maxBitRate in kbps
	use_download_endpoint=False # False -> stream, True -> download
)
```

If no `format`/`max_bitrate` is provided, the method behaves like before and downloads the original stream format.

### Important behavior notes

- Subsonic/Navidrome supports requesting transcoding with `format` and downsampling hints with `maxBitRate`.
- The API does not guarantee explicit channel count or sample rate controls for audio streams.
- Requesting `format="wav"` does not guarantee WAV output: a server may ignore the hint and return its configured default (for example Ogg/Opus). The client then saves the file with the extension matching the delivered `Content-Type` so callers can detect it.
- The client validates WAV container integrity when WAV is actually delivered. Other formats are returned as-is for local normalization.
- Any remaining conversion to mono/16 kHz should be done locally if needed.

### Server prerequisites

- Navidrome must have FFmpeg available (for example configured via `ND_FFMPEGPATH` when required).
- Navidrome transcoding configuration affects behavior and performance (`DefaultDownsamplingFormat`, `Transcoding.*`, etc.).

### Audio inspection helper

Use `inspect_audio_file(path)` to inspect local output metadata. For WAV files it reports channels, sample rate, frames, and duration.

```python
info = client.inspect_audio_file(file_path)
print(info)
```

### Practical verification procedure

1. Download original audio (no format param) and inspect output.
2. Download with `format="wav"` and inspect channels/sample rate.
3. Try unsupported format and confirm the raised `NavidromeDownloadError`.
4. Simulate interruption (or network drop) and confirm no `.download` files remain.
5. If WAV is not mono 16 kHz, perform local conversion only for those files.