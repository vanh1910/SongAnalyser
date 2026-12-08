# Core Pipeline & Inference Reference

This document covers the core SongAnalyser runtime modules: [pipeline.py](../pipeline.py), [pipeline_config.py](../pipeline_config.py), [inference_worker.py](../inference_worker.py), [lib_manager.py](../lib_manager.py), and [main.py](../main.py).

---

## 1. Pipeline Orchestration (`pipeline.py`)

`pipeline.py` is the main application entrypoint. It executes sequentially on one track at a time and coordinates initialization, Navidrome sync, queue selection, isolated worker inference, validation, persistence, and cleanup.

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--mode {full,test}` | `full` | Run mode. In `test` mode, if `--max-tracks` is `0` or unset (`<= 0`), `SONGANALYSER_TEST_MAX_TRACKS` (default `5`) is applied. |
| `--max-tracks N` | `None` | Override `SONGANALYSER_MAX_TRACKS_PER_RUN` (`0` means unlimited in `full` mode, or `SONGANALYSER_TEST_MAX_TRACKS` in `test` mode). |
| `--no-genre` | `False` | Disable Discogs 400-class genre prediction (`SONGANALYSER_ENABLE_GENRE=false`). |
| `--enable-musicnn` | `False` | Enable opt-in MusiCNN 200-d embeddings and 50 MSD tags alongside EffNet. |
| `--backfill-musicnn` | `False` | Select `COMPLETED` tracks missing MusiCNN frame embeddings and process them with `scope="musicnn"` only (implies `--enable-musicnn`). |
| `--skip-sync` | `False` | Skip Phase B album/track sync. Still initializes `NavidromeClient` and calls `test_connection()`. |
| `--skip-smoke-test` | `False` | Skip the 10-second synthetic audio smoke test during Phase A initialization. |
| `--repair-missing` | `False` | After primary queue selection, also reprocess `COMPLETED` tracks missing EffNet frame embeddings for the configured model name/version. |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | `None` | Override `SONGANALYSER_LOG_LEVEL`. |

### Exit Codes

| Constant | Code | Meaning |
| --- | ---: | --- |
| `EXIT_OK` | `0` | Pipeline completed (individual track failures are recorded in SQLite and still return `0`). |
| `EXIT_UNEXPECTED` | `1` | Unhandled exception or interactive interruption (`KeyboardInterrupt` / `SIGTERM`). |
| `EXIT_CONFIG` | `2` | `PipelineInitializationError`, `NavidromeAPIError`, or `NavidromeNetworkError` during initialization. |
| `EXIT_AUTH` | `3` | `NavidromeConfigError` or `NavidromeAuthenticationError` during initialization or sync. |

### Queue Selection (`_iter_queue` & `iter_eligible_tracks`)

`iter_eligible_tracks()` emits tracks from up to three passes, stopping as soon as `max_tracks_per_run` is reached (when `> 0`):

1. **Primary queue** (`scope="both"`): `db.get_unprocessed_tracks()` yields `PENDING` tracks and `FAILED` tracks whose `next_retry_at <= now`. Any `FAILED` track with `processing_attempts >= max_retries` is skipped (`skipped_retry_exhausted`) and tracked in `skip_ids`.
2. **Repair pass** (`--repair-missing`, `scope="both"`): `db.get_tracks_missing_embedding(..., embedding_kind="frame")` filtered to `status == "COMPLETED"` for `(embedding_model_name, embedding_model_version)`.
3. **MusiCNN backfill pass** (`--backfill-musicnn`, `scope="musicnn"`): `db.get_tracks_missing_embedding(..., embedding_kind="frame")` filtered to `status == "COMPLETED"` for `(musicnn_model_name, musicnn_model_version)`.

`_iter_queue()` prevents skipped rows (such as retry-exhausted `FAILED` tracks) from clogging fixed-size queries: when a fetch window returns no unskipped candidates and the table isn't exhausted, it doubles the fetch window up to `MAX_SELECTION_WINDOW = 2000`.

### Processing Scopes & Per-Track Execution (`process_track`)

`_families_for_scope(config, scope)` maps `ProcessingScope` (`"effnet"`, `"musicnn"`, `"both"`) to the ordered list of worker invocations:
- `"effnet"` -> `("effnet",)`
- `"musicnn"` -> `("musicnn",)` (raises `TrackProcessingError("musicnn_disabled", ...)` if MusiCNN is disabled)
- `"both"` -> `("effnet", "musicnn")` when `config.enable_musicnn` is `True`, otherwise `("effnet",)`

Inside `process_track()`:
1. Creates `<temp_root>/runs/<track_id>-<uuid8>/` and calls `db.mark_track_processing(track_id)`.
2. Downloads audio via `client.download_track()` with `format=config.download_format`, `max_bitrate=config.download_max_bitrate`, `use_download_endpoint=config.use_download_endpoint`.
3. Calls `_prepare_audio()`: inspects the file via `client.inspect_audio_file()`. If it is already a valid WAV (`format == "wav"` and `valid == True`), it is passed directly to the worker. Otherwise, `_ffmpeg_normalize()` converts it to PCM16 (`pcm_s16le`) at `target_channels` / `target_sample_rate` with `AUDIO_PREP_TIMEOUT_SECONDS = 300`.
4. Runs `run_worker()` once per family in `families`, writing artifacts inside the track's `run_dir`:
   - EffNet: `embedding.npy`, optional `genre.npy`, `result.json`
   - MusiCNN: `musicnn_embedding.npy`, `tag.npy`, `musicnn_result.json`
5. Validates outputs in the parent process (`validate_embedding_file`, `validate_genre_file`, `validate_tag_file`) and persists both `frame` and mean-`pooled` embeddings plus mean-pooled genre/tag predictions (`_persist_track_results`, `_persist_musicnn_results`).
6. Calls `db.mark_track_completed(track_id)`. Note that `--backfill-musicnn` temporarily moves a `COMPLETED` track to `PROCESSING` and back to `COMPLETED` (updating `last_processed_at`) without rewriting EffNet/genre rows.
7. Removes all tracked artifacts and `run_dir` in `finally` via `_cleanup_artifacts()`.

### Failure Classification (`_classify_failure`)

Track-level exceptions are truncated to `MAX_ERROR_MESSAGE = 2000` characters and recorded via `db.mark_track_failed(..., retry_after_seconds=config.retry_delay_seconds, error_code=...)`:

| Exception / Condition | `error_code` |
| --- | --- |
| `TrackProcessingError` (ffmpeg missing/timeout/non-zero, worker timeout/launch/non-zero/bad output, label length mismatch, `musicnn_disabled`) | `exc.error_code` (`audio_invalid`, `audio_prep_failed`, `inference_timeout`, `worker_launch_failed`, `inference_failed`, `invalid_output`, `musicnn_disabled`) |
| `NavidromeAuthenticationError` | Reset to `PENDING` and re-raised (aborts run with exit `3`) |
| `KeyboardInterrupt` / `SIGTERM` | Reset to `PENDING` and re-raised (exits `1`) |
| `NavidromeDownloadError` | `download_failed` |
| `NavidromeNetworkError` | `network_error` |
| `NavidromeAPIError` | `navidrome_error` |
| `PipelineInitializationError` (parent `.npy` validation failure) | `invalid_output` |
| `sqlite3.Error` | `db_error` |
| Any other `Exception` | `unknown_error` |

---

## 2. Configuration (`pipeline_config.py`)

`PipelineConfig` is a frozen dataclass built by `PipelineConfig.from_env()`. Truthy boolean values are `"1"`, `"true"`, `"yes"`, `"y"`, `"on"` (case-insensitive).

### Environment Variables

| Variable | Code Default | Description |
| --- | --- | --- |
| `NAVIDROME_URL` | *(required)* | Base Navidrome server URL (read by `NavidromeClient`) |
| `NAVIDROME_USERNAME` | *(required)* | Navidrome username (read by `NavidromeClient`) |
| `NAVIDROME_PASSWORD` | *(required)* | Navidrome password (read by `NavidromeClient`) |
| `SONGANALYSER_DB_PATH` | `temp/songanalyser.db` | SQLite database path (relative to repo root) |
| `SONGANALYSER_TEMP_DIR` | `temp` | Temp workspace directory (see [ARCHITECTURE.md](ARCHITECTURE.md#path-resolution--songanalyser_temp_dir) for CWD caveat) |
| `SONGANALYSER_MODEL_DIR` | `models` | Directory containing `.pb` and `.json` model files |
| `SONGANALYSER_EFFNET_MODEL` | `discogs-effnet-bs64-1.pb` | EffNet graph filename inside `MODEL_DIR` |
| `SONGANALYSER_GENRE_MODEL` | `genre_discogs400-discogs-effnet-1.pb` | Discogs 400 genre classifier graph filename |
| `SONGANALYSER_GENRE_LABELS` | `genre_discogs400-discogs-effnet-1.json` | 400 genre labels (`{"classes": [...]}` or plain JSON list) |
| `SONGANALYSER_MUSICNN_MODEL` | `msd-musicnn-1.pb` | MusiCNN graph filename inside `MODEL_DIR` |
| `SONGANALYSER_MUSICNN_LABELS` | `msd-musicnn-1.json` | 50 MSD tag labels (`{"classes": [...]}` or plain JSON list) |
| `SONGANALYSER_WORKER_PYTHON` | `sys.executable` | Python executable used to launch `inference_worker.py` |
| `SONGANALYSER_ENABLE_GENRE` | `true` | Enable/disable Discogs genre classification |
| `SONGANALYSER_ENABLE_MUSICNN` | `false` | Enable/disable opt-in MusiCNN embeddings + tags |
| `SONGANALYSER_MAX_TRACKS_PER_RUN` | `0` | Max tracks per run (`0` = unlimited) |
| `SONGANALYSER_TEST_MAX_TRACKS` | `5` | Track limit applied in `--mode test` when `max_tracks_per_run <= 0` |
| `SONGANALYSER_BATCH_SIZE` | `50` | Initial queue selection batch size |
| `SONGANALYSER_TIMEOUT` | `600` | Per-worker inference timeout in seconds |
| `SONGANALYSER_SMOKE_TEST_TIMEOUT` | `180` | Startup smoke test worker timeout in seconds |
| `SONGANALYSER_SKIP_SMOKE_TEST` | `false` | Skip startup synthetic audio smoke test |
| `SONGANALYSER_RETRY_DELAY_SECONDS` | `60` | Cooldown before a `FAILED` track becomes retry-eligible |
| `SONGANALYSER_MAX_RETRIES` | `3` | Max attempts before `FAILED` tracks are skipped |
| `SONGANALYSER_STALE_PROCESSING_SECONDS` | `1800` | Age threshold to recover stale `PROCESSING` rows back to `PENDING` |
| `SONGANALYSER_DOWNLOAD_FORMAT` | `wav` | Requested Subsonic transcode format |
| `SONGANALYSER_DOWNLOAD_MAX_BITRATE` | unset (`None`) | Optional Subsonic `maxBitRate` parameter in kbps |
| `SONGANALYSER_USE_DOWNLOAD_ENDPOINT` | `false` | Use Subsonic `download` endpoint instead of `stream` |
| `SONGANALYSER_TARGET_SR` | `16000` | Target sample rate passed to `MonoLoader` and `ffmpeg` |
| `SONGANALYSER_TARGET_CHANNELS` | `1` | Channel count used when `ffmpeg` fallback runs |
| `SONGANALYSER_MAX_SECONDS` | `0` | Audio truncation cap in seconds (`0` = full track) |
| `SONGANALYSER_FFMPEG` | `ffmpeg` | `ffmpeg` binary name or path for fallback normalization |
| `SONGANALYSER_TOP_N` | `10` | Number of top genre/tag labels logged at `DEBUG` level |
| `SONGANALYSER_THREADS` | `1` *(note: `.env.example` sets `4`)* | Thread count for TF/OMP/MKL/OpenBLAS in the worker |
| `SONGANALYSER_LOG_LEVEL` | `INFO` | Root logger level |
| `SONGANALYSER_EMBED_MODEL_NAME` | `discogs-effnet-bs64` | `model_name` stored for EffNet embeddings |
| `SONGANALYSER_EMBED_MODEL_VERSION` | `1` | `model_version` stored for EffNet embeddings |
| `SONGANALYSER_GENRE_MODEL_NAME` | `genre-discogs400-discogs-effnet` | `model_name` stored for genre predictions |
| `SONGANALYSER_GENRE_MODEL_VERSION` | `1` | `model_version` stored for genre predictions |
| `SONGANALYSER_MUSICNN_MODEL_NAME` | `msd-musicnn` | `model_name` stored for MusiCNN embeddings & tags |
| `SONGANALYSER_MUSICNN_MODEL_VERSION` | `1` | `model_version` stored for MusiCNN embeddings & tags |

`PipelineConfig.thread_env()` injects `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS` (all set to `str(self.threads)`), and `TF_CPP_MIN_LOG_LEVEL="2"` into the worker subprocess environment.

---

## 3. Inference Specification & Worker (`inference_worker.py`)

`inference_worker.py` runs one model family per subprocess invocation so TensorFlow memory is reclaimed after each call and crashes/timeouts stay isolated.

### Subprocess Environment & Audio Preprocessing

- **Thread limits before imports**: `_set_thread_limits()` sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `TF_NUM_INTRAOP_THREADS`, `TF_NUM_INTEROP_THREADS`, and `TF_CPP_MIN_LOG_LEVEL="2"` via `os.environ.setdefault` *before* importing `numpy` or `essentia`.
- **Essentia logging**: `essentia.log.warningActive = False` and `essentia.log.infoActive = False`.
- **Audio loading**: `essentia.standard.MonoLoader(filename=..., sampleRate=target_sr, resampleQuality=4)()`, using `16000 Hz` mono `PCM_16` WAV input (truncated to `target_sr * max_seconds` if `max_seconds > 0`).

### Model Architecture & Tensor Contracts

> [!IMPORTANT]
> Do not alter the model architectures, tensor I/O node names, or EffNet patch/batch parameters below. Output row count `N` varies with track duration; never hardcode `N` or silently reshape mismatched arrays—report discrepancies instead.

#### EffNet Family (`--model-family effnet`)

- **Embedding (`TensorflowPredictEffnetDiscogs`)**:
  - Model: `discogs-effnet-bs64-1.pb`
  - Input node (`--effnet-input`): `serving_default_melspectrogram`
  - Output node (`--effnet-output`): `PartitionedCall:1`
  - Internal parameters fixed in code: `patchHopSize=62`, `batchSize=64`, `lastPatchMode="discard"`, `lastBatchMode="same"` (matching Essentia's `frameSize=512`, `hopSize=256`, `numberBands=96` mel-spectrogram configuration).
  - Expected output: `(N, 1280)` `float32`, finite, `N > 0`.
- **Genre Classifier (`TensorflowPredict2D`, when `--enable-genre`)**:
  - Model: `genre_discogs400-discogs-effnet-1.pb` (labels: `genre_discogs400-discogs-effnet-1.json`, 400 classes)
  - Input node (`--genre-input`): `serving_default_model_Placeholder` (fed with the `(N, 1280)` EffNet embedding)
  - Output node (`--genre-output-node`): `PartitionedCall:0`
  - Expected output: `(N, 400)` `float32`, finite, matching `N` rows with the embedding.

#### MusiCNN Family (`--model-family musicnn`)

- **Embedding & Tags (`TensorflowPredictMusiCNN`)**:
  - Model: `msd-musicnn-1.pb` (labels: `msd-musicnn-1.json`, 50 Last.fm/MSD tags)
  - Embedding node (`--musicnn-embedding-node`): `model/dense/BiasAdd` -> `(N, 200)` `float32`, finite, `N > 0`.
  - Tag node (`--musicnn-tag-node`, when `--enable-tags`): `model/Sigmoid` -> `(N, 50)` `float32`, finite, matching `N` rows with the embedding.
  - Both predictions invoke `TensorflowPredictMusiCNN` separately over the same loaded `audio` buffer.

### Worker CLI & `result.json` Contract

Required arguments: `--audio-path`, `--embedding-output`, `--result-json`, plus `--effnet-model` (for `effnet`) or `--musicnn-model` (for `musicnn`). Optional: `--enable-genre --genre-model ... --genre-output ...`, `--enable-tags --tag-output ...`, `--threads`, `--target-sr`, `--max-seconds`, and node override flags.

- **Success (`exit 0`)**: Writes `.npy` arrays (`allow_pickle=False` readable) and writes JSON to `--result-json` and `stdout` with `{"success": true, "model_family": ..., "embedding_path": ..., "embedding_shape": [N, D], "embedding_dtype": "float32", ...}`.
- **Failure (`exit 1`)**: Writes `{"success": false, "error": "...", "traceback": "..."}` to `--result-json` and `stdout`.
- **Startup smoke test (`run_smoke_test`)**: Generates a 10-second (`SMOKE_TEST_SECONDS = 10.0`), 440 Hz mono PCM16 WAV (`_synth_smoke_wav`) and runs every enabled family with `SONGANALYSER_SMOKE_TEST_TIMEOUT` before touching library tracks.

---

## 4. Navidrome Client (`lib_manager.py`) & Probe (`main.py`)

`NavidromeClient` talks to Subsonic REST API `1.16.1` (`CLIENT_ID = "songanalyser"`, `REQUEST_TIMEOUT = 15` seconds).

### Methods

- `test_connection()`: Calls `ping` and raises on config, auth, API, or network errors.
- `get_all_albums()`: Pages `getAlbumList2` in chunks of `200`, trying `type="alphabetical"` and falling back to `type="newest"` if the server reports `"not implemented"`.
- `get_album_tracks(album_id)`: Calls `getAlbum` and normalizes single-dict vs list `song` payloads into `{id, title, artist, artist_id, album_id, album, duration, year, suffix, path}`.
- `download_track(track, temp_dir=None, *, format=None, max_bitrate=None, use_download_endpoint=False, chunk_size=8192)`:
  - Streams to `<safe_title>_<id>.download` and atomically renames on completion (removing partial `.download` / final files on error).
  - Detects XML/JSON/text error payloads disguised as HTTP 200 downloads (`_raise_if_binary_error_payload`).
  - Checks `Content-Length` completeness when provided.
  - Because servers may ignore `format="wav"` and return their configured default (e.g. Ogg/Opus), `_CONTENT_TYPE_EXTENSIONS` maps the delivered `Content-Type` to a truthful extension (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`, `.aac`).
  - Validates WAV integrity via `wave.open()` only when WAV is actually delivered; other formats are returned as-is for `ffmpeg` normalization in `pipeline.py`.
- `inspect_audio_file(file_path)`: Reports `exists`, `suffix`, `size_bytes`, `valid`, and for `.wav` files, `format="wav"`, `channels`, `sample_rate`, `frames`, `duration_seconds`.
- `cleanup_temp_file(file_path)`: Deletes files strictly inside `self.temp_dir` (refusing paths outside it).

### Exception Hierarchy

- `NavidromeConfigError(ValueError)` — missing `NAVIDROME_URL` / `NAVIDROME_USERNAME` / `NAVIDROME_PASSWORD`
- `NavidromeAuthenticationError(PermissionError)` — HTTP `401` or Subsonic error codes `40`, `41`, `50`
- `NavidromeAPIError(RuntimeError)` — HTTP `>= 400`, malformed JSON/Subsonic envelope, or non-ok status
- `NavidromeNetworkError(ConnectionError)` — `requests` timeout or connection failure
- `NavidromeDownloadError(RuntimeError)` — missing track ID, non-audio payload, empty/truncated download, or invalid WAV

### `main.py`

[main.py](../main.py) is only a 19-line standalone script that tests `NavidromeClient` (`test_connection()`, `get_all_albums()`, `get_album_tracks()`, `download_track()`, `cleanup_temp_file()`). It is not part of the processing pipeline.
