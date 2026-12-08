# SQLite Database & Similarity Reporting Reference

This document covers persistence in [db_manager.py](../db_manager.py) and read-only reporting in [similarity_report.py](../similarity_report.py).

---

## 1. Track Status Lifecycle

```mermaid
stateDiagram-v2
    [*] --> PENDING: upsert_track() (new row)
    PENDING --> PROCESSING: mark_track_processing()
    PROCESSING --> COMPLETED: mark_track_completed()
    PROCESSING --> FAILED: mark_track_failed() (+attempts, next_retry_at)
    PROCESSING --> PENDING: recover_stale_processing() or SIGTERM / Ctrl-C / AuthError
    FAILED --> PROCESSING: retry after next_retry_at (attempts < max_retries)
    FAILED --> FAILED: skipped when attempts >= max_retries
    COMPLETED --> PROCESSING: --repair-missing or --backfill-musicnn
```

- Re-sync (`upsert_track`) updates metadata columns (`album_id`, `title`, `artist`, `artist_id`, `album_name`, `duration_seconds`, `year`, `suffix`, `path`, `raw_metadata_json`, `updated_at`) and **never** resets `status` or error fields on existing rows.
- `recover_stale_processing(max_age_seconds)` resets `PROCESSING` rows whose `processing_started_at <= now - max_age_seconds` back to `PENDING` (clearing `processing_started_at`).
- `get_processing_stats()` returns counts for `pending`, `processing`, `completed`, `failed`, `retryable_failed`, and `processing_total`.

---

## 2. SQLite Schema (Version 2)

`DatabaseManager` connects with `PRAGMA foreign_keys = ON` and `PRAGMA journal_mode = WAL`, wrapping writes in explicit `BEGIN` / `COMMIT` / `ROLLBACK` transactions (`transaction()`).

### Tables

#### `schema_version`
Single-row table (`id INTEGER PRIMARY KEY CHECK (id = 1)`) storing `version` (currently `2`) and `updated_at`. Upgrading a v1 DB adds `tag_predictions` additively without altering existing rows.

#### `albums`
| Column | Type / Constraints | Notes |
| --- | --- | --- |
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Local row ID |
| `navidrome_album_id` | `TEXT NOT NULL UNIQUE` | Navidrome album ID |
| `name`, `artist`, `artist_id` | `TEXT` | Normalized album fields |
| `year`, `song_count` | `INTEGER` | Optional album metadata |
| `raw_metadata_json` | `TEXT NOT NULL` | Sorted JSON snapshot |
| `last_synced_at`, `created_at`, `updated_at` | `TEXT NOT NULL` | UTC ISO-8601 timestamps |

#### `tracks`
| Column | Type / Constraints | Notes |
| --- | --- | --- |
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Local row ID |
| `navidrome_track_id` | `TEXT NOT NULL UNIQUE` | Navidrome track ID |
| `album_id` | `INTEGER NOT NULL` FK -> `albums(id) ON DELETE CASCADE` | Placeholder album created if missing |
| `title`, `artist`, `artist_id`, `album_name`, `suffix`, `path` | `TEXT` | Track metadata |
| `duration_seconds` | `REAL` | Track duration |
| `year` | `INTEGER` | Release year |
| `raw_metadata_json` | `TEXT NOT NULL` | Sorted JSON snapshot |
| `status` | `TEXT NOT NULL DEFAULT 'PENDING'` | `CHECK (status IN ('PENDING', 'PROCESSING', 'COMPLETED', 'FAILED'))` |
| `status_updated_at`, `created_at`, `updated_at` | `TEXT NOT NULL` | UTC ISO-8601 timestamps |
| `processing_started_at`, `last_processed_at`, `next_retry_at` | `TEXT` | Lifecycle timestamps |
| `processing_attempts` | `INTEGER NOT NULL DEFAULT 0` | Incremented only on `mark_track_failed()` |
| `error_code`, `error_message` | `TEXT` | Cleared when marked `COMPLETED` |

#### `track_embeddings`
| Column | Type / Constraints | Notes |
| --- | --- | --- |
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Local row ID |
| `track_id` | `INTEGER NOT NULL` FK -> `tracks(id) ON DELETE CASCADE` | Owning track |
| `embedding_kind` | `TEXT NOT NULL` | `CHECK (embedding_kind IN ('pooled', 'frame'))` |
| `model_name`, `model_version`, `dtype` | `TEXT NOT NULL` | E.g. `discogs-effnet-bs64` / `1` / `float32` or `msd-musicnn` / `1` / `float32` |
| `dim` | `INTEGER` | Set for `pooled` rows (`1280` or `200`) |
| `frames`, `frame_dim` | `INTEGER` | Set for `frame` rows (`N` and `1280` or `200`) |
| `pooling` | `TEXT` | `"mean"` for `pooled` rows; `NULL` for `frame` rows |
| `embedding_blob` | `BLOB NOT NULL` | Little-endian IEEE 754 `float32` bytes |
| `created_at` | `TEXT NOT NULL` | UTC ISO-8601 timestamp |

Unique constraint: `(track_id, embedding_kind, model_name, model_version, pooling)`. Because SQLite treats `NULL` values as distinct in `UNIQUE` constraints, `save_embedding()` performs an explicit `UPDATE ... WHERE ... AND pooling IS ?` before `INSERT`, and `DatabaseManager.initialize()` collapses any historical duplicate rows by `MAX(id)` grouped with `IFNULL(pooling, '')`.

#### `genre_predictions` and `tag_predictions`
Both tables share the exact same schema (`tag_predictions` added in schema v2 for MusiCNN's 50 Last.fm/MSD tags so Discogs genres are never overwritten):

| Column | Type / Constraints | Notes |
| --- | --- | --- |
| `id` | `INTEGER PRIMARY KEY AUTOINCREMENT` | Local row ID |
| `track_id` | `INTEGER NOT NULL` FK -> `tracks(id) ON DELETE CASCADE` | Owning track |
| `model_name`, `model_version` | `TEXT NOT NULL` | Unique with `track_id` |
| `labels_json` | `TEXT NOT NULL` | JSON list of class labels |
| `scores_blob` | `BLOB NOT NULL` | Little-endian `float32` score vector |
| `scores_dtype` | `TEXT NOT NULL` | `"float32"` |
| `scores_len` | `INTEGER NOT NULL` | Number of classes (`400` genres or `50` tags) |
| `created_at` | `TEXT NOT NULL` | UTC ISO-8601 timestamp |

Unique constraint: `(track_id, model_name, model_version)`.

### Indexes
- `idx_tracks_status_queue` on `tracks(status, next_retry_at, processing_started_at)`
- `idx_track_embeddings_track_kind` on `track_embeddings(track_id, embedding_kind)`
- `idx_genre_predictions_track` on `genre_predictions(track_id)`
- `idx_tag_predictions_track` on `tag_predictions(track_id)`

### Binary Serialization Helpers
`db_manager.py` packs and unpacks vectors/matrices with Python's `struct` module (`<Nf` little-endian `float32`):
- `serialize_float32_vector(values)` -> `(bytes, dim)`
- `deserialize_float32_vector(blob, dim)` -> `list[float]`
- `serialize_float32_matrix(values)` -> `(bytes, frames, frame_dim)`
- `deserialize_float32_matrix(blob, frames, frame_dim)` -> `list[list[float]]`

---

## 3. Similarity Reporting (`similarity_report.py`)

`similarity_report.py` opens SQLite in read-only mode (`file:<path>?mode=ro`), loads `.env` via `load_env()`, and runs without Navidrome or Essentia/TensorFlow.

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `--db PATH` | `SONGANALYSER_DB_PATH` or `temp/songanalyser.db` | SQLite DB path (relative to repo root) |
| `--embedding-model NAME` | `SONGANALYSER_EMBED_MODEL_NAME` (`discogs-effnet-bs64`) | Pooled embedding `model_name` |
| `--embedding-version VER` | `SONGANALYSER_EMBED_MODEL_VERSION` (`1`) | Pooled embedding `model_version` |
| `--genre-model NAME` | `SONGANALYSER_GENRE_MODEL_NAME` (`genre-discogs400-discogs-effnet`) | Genre prediction `model_name` |
| `--genre-version VER` | `SONGANALYSER_GENRE_MODEL_VERSION` (`1`) | Genre prediction `model_version` |
| `--tag-model NAME` | `SONGANALYSER_MUSICNN_MODEL_NAME` (`msd-musicnn`) | Tag prediction `model_name` (providing any `--tag-*` flag enables tag output) |
| `--tag-version VER` | `SONGANALYSER_MUSICNN_MODEL_VERSION` (`1`) | Tag prediction `model_version` |
| `--pooling KIND` | `mean` | Preferred `pooling` value (`preferred > NULL > other`) |
| `--neighbors N` | `10` | Top-N similar tracks per track (`0` disables) |
| `--genres N` | `10` | Top-N genre labels per track (`0` disables) |
| `--tags N` | `None` (`10` if tag flags given, else `0`) | Top-N MSD tag labels per track (`0` disables) |
| `--limit N` | `0` | Cap output to the first `N` reported tracks (`0` = all) |
| `--min-similarity FLOAT` | `None` | Exclude neighbors with cosine similarity `< FLOAT` |
| `--dedupe` / `--no-dedupe` | Auto (`True` iff `embedding_model == SONGANALYSER_MUSICNN_MODEL_NAME`) | Collapse duplicate songs into a single representative |
| `--dedupe-threshold FLOAT` | `0.999` | Cosine threshold (`[-1, 1]`) for unconditional duplicate grouping |
| `--dedupe-metadata-threshold FLOAT` | `0.99` | Cosine threshold (`[-1, 1]`) when normalized title matches and album or artist matches |
| `--show-missing` | `False` | Print tracks whose pooled embeddings were skipped/unusable |
| `--json` | `False` | Emit structured JSON to `stdout` instead of formatted text |

Exit codes: `0` success, `1` SQLite read failure, `2` DB file not found or threshold outside `[-1, 1]`.

### Vector Preparation & Duplicate Collapsing

- `prepared_vectors()` keeps only tracks whose pooled vector length matches the most common embedding dimension across the selected model rows, then L2-normalizes non-zero rows for cosine similarity (`normalized @ normalized[index]`, self excluded).
- `find_duplicate_groups()` uses union-find over pairs meeting either:
  1. `cosine >= --dedupe-threshold` (default `0.999`), or
  2. `cosine >= --dedupe-metadata-threshold` (default `0.99`) **and** matching `normalize_metadata(title)` plus matching `normalize_metadata(album)` or `normalize_metadata(artist)` (`NFKC` + `casefold()` + punctuation stripped).
- The lowest local `track.id` in each component is chosen as the representative; duplicate copies are omitted from `tracks[]` and excluded from all `similar` neighbor lists.

### JSON Output Schema (`--json`)

```json
{
  "database": "/abs/path/to/songanalyser.db",
  "embedding": {"model": "msd-musicnn", "version": "1", "pooling": "mean", "tracks": 100},
  "genre": {"model": "genre-discogs400-discogs-effnet", "version": "1", "tracks": 100},
  "total_tracks": 100,
  "skipped_embeddings": [{"track_id": 12, "reason": "..."}],
  "deduplication": {
    "enabled": true,
    "model": "msd-musicnn",
    "audio_threshold": 0.999,
    "metadata_threshold": 0.99,
    "groups": 2,
    "duplicate_tracks": 2,
    "reported_tracks": 98
  },
  "tag": {"model": "msd-musicnn", "version": "1", "tracks": 100},
  "skipped_tags": [],
  "tracks": [
    {
      "id": 1,
      "navidrome_track_id": "trk-1",
      "title": "...",
      "artist": "...",
      "album": "...",
      "status": "COMPLETED",
      "pooling": "mean",
      "duplicates": [{"id": 55, "navidrome_track_id": "...", "title": "...", "artist": "...", "album": "...", "similarity": 0.9995}],
      "similar": [{"id": 2, "title": "...", "artist": "...", "album": "...", "similarity": 0.912345}],
      "genres": [{"label": "Electronic---Ambient", "score": 0.42}],
      "tags": [{"label": "ambient", "score": 0.78}]
    }
  ]
}
```

`deduplication` and `duplicates` are present only when deduplication is enabled; `tag`, `skipped_tags`, and `tags` are present only when `tag_limit > 0`.
