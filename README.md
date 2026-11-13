# SongAnalyser

## Overview

This project currently includes:

- A Navidrome/Subsonic client in `libManager.py` for library access and temporary downloads.
- A local SQLite database manager in `db_manager.py` for metadata, processing state, embeddings, and optional genre predictions.

The database layer is intentionally simple and explicit (no ORM) to keep maintenance easy and behavior predictable.

## Database Architecture

`DatabaseManager` is a single entry point responsible for:

- Connection lifecycle (`connect`, `close`, context manager support).
- Schema initialization and indexing (`initialize`).
- Idempotent album/track upserts.
- Processing queue and state transitions.
- Embedding and genre prediction persistence.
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

Large numerical arrays are stored as binary float32 bytes, not JSON.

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

The test suite uses Python standard library `unittest`:

```bash
python -m unittest discover -s tests -p "test_*.py"
```