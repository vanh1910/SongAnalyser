# Music Database Migration Plan

Status: **Phases 1–3 implemented (DDL/config/source filtering, pure transforms, idempotent PostgreSQL persistence/CLI, and full/test modes with a local SQLite checkpoint), plus Phase 4, the separate read-only genre-prediction migration, and Phase 5, the separate Cover Art Archive migration.** The DDL and persistence path were validated against a temporary PostgreSQL 15 container; they have not yet been run against a persistent production target.

## Confirmed Design Decisions

| Area | Decision |
| --- | --- |
| Source DB (`temp/songanalyser.db`) | Strictly **read-only** (`?mode=ro`, `PRAGMA query_only = ON`). No schema or row changes to SQLite. |
| Track inclusion filter | **MBID required + Discogs-EffNet required.** Skip tracks without a pooled `discogs-effnet-bs64` embedding and skip tracks without a resolved AcoustID/MusicBrainz recording MBID. |
| Embedding payload | **Discogs-EffNet (`discogs-effnet-bs64` v1 `mean`, 1280-d) only**, L2-normalized to unit length and stored as **little-endian `float16`** (`<f2`, `2,560` bytes) in `track_embeddings.vector_blob`. |
| Excluded data | No MusiCNN embeddings, no frame-level embeddings, no Discogs tag tables, no PostgreSQL `track_similarities` table, and no PostgreSQL staging/audit/lease tables. Stored top-10 genre predictions are migrated by the separate Phase 4 pipeline into `track_genres`, keyed by a real `tracks.id` foreign key. Cover-art images are migrated by the separate Phase 5 pipeline into `track_release_cover_art`. |
| Relations (`tracks` & `artists`) | Simplify MusicBrainz `url` relations from 13-key raw objects into `[{"type": "...", "url": "..."}]` (excluding `ended: true`), stored in `relations JSONB` on both `tracks` and `artists`. |
| Audio handling | Reuse `lib_manager.NavidromeClient.download_track()`, process one temporary file at a time, delete in `finally`. No durable audio cache and no audio file tag writes. |
| PostgreSQL access | Raw parameterized SQL via `psycopg[binary]` (no ORM). |

### Observed Baseline (from repo snapshot)

- Source SQLite (`temp/songanalyser.db`, schema v2): `17,421` tracks (`17,414` `COMPLETED`, `6` `FAILED`, `1` `PROCESSING`); `17,415` pooled `discogs-effnet-bs64` v1 `mean` 1280-d embeddings (`float32`).
- Existing 100-track PoC (`migration/output/poc-20261129T025406236152Z-random-100.json`): `75` matched with MBIDs, `25` `no_match` (skipped under the new design), `0` failed.
- Observed MusicBrainz `relations` across `migration/output/*.json`: 100% are `target-type: "url"` entries (`0` non-URL), with `49` entries marked `ended: true`.

---

## Architecture Overview

```mermaid
flowchart LR
    DB[("SQLite (mode=ro)\ntemp/songanalyser.db")] -->|"Phase 1: pooled discogs-effnet-bs64\n(dim=1280) filter"| SEL["Track Selector"]
    SEL -->|"Phase 2: Navidrome download\n+ fpcalc + AcoustID/MB"| MB{"Valid MBID\nresolved?"}
    MB -->|"No (no_match / error)"| SKIP["Skip track\n(not written to Postgres)"]
    MB -->|"Yes"| XFORM["Pick primary MBID + variants\nSimplify track & artist relations\nL2-norm -> float16 (2,560 B)"]
    XFORM -->|"Phase 3: 1 short tx per track"| PG[("PostgreSQL\n5 target tables + pg_trgm")]
```

### Reusable Existing Components

| Existing Symbol | Role in Simplified Migration |
| --- | --- |
| `lib_manager.NavidromeClient` (`download_track`, `inspect_audio_file`, `cleanup_temp_file`) | One-track-at-a-time download, validation, and temp cleanup |
| `db_manager.deserialize_float32_vector` | Decode SQLite `float32` 1280-d pooled embedding blobs |
| `similarity_report.normalize_metadata` | NFKC + casefold + punctuation folding for `norm_title` / `norm_artist` |
| `migration/config.py`, `migration/fingerprint.py`, `migration/metadata_provider.py` | Env config loading, Chromaprint (`fpcalc`), rate-limited AcoustID & MusicBrainz clients |

---

## Target PostgreSQL Schema (`migration/sql/0001_init.sql`)

PostgreSQL holds only the 5 clean target tables below—no staging, review, or audit tables.

```sql
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- 1. Canonical tracks (Web UI + Client/Go RAM matching)
CREATE TABLE tracks (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    primary_mbid        UUID UNIQUE NOT NULL,
    acoustid_id         UUID,
    acoustid_score      REAL,

    title               TEXT NOT NULL,
    artist_display      TEXT NOT NULL,
    primary_album       TEXT,
    duration_ms         INTEGER NOT NULL,
    release_year        SMALLINT,

    norm_title          TEXT NOT NULL,
    norm_artist         TEXT NOT NULL,

    alias_mbids         UUID[] NOT NULL DEFAULT '{}',
    releases_summary    JSONB NOT NULL DEFAULT '[]'::jsonb,
    relations           JSONB NOT NULL DEFAULT '[]'::jsonb, -- [{"type": "free streaming", "url": "https://..."}]

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 2. Alternative recording candidates / variants
CREATE TABLE track_recording_variants (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    track_id            BIGINT NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    recording_mbid      UUID NOT NULL,
    acoustid_id         UUID NOT NULL,
    acoustid_score      REAL NOT NULL,

    title               TEXT NOT NULL,
    artist_display      TEXT NOT NULL,
    duration_ms         INTEGER,
    variant_type        VARCHAR(32) NOT NULL DEFAULT 'other', -- 'primary', 'duplicate', 'instrumental', 'live', 'remix', 'other'
    releases            JSONB NOT NULL DEFAULT '[]'::jsonb,

    UNIQUE (track_id, recording_mbid)
);

-- 3. Canonical artists & ordered track-artist join
CREATE TABLE artists (
    id                  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    mbid                UUID UNIQUE,
    name                TEXT NOT NULL,
    sort_name           TEXT,
    relations           JSONB NOT NULL DEFAULT '[]'::jsonb  -- [{"type": "bandcamp", "url": "https://..."}]
);

CREATE TABLE track_artists (
    track_id            BIGINT NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    artist_id           BIGINT NOT NULL REFERENCES artists(id) ON DELETE CASCADE,
    join_phrase         VARCHAR(32) NOT NULL DEFAULT '',
    position            SMALLINT NOT NULL,
    PRIMARY KEY (track_id, artist_id, position)
);

-- 4. L2-normalized Discogs-EffNet embeddings (Little-endian float16)
CREATE TABLE track_embeddings (
    track_id            BIGINT NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    model_version       SMALLINT NOT NULL DEFAULT 1,
    dim                 SMALLINT NOT NULL,
    vector_blob         BYTEA NOT NULL, -- Little-endian IEEE 754 float16 (<f2), L2-normalized (2,560 bytes for dim=1280)
    PRIMARY KEY (track_id, model_version)
);

-- Search & FK indexes
CREATE INDEX idx_tracks_norm_exact ON tracks (norm_artist, norm_title);
CREATE INDEX idx_tracks_artist_trgm ON tracks USING GIN (norm_artist gin_trgm_ops);
CREATE INDEX idx_tracks_title_trgm ON tracks USING GIN (norm_title gin_trgm_ops);
CREATE INDEX idx_track_recording_variants_track_id ON track_recording_variants (track_id);
CREATE INDEX idx_track_artists_artist_id ON track_artists (artist_id);
```

---

## Implementation Phases

### Phase 1 — Schema, Config & Source Filtering (implemented)

**Goal:** Establish the PostgreSQL DDL, database configuration, and read-only SQLite selector filtered strictly to tracks with a pooled `discogs-effnet-bs64` embedding.

**Files:** `migration/sql/0001_init.sql` (new), `migration/config.py`, `migration/track_selector.py`, `requirements.txt`, `migration/tests/`

- Add `psycopg[binary]` to `requirements.txt`.
- Extend `migration/config.py` with `MIGRATION_DATABASE_URL` (validated only for DB commands, keeping `--select-only` / offline checks runnable without Postgres) and embedding filter defaults (`model_name="discogs-effnet-bs64"`, `model_version="1"`, `dim=1280`).
- Create `migration/sql/0001_init.sql` with the 5-table schema and `pg_trgm` indexes above.
- Update `migration/track_selector.py` (`?mode=ro`, `PRAGMA query_only = ON`) to `JOIN track_embeddings` where `embedding_kind = 'pooled'`, `model_name = 'discogs-effnet-bs64'`, `model_version = '1'`, `pooling = 'mean'`, `dim = 1280`, and carry the raw embedding blob/dim on `SelectedTrack` (or read it lazily per track). Tracks missing a pooled EffNet embedding are excluded before any Navidrome download or API request.
- Unit tests: config validation, SQLite read-only filtering (tracks without EffNet embeddings skipped), and DDL structure checks.

**Done when:** `0001_init.sql` applies cleanly to a fresh PostgreSQL database and `track_selector` yields only tracks with valid `discogs-effnet-bs64` pooled embeddings without writing to SQLite.

---

### Phase 2 — MBID Selection, Relation Simplification & L2 `float16` Transform (implemented)

**Goal:** Transform AcoustID/MusicBrainz responses and SQLite `float32` vectors into schema-ready payloads, discarding unmatched tracks and stripping raw API bloat.

**Files:** `migration/metadata_provider.py`, `migration/models.py`, `migration/transform.py` (new), `migration/embeddings.py` (new), `migration/tests/`

- **MBID requirement**: If AcoustID returns no matches or MusicBrainz fails to resolve any valid recording MBID, return a skip/no-match outcome and do not proceed to transform or Postgres persistence.
- **Primary MBID & variant selection (`transform.py`)**:
  - Select `primary_mbid` by highest `acoustid_score`, breaking ties by minimum `abs(source_duration_ms - mb_length_ms)` and normalized title/artist match.
  - Collect tied/peer recording MBIDs into `alias_mbids`, compact release summaries (`[{"title": ..., "date": ...}]`) into `releases_summary`, and all candidate recordings into `track_recording_variants` (`variant_type`: `'primary'`, `'duplicate'`, `'instrumental'`, `'live'`, `'remix'`, or `'other'`).
  - Assemble `artist_display` from MusicBrainz `artist-credit` (`name` + `joinphrase`) and ordered `(artist, join_phrase, position)` records for `artists` and `track_artists`.
  - Compute `norm_title` and `norm_artist` using `similarity_report.normalize_metadata` rules (NFKC, casefold, punctuation stripped, whitespace collapsed).
- **Shared relation simplification (`metadata_provider.py` + `transform.py`)**:
  - Implement one shared `simplify_url_relations(raw_relations)` helper for both recordings (`tracks.relations`) and artists (`artists.relations`).
  - Filter to `target-type == "url"` with non-empty `url.resource` and `not rel.get("ended")`, map to `{"type": str(rel["type"]), "url": str(rel["url"]["resource"])}`, and deduplicate `(type, url)` preserving order.
  - Extend `MusicBrainzArtistLookup` in `metadata_provider.py` to retain simplified `url_rels` alongside `aliases`.
- **Embedding L2-normalization & `float16` packing (`embeddings.py`)**:
  - Decode SQLite blob via `db_manager.deserialize_float32_vector(blob, 1280)`.
  - Validate `np.isfinite(vec).all()` and `norm = np.linalg.norm(vec) > 0`.
  - Normalize in `float32` (`vec / norm`), cast to little-endian `float16` (`np.dtype("<f2")`), and verify `len(vector_blob) == 2560`.
- Unit tests (mocked SQLite/AcoustID/MusicBrainz payloads): unmatched tracks skipped, primary/variant selection, `artist_display` joining, `tracks.relations` & `artists.relations` simplification (including excluding `ended: true`), unit L2-norm check within `float16` tolerance, and exact 2,560-byte `<f2` output.

**Done when:** All pure transform, relation simplification, and embedding conversion functions pass mocked unit tests with zero database or network calls.

---

### Phase 3 — PostgreSQL Persistence, CLI Runner & Staged Rollout (implemented)

**Goal:** Persist matched tracks, variants, artists, and `float16` vectors idempotently one track at a time, with safe resume and cleanup.

**Files:** `migration/postgres.py` (new), `migration/main.py`, `migration/README.md`, `migration/tests/`

- **Idempotent per-track repository (`postgres.py`)**:
  - Provide schema bootstrap (`--init-db` executing `0001_init.sql`) and a single short per-track transaction (never held open across HTTP or `fpcalc` calls):
    - `INSERT INTO tracks ... ON CONFLICT (primary_mbid) DO UPDATE ... RETURNING id`
    - `INSERT INTO artists ... ON CONFLICT (mbid) DO UPDATE ... RETURNING id` + replace `track_artists` for `track_id`
    - `INSERT INTO track_recording_variants ... ON CONFLICT (track_id, recording_mbid) DO UPDATE ...`
    - `INSERT INTO track_embeddings ... ON CONFLICT (track_id, model_version) DO UPDATE ...`
- **Runner, safety & local resume (`main.py`)**:
  - Keep one-track-at-a-time download (`NavidromeClient.download_track()`), `fpcalc`, AcoustID, MusicBrainz, and `finally` temp cleanup.
  - Support `--init-db`, `--max-tracks`, `--track-ids`, `--dry-run`, `--apply`, `--mode {full,test}`, and an optional local checkpoint file under `temp/` (e.g. JSONL/SQLite keyed by `navidrome_track_id`) so re-runs skip already-migrated or `no_match` tracks without adding staging tables to PostgreSQL.
  - Selection is deterministic (`ORDER BY t.id`) and batched; `full` processes all eligible tracks unless capped, while `test` falls back to `MIGRATION_TEST_MAX_TRACKS`.
  - The implemented checkpoint is local SQLite (`<temp>/migration_checkpoint.sqlite3`), used only with `--apply`. It mirrors the core pipeline's status/attempt/retry/stale-recovery behavior (`PENDING`, `PROCESSING`, `MIGRATED`, `NO_MATCH`, `FAILED`); legacy JSONL checkpoints are imported once.
- **Staged rollout & verification**:
  1. Apply `0001_init.sql` (`--init-db`) on a clean test/target PostgreSQL DB.
  2. Run `1` explicit matched track and `1` known `no_match` track (`--dry-run` then `--apply`), verifying the `no_match` track is skipped and the matched track writes all 5 tables with `octet_length(vector_blob) = 2560` and simplified `relations` on both `tracks` and `artists`.
  3. Scale to `10` -> `100` tracks -> full library, confirming `pg_trgm` queries (`idx_tracks_norm_exact`, `idx_tracks_artist_trgm`, `idx_tracks_title_trgm`) and idempotent re-run counts.

**Done when:** Repeated runs are idempotent, temp audio is always removed, unmatched/no-EffNet tracks are skipped cleanly, and full-library migration populates PostgreSQL with MBID-matched metadata, simplified relations, and L2-normalized `float16` Discogs-EffNet embeddings.

---

### Phase 4 — Stored Genre Predictions (implemented)

**Goal:** Migrate the existing top-10 genre predictions without downloading audio or calling any external service, using only the local SQLite checkpoint for source-to-target track mapping.

**Files:** `migration/sql/0002_track_genres.sql` (new), `migration/genres/` (new), `migration/tests/test_genres_*.py` (new), `migration/README.md`

- Add the additive `track_genres` table with a `BIGINT` foreign key to `tracks(id)`, `model_version`, `rank` (`1..10`), `genre`, and `score` (`0..1`), plus a `(genre, score DESC)` index. No staging/audit tables.
- Run as a separate CLI: `python -m migration.genres` with `--init-db`, `--dry-run` (default), `--apply`, `--limit`, `--target-track-ids`, `--replace-all`, and `--report`.
- Read the source SQLite database and the local migration checkpoint strictly read-only (`?mode=ro`, `PRAGMA query_only = ON`).
- Map only checkpoint rows with `status = 'MIGRATED'` and a non-null `primary_mbid`; resolve `tracks.id` through the target `tracks.primary_mbid`. Skip `NO_MATCH`, `FAILED`, and other non-migrated rows.
- When several source tracks resolve to one target track, choose one source row deterministically: lowest source `tracks.id`, then lowest `navidrome_track_id`.
- Decode `labels_json` + `scores_blob` with `db_manager.deserialize_float32_vector`, validate label/score counts, finiteness, and `[0, 1]` scores, deduplicate labels keeping the highest score, sort by `(-score, genre)`, and take the top 10.
- Replace each target track's genre rows in one short transaction (`DELETE` + `INSERT`), making reruns idempotent. `--apply` never calls Navidrome, `fpcalc`, AcoustID, or MusicBrainz.
- Unit tests cover checkpoint-only mapping and skips, duplicate tie-breaking, read-only source/checkpoint access, top-10 ranking, the additive DDL, per-track replace/rollback, and dry-run/apply CLI behavior.

**Done when:** `python -m migration.genres --dry-run` reports the checkpoint-only candidate set, and `--apply` writes ranked `track_genres` rows with a valid `tracks.id` foreign key without any network access.

---

### Phase 5 — Cover Art Archive Images (implemented)

**Goal:** Persist Cover Art Archive image metadata for target tracks so the frontend can show an album title/artist and cover image, without downloading audio.

**Files:** `migration/sql/0003_track_release_cover_art.sql` (new), `migration/coverart/` (new, including the local SQLite resume checkpoint), `migration/tests/test_coverart_*.py` (new), `migration/README.md`

- Add the additive `track_release_cover_art` table with a `BIGINT` foreign key to `tracks(id)`, `release_mbid`, `release_title`, `title_norm`, optional `release_artist`, `caa_release_url`, `image_url`, and the full CAA `images` JSONB array. `UNIQUE (track_id, title_norm)` enforces one saved release per distinct title; `PRIMARY KEY (track_id, release_mbid)` keeps rows idempotent.
- Run as a separate CLI: `python -m migration.coverart` with `--init-db`, `--dry-run` (default), `--apply`, `--limit`, `--track-ids`, `--replace-all`, `--reset-checkpoint`, `--checkpoint`, and `--report`.
- Ordered apply runs resume from `<MIGRATION_TEMP_DIR>/coverart_checkpoint.sqlite3` (override via `MIGRATION_COVERART_CHECKPOINT_PATH` or `--checkpoint`). The first cursor is seeded from `MAX(track_id)` in `track_release_cover_art`; the cursor advances only after each per-track PostgreSQL commit. Ordered runs stop on the first failure so the next run retries it. Dry-runs do not mutate checkpoint state, explicit `--track-ids` bypass it, and `--replace-all` resets it to zero before rebuilding.
- Read target tracks from PostgreSQL read-only during dry runs. Resolve releases first from stored `migration/output/*.json` (`musicbrainz.recordings[].raw_response.releases[]`); fall back to one MusicBrainz recording lookup per missing track (rate-limited, no artist-alias follow-ups).
- Group candidates by `normalize_metadata(release_title)`. Within each title group, probe `https://coverartarchive.org/release/<mbid>` and save the first candidate whose response has a non-empty `images` array; if none has artwork, save the first deterministic candidate with `image_url = NULL` and `images = []`. Different titles always produce separate rows.
- Treat CAA `400`/`404` as “no cover”, retry `429`/`5xx`/timeouts with bounded backoff, and keep a track's existing rows when a CAA request fails. When available, store the full `images` array plus the front `image` URL; never download image bytes.
- Replace each target track's rows in one short transaction (`DELETE` + `INSERT`), making reruns idempotent.
- Unit tests cover stored-output indexing, title grouping, same-title CAA selection, the CAA retry/error client, the additive DDL, and dry-run/apply CLI behavior.

**Done when:** `python -m migration.coverart --dry-run` reports stored-output and MusicBrainz candidate counts, and `--apply` writes `track_release_cover_art` rows with a valid `tracks.id` foreign key and CAA-verified images.
