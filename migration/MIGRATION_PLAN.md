# Music Database Migration Plan

Status: planning-only document. No implementation code was written, no source schemas were changed, no database writes were performed, no Navidrome/MusicBrainz/AcoustID requests were made, and no audio files were touched.

## 0. Confirmed design decisions

| Area | Decision |
|---|---|
| Central database | External **PostgreSQL** database owned by the migration workflow. The existing SQLite analysis DB remains untouched/read-only. |
| Fingerprint resolution | Extract Chromaprint fingerprints, query **AcoustID** for recording MBIDs, then enrich through the **MusicBrainz API**. |
| Audio download | Reuse the existing `NavidromeClient.download_track()` in `lib_manager.py`. Download one track at a time into the existing temp directory, process it, then clean it up. No new downloader and no permanent audio cache. |
| "Retagging" | **Metadata rows only in the new PostgreSQL DB.** Do not modify audio tags or original Navidrome library files. |
| Isolation | Migration code lives under `migration/` and does not change the main application's schemas or behavior. |

---

## 1. Current codebase analysis

### 1.1 Entry points and module roles

| File | Current role | Relevance to migration |
|---|---|---|
| `pipeline.py` | Real application entry point. Coordinates sync, track selection, per-track download, inference, persistence, cleanup, and status transitions. | Source of the existing per-track processing/recovery patterns. Do not modify. |
| `lib_manager.py` | Subsonic/Navidrome client: `test_connection`, `get_all_albums`, `get_album_tracks`, `download_track`, `inspect_audio_file`, `cleanup_temp_file`. Loads `.env` as an import side effect. | Reuse directly for Navidrome access. Its `download_track` already saves one file at a time under the configured temp directory and removes partial downloads on failure. |
| `db_manager.py` | Raw SQLite manager, schema v2. Stores albums, tracks, embeddings, genre predictions, tag predictions, status, retries, and stale-job recovery. | Source database for migration. Read-only access only. Reuse `deserialize_float32_vector` for pooled embeddings. |
| `pipeline_config.py` | Environment-only configuration. Paths resolve against project root except `SONGANALYSER_TEMP_DIR`, which `lib_manager` resolves relative to the current directory. | Migration should have its own config loader and explicitly load `.env`; it should not rely on `lib_manager` import side effects. Prefer absolute paths. |
| `inference_worker.py` | Isolated Essentia/TensorFlow worker. | Not needed by migration initially. Existing embeddings are reused instead of rerunning inference. |
| `similarity_report.py` | Read-only cosine similarity report over pooled embeddings. Includes duplicate grouping and top-N neighbor logic. | Reuse its algorithms/contracts conceptually or import pure helpers where practical. It currently does not persist similarity results. |
| `main.py` | One-off Navidrome client probe, not the application entry point. | No migration role. |
| `MUSICNN_PLAN.md` | Handoff plan for completed MusiCNN integration. | Read before touching MusicNN-related data; migration should treat MSD tags separately from genres. |
| `docs/PIPELINE_SPECS.md` | Local inference source of truth. | Do not change model architecture, tensor I/O, frame/hop/batch settings, or expected `(N, 1280)` / `(N, 400)` shapes. Migration does not rerun inference initially. |

There is no existing MusicBrainz, AcoustID, Chromaprint, fingerprint, tag-writing, persisted-similarity, or genre-catalog code in the repository.

The repository also has uncommitted MusiCNN-related work; migration must be additive and must not overwrite it.

### 1.2 Existing database and data flow

Current data flow:

```mermaid
flowchart LR
    N[Navidrome] -->|Subsonic metadata| LC[lib_manager.py]
    LC -->|upsert albums/tracks| DB[(SQLite source DB)]
    DB -->|queue selection| P[pipeline.py]
    P -->|download one temp file| T[temp audio]
    T -->|ffmpeg if needed| W[inference_worker.py]
    W -->|embeddings/genres/tags| DB
    DB -->|read-only pooled vectors| SR[similarity_report.py]
    SR -->|stdout/JSON| R[Report]
```

Observed live source DB snapshot at planning time:

| Item | Observed value |
|---|---:|
| DB path | `temp/songanalyser.db` |
| Schema version | `2` |
| Albums | 1,310 |
| Tracks | 17,421 |
| `COMPLETED` tracks | 17,414 |
| `FAILED` tracks | 6 |
| `PROCESSING` tracks | 1 |
| Embedding rows | 51,904 |
| EffNet frame/pooled coverage | 17,415 tracks each |
| MusicNN frame/pooled coverage | 8,537 tracks each |
| Tracks without pooled EffNet | 6 |
| Tracks without pooled MusicNN | 8,884 |
| Genre prediction rows | 17,415 |
| Tag prediction rows | 8,537 |
| DB size | ~21.9 GB |

Important schema facts:

- `albums.navidrome_album_id` and `tracks.navidrome_track_id` are unique source identities.
- `tracks.raw_metadata_json` and `albums.raw_metadata_json` preserve raw Navidrome payloads.
- Current track raw metadata contains only: `id`, `album`, `album_id`, `artist`, `artist_id`, `duration`, `path`, `suffix`, `title`, `year`.
- It does **not** contain track number, disc number, release date, genre tags, MusicBrainz IDs, AcoustID IDs, or ISRCs.
- `get_album_tracks()` also does not currently normalize track/disc/genre/MBID fields.
- Current data quality: no tracks missing title/artist/album/path; 2 tracks have non-positive/missing duration.
- The DB is large because frame-level embeddings are stored. Migration must never load the whole DB into memory or copy embedding blobs into PostgreSQL.

### 1.3 Gaps the migration must fill

| Need | Current state |
|---|---|
| Central music database | None. |
| Fingerprints | None. |
| MusicBrainz/AcoustID identifiers | None. |
| Track/disc number, release date, genre tags | Not stored in source DB. |
| Verification/review workflow | None. |
| Persisted top-100 similarity | Similarity is computed on demand in `similarity_report.py`; nothing is stored. |
| Genre catalog/export | Genre predictions exist for tracks, but no normalized catalog for showcase/frontend use. |
| Migration progress/failure tracking | Main pipeline has track status, but no migration-phase state. |

---

## 2. Proposed architecture

### 2.1 Principles

1. **Source SQLite is read-only.** No schema changes to `db_manager.py`, no writes to `temp/songanalyser.db`.
2. **PostgreSQL is the new canonical store for migrated metadata**, similarity results, genre catalog, and migration state.
3. **Navidrome ID remains the source identity.** MusicBrainz IDs are first-class external references but not primary keys, because tracks can be unmatched or map to multiple release candidates.
4. **No audio tag writes.** "Retagging" means producing canonical metadata rows in PostgreSQL.
5. **One temp audio file at a time.** Reuse `NavidromeClient.download_track()`, process, then delete through `cleanup_temp_file()`.
6. **No permanent audio cache.** Later phases may re-download audio when they need it. Fingerprints and hashes are stored so expensive identification work is not repeated.
7. **Independent phases with explicit dependencies.** Each phase has its own CLI command, batch limit, state, and resume behavior.
8. **No ORM, no queue, no Redis, no new services.** Use `psycopg` with parameterized SQL and versioned SQL files.
9. **Revisioned derived data.** Similarity and genre catalog rows are tied to model/version/revision and can be rebuilt without destroying old results.
10. **Verification gate before migration.** MusicBrainz candidates are staged and reviewed before any canonical `library_tracks` row is written.

### 2.2 Pipeline and dependencies

```mermaid
flowchart TD
    A[Phase A: Scan source SQLite] --> B[Phase B: Fetch/observe one Navidrome track]
    B --> C[Phase C: Fingerprint + AcoustID + MusicBrainz staging]
    C --> V[Verification / review gate]
    V -->|accepted candidate| D[Phase D: Compute canonical DB metadata]
    V -->|ambiguous/unmatched| H[Hold for review or import as original-only]
    D --> E[Phase E: Commit metadata to PostgreSQL]
    E --> F[Phase F: Persist top-100 similarity]
    E --> G[Phase G: Build normalized genre catalog]
    F --> X[PostgreSQL canonical DB]
    G --> X
    E --> X
    H --> X

    B -.->|same-process combined run: one download| C
    C -.->|writes staging tables only| X
```

Phase C must be independently executable without performing library metadata migration. It may write fingerprint/candidate/entity/staging rows, but never `library_tracks`.

### 2.3 Data layering

| Layer | Stored in | Purpose |
|---|---|---|
| Original source metadata | PostgreSQL `source_tracks.original_metadata_json` | Immutable copy of what SQLite/Navidrome said, including hash. |
| Raw provider evidence | PostgreSQL `musicbrainz_entities.raw_json`, `mb_candidates.evidence_json` | Raw AcoustID/MusicBrainz responses for audit and re-processing. |
| Proposed canonical metadata | PostgreSQL `library_tracks.proposed_metadata_json` | Result of Phase D conflict rules; reviewable before commit. |
| Committed canonical metadata | PostgreSQL `library_tracks.final_metadata_json` plus typed columns | What the central DB and downstream consumers treat as current. |
| Derived data | PostgreSQL `track_similarities`, `genres`, `track_genres` | Rebuildable from source embeddings and committed metadata. |
| Audio | Existing temp dir only | One file at a time; never durable. Store hash/observation, not path. |

---

## 3. Design questions resolved

1. **Store fingerprints permanently?**  
   Yes. Store the Chromaprint fingerprint text, algorithm/version, duration, and source audio SHA-256. It is small, enables resume without re-downloading/re-fingerprinting, and provides an audit trail. Do not store audio files.

2. **MusicBrainz IDs as primary external references?**  
   Store them as first-class unique external identifiers on `recordings`, `releases`, `artists`, and `release_groups`, and reference them from `library_tracks`. Do not use them as the row primary key: some tracks will be unmatched, and duplicate library tracks may map to the same recording.

3. **Original vs enriched metadata coexistence?**  
   Keep separate columns/tables: original JSON, raw provider evidence, proposed canonical JSON, and committed typed fields. Record source precedence per field.

4. **Retag before or after migration?**  
   After verification, but as a DB-only canonicalization step. It produces proposed metadata; Phase E commits it. No audio file is modified.

5. **Duplicate recordings and multiple releases?**  
   One central `library_tracks` row per source track. Choose one accepted recording/release; store alternatives in evidence/entity tables. Duplicate source tracks may share one `recording_mbid`. Similarity duplicate groups can mark duplicates for display suppression without deleting rows.

6. **Separate similarity table?**  
   Yes: `track_similarities`, keyed by central track IDs, neighbor IDs, rank, score, model identity, policy, and revision.

7. **Track progress and failures?**  
   `migration_state` with per-phase status/attempt/error/lease fields, plus append-only `migration_events`.

8. **Resume without repeating expensive work?**  
   Stable keys and hashes: Navidrome ID, original metadata hash, audio SHA-256, fingerprint hash, MB candidate IDs, embedding revision. Stale `RUNNING` rows are reclaimed by lease expiry.

9. **Which operations are idempotent?**  
   Scan upserts, audio observations, fingerprint upserts, MB entity upserts, candidate upserts, proposed metadata recomputation, metadata commit, similarity writes by revision, genre catalog writes by revision.

10. **Reusable existing components?**  
   `NavidromeClient.download_track()`, `inspect_audio_file()`, `cleanup_temp_file()`, source DB read helpers, `deserialize_float32_vector`, `similarity_report.similarity_neighbors()`, `find_duplicate_groups()`, `normalize_metadata()`, and the existing per-track cleanup/stale-workspace patterns.

---

## 4. Migration pipeline phases

### Phase A — Library scanning

**Goal:** Build a migration candidate list from the source SQLite DB without network calls or source writes.

Responsibilities:

- Open source SQLite read-only.
- Verify `schema_version`; fail clearly if unexpected.
- Read albums/tracks with keyset/batched pagination.
- Join existing PostgreSQL `source_tracks` to detect already migrated tracks.
- Compute `original_metadata_sha256` from `raw_metadata_json`.
- Record source fields needed for matching: Navidrome track ID, album ID, title, artist, album name, duration, year, suffix, path, processing status, embedding availability hashes.
- Populate `source_tracks`, `source_embeddings`, and `migration_state.scan_status`.
- Classify candidates with reason codes:
  - `NEW`
  - `ALREADY_MIGRATED`
  - `METADATA_CHANGED`
  - `MISSING_CORE_METADATA`
  - `INVALID_DURATION`
  - `SOURCE_FAILED`
  - `SOURCE_PROCESSING`
  - `MISSING_POOLED_EMBEDDING`
  - `DUPLICATE_METADATA_SUSPECT`
- Perform lightweight metadata duplicate detection using normalized title/artist/album. Audio-level duplicate detection belongs later, via similarity/Chromaprint evidence.

Expected first-run candidates: nearly all 17,421 tracks; 6 tracks need special handling because they lack pooled EffNet embeddings.

**Independently executable:** yes. No Navidrome, AcoustID, MusicBrainz, or audio download.

### Phase B — Audio retrieval / observation

**Goal:** Ensure the next phase has the audio it needs, without creating a cache.

Responsibilities:

- Select tracks whose state requires audio and whose Navidrome ID has not succeeded for the current source metadata hash.
- For each track:
  - Call `NavidromeClient.download_track()` with one track payload.
  - Prefer original format for metadata-preserving inspection; allow config fallback to the existing WAV-oriented settings.
  - Inspect the delivered file with `inspect_audio_file()`.
  - Compute SHA-256 of the delivered bytes.
  - Store an `audio_observations` row with hash, suffix, duration, and outcome.
  - Delete the temp file in `finally` using the existing cleanup helper.
- No audio path is persisted because it is not durable.
- No fingerprinting or MB lookup here.

Avoiding unnecessary downloads:

- Skip if a successful observation exists for the same source hash and the next phase does not require a fresh file.
- In a combined `identify` run, download/fingerprint/query/cleanup happen inside one per-track unit, so Phase B and C share one download.
- If run separately, Phase C may download again; this is an explicit tradeoff of the agreed one-file-at-a-time policy.

**Independently executable:** yes. Writes only observation/state tables.

### Phase C — Fingerprinting and MusicBrainz identification

**Goal:** Identify candidate MusicBrainz recordings and stage evidence; do not migrate metadata.

Responsibilities:

- Download one track at a time if necessary.
- Run Chromaprint (`fpcalc`) against the temp file; record fingerprint, duration, and audio SHA-256.
- Query AcoustID with configured API key and application identity.
- Collect candidate recording MBIDs, scores, and any release/artist hints.
- Query MusicBrainz for candidate recordings with a conservative includes set: artists, releases, release groups, media, aliases, tags, genres, and URL relations.
- Respect rate limits: serialize requests, default MusicBrainz delay of at least 1 second, configurable AcoustID delay, exponential backoff for 429/5xx/timeouts.
- Persist:
  - `fingerprints`
  - `mb_candidates`
  - `musicbrainz_entities`
  - `migration_state.fingerprint_status`, `mb_status`
  - `migration_events`
- Never write `library_tracks` or `track_genres` in this phase.

Automatic candidate scoring:

- AcoustID score threshold.
- Absolute duration delta between source duration and MB recording length.
- Normalized title/artist similarity, including MB aliases.
- Release/album name and date agreement when available.
- Penalty for multiple near-equal candidates.

Candidate review states:

- `AUTO_ACCEPTABLE`: one clear winner; may be auto-approved by policy.
- `NEEDS_REVIEW`: ambiguous title/artist, close scores, missing evidence, or multiple plausible releases.
- `REJECTED`: weak/no match.
- `UNMATCHED`: no candidate returned.

**Independently executable:** yes. No canonical migration.

### Verification / review gate

A dedicated review command/phase reads `mb_candidates` and writes decisions only to staging:

- Approve one recording MBID.
- Choose a preferred release MBID.
- Reject candidates.
- Override title/artist/album when MB data is wrong for this library copy.
- Mark `UNMATCHED` tracks as `import-original-only` or `hold`.

Review decisions are stored with reviewer, timestamp, and rationale. No phase D/E work runs for candidates still `NEEDS_REVIEW`.

### Phase D — Server-side "retagging" as DB-only canonicalization

**Goal:** Compute proposed canonical metadata from accepted evidence; no audio writes.

Responsibilities:

- Load accepted candidate, raw MB entities, original source metadata, and any read-only Navidrome enrichment available through migration code.
- Build `proposed_metadata_json` and typed proposal fields.
- Record per-field source in `metadata_source_json`.

Field precedence for accepted matches:

| Field | Preferred source | Fallback |
|---|---|---|
| Recording MBID | Accepted candidate | None |
| Release MBID | Reviewer-selected release; otherwise best album/date match; otherwise earliest official release | null |
| Artist MBID | Selected recording artist credit | null |
| Release group MBID | Selected release | null |
| Title | MusicBrainz recording title | Original Navidrome title |
| Artist | MusicBrainz recording artist credit | Original artist |
| Album artist | Release artist credit | Original album artist if added later |
| Album | Selected release title | Original album name |
| Track number/disc number | MusicBrainz release media | Read-only Navidrome `getSong` metadata or original audio tags; otherwise null |
| Release date | Selected release date | Original year/date; store precision separately |
| Duration | Source/Navidrome measured duration | MusicBrainz length as cross-check only |
| Genres | MusicBrainz genre relationships | MB tags; Discogs/MSD prediction labels remain separate |

If source and MB metadata conflict, MB wins only for accepted canonical fields; the original is never erased.

### Phase E — Metadata migration

**Goal:** Commit reviewed proposals into the canonical PostgreSQL model.

Responsibilities:

- In one per-track transaction:
  - Upsert canonical `artists`, `release_groups`, `releases`, `recordings`.
  - Insert/update `library_tracks` from accepted proposal.
  - Set `library_tracks.match_status`: `MB_MATCHED`, `ORIGINAL_ONLY`, `MANUAL_OVERRIDE`.
  - Link `source_track_id` to the canonical row.
  - Populate `track_genres` from selected genre sources.
  - Update `migration_state.metadata_status`.
  - Append `migration_events`.
- `UNMATCHED` tracks are imported as `ORIGINAL_ONLY` only if configured; otherwise they remain held.

This is the first phase that creates canonical library rows.

### Phase F — Similarity data

**Goal:** Persist top 100 similar tracks per track, with versioning and safe rebuilds.

Source data:

- Source SQLite `track_embeddings` where `embedding_kind='pooled'`.
- Model identity from `model_name`, `model_version`, `pooling`.
- No frame-level blobs and no full DB copy.

Implementation shape:

- Phase A already records per-track pooled-embedding blob hashes in `source_embeddings`.
- Compute a revision hash from ordered `(source_track_id, blob_sha256)` pairs for the chosen model.
- If that revision is already active, skip recomputation.
- Otherwise, read pooled vectors in bounded batches, decode with the existing deserializer, normalize, and compute cosine top-100 with chunked matrix multiplication.
- Exclude self.
- Optionally use the existing duplicate-group rules to mark duplicate candidates or exclude them from display.
- Map source IDs to central `library_tracks` IDs.
- Write new rows keyed by the new revision, then atomically update `active_revisions`.

Defaults:

- Top N: 100.
- Preferred model: configurable; EffNet has full coverage, MusicNN has partial coverage and existing dedupe behavior.
- Similarity scores stored as double precision.

Model-change behavior:

- New model/version/pooling/revision produces a new row set.
- Old rows remain until explicitly pruned.
- Consumers read the active revision only.

### Phase G — Genre collection

**Goal:** Produce a normalized genre catalog for showcase/frontend consumption.

Sources:

- MusicBrainz recording/release-group genres from accepted matches.
- Existing `genre_predictions` labels/scores, using a configurable score threshold or top-N policy.
- `tag_predictions` are Last.fm/MSD tags, not genres; include them only if explicitly configured, and keep them source-labelled.
- Future read-only Navidrome genre field if available.

Responsibilities:

- NFKC-normalize, casefold, trim, and collapse punctuation/whitespace.
- Maintain `genres.normalized_name` as unique, with preferred display name and aliases JSON.
- Write `track_genres` with source, score, rank, and model identity.
- Compute counts per genre from committed `library_tracks`.
- Write `genre_catalog` rows under an active revision.
- Provide a read-only SQL view and optional JSON export for the frontend. No frontend code is added.

---

## 5. Proposed folder structure

```text
migration/
  MIGRATION_PLAN.md              # this document
  __init__.py
  __main__.py                    # python -m migration
  migrate.py                     # CLI dispatcher and phase orchestration
  config.py                      # migration-specific env config + explicit .env loading
  postgres.py                    # connection lifecycle, schema bootstrap, repositories
  source_db.py                   # read-only SQLite access and candidate extraction
  providers.py                   # Chromaprint, AcoustID, MusicBrainz clients
  states.py                      # phase status enums, reason codes, event helpers
  sql/
    0001_init.sql                # initial PostgreSQL schema
  phases/
    scan.py
    audio.py
    identify.py
    review.py
    canonicalize.py              # Phase D: DB-only proposed metadata
    metadata.py                  # Phase E: commit
    similarity.py
    genres.py
  tests/
    fixtures/
    test_scan.py
    test_identify.py
    test_review.py
    test_canonicalize.py
    test_metadata.py
    test_similarity.py
    test_genres.py
    test_integration_postgres.py # optional, requires test DB URL
```

Notes:

- No changes under the repository root except adding this folder and, later, dependency documentation.
- No imports from `migration/` into the main application.
- Migration may import existing root modules as libraries at its boundary.

---

## 6. Module responsibilities

| Module | Responsibility |
|---|---|
| `migrate.py` | Parse CLI commands: `db init`, `scan`, `fetch`, `identify`, `review`, `canonicalize`, `import-metadata`, `similarity`, `genres`, `status`. Enforce `--limit`, `--dry-run`, `--apply`, `--track-id`, `--resume`, `--force`. |
| `config.py` | Load `.env` with `override=False`, validate required PostgreSQL/AcoustID/MusicBrainz settings, resolve absolute paths, hold rate limits and thresholds. |
| `postgres.py` | Open/close connections, apply versioned SQL, provide repository functions with parameterized SQL and `ON CONFLICT` upserts. |
| `source_db.py` | Open SQLite read-only, inspect schema version, stream tracks/albums/embedding hashes, compute source hashes. Never writes. |
| `providers.py` | Wrap `fpcalc`, AcoustID HTTP requests, MusicBrainz HTTP requests, rate limiting, retries, response validation, and User-Agent construction. |
| `states.py` | Shared status/reason/error-code vocabulary and event writer. |
| `phases/scan.py` | Build `source_tracks` and candidate state. |
| `phases/audio.py` | One-track download/observe/cleanup using existing Navidrome client. |
| `phases/identify.py` | Fingerprint, query, score, and stage candidates. |
| `phases/review.py` | Human approval/rejection and release selection. |
| `phases/canonicalize.py` | Conflict resolution and proposed metadata generation. |
| `phases/metadata.py` | Commit canonical metadata and entity rows. |
| `phases/similarity.py` | Chunked cosine computation and revisioned persistence. |
| `phases/genres.py` | Normalization, catalog build, counts, export. |

---

## 7. Proposed PostgreSQL schema

No change is proposed for the existing SQLite schema. The following tables are created in the new PostgreSQL DB by `migration/sql/0001_init.sql`.

### 7.1 Infrastructure and audit

| Table | Key columns | Purpose |
|---|---|---|
| `schema_migrations` | `version PK`, `name`, `applied_at` | Track applied migration SQL files. |
| `migration_runs` | `run_id PK`, `phase`, `status`, `started_at`, `finished_at`, `config_json`, `stats_json` | Run-level audit and counts. |
| `migration_events` | `id PK`, `run_id`, `source_track_id`, `phase`, `event`, `detail_json`, `created_at` | Append-only event log. |
| `active_revisions` | `kind PK`, `model_name`, `model_version`, `pooling`, `revision`, `policy`, `activated_at` | Pointer to active similarity/genre catalog revision. |

`kind` values: `similarity`, `genre_catalog`.

### 7.2 Source tracking

| Table | Key columns | Purpose |
|---|---|---|
| `source_tracks` | `id PK`, `navidrome_track_id UNIQUE`, `source_db_path`, `source_track_pk`, `album_navidrome_id`, `original_metadata_json JSONB`, `original_metadata_sha256`, `first_seen_at`, `last_seen_at`, `updated_at` | One row per source track; preserves original metadata. |
| `source_embeddings` | `source_track_id FK`, `model_name`, `model_version`, `embedding_kind`, `pooling`, `dim`, `blob_sha256`, `last_seen_at`; PK `(source_track_id, model_name, model_version, embedding_kind, COALESCE(pooling,''))` | Hash-only inventory of existing pooled embeddings. No blobs copied. |
| `audio_observations` | `id PK`, `source_track_id FK`, `audio_sha256`, `suffix`, `duration_seconds`, `observed_at`, `outcome`, `detail_json` | Evidence that audio was downloaded and inspected; no durable file path. |
| `migration_state` | `source_track_id PK/FK`, `scan_status`, `audio_status`, `fingerprint_status`, `mb_status`, `review_status`, `canonicalize_status`, `metadata_status`, `similarity_status`, `genre_status`, `attempts_json JSONB`, `last_error_json JSONB`, `lease_owner`, `lease_until`, `updated_at` | Per-track, per-phase progress and concurrency lease. |

Status vocabulary: `NOT_STARTED`, `PENDING`, `RUNNING`, `SUCCEEDED`, `FAILED`, `SKIPPED`, `NEEDS_REVIEW`, `REJECTED`.

### 7.3 Fingerprints and MusicBrainz staging

| Table | Key columns | Purpose |
|---|---|---|
| `fingerprints` | `id PK`, `source_track_id FK`, `audio_sha256`, `algorithm`, `version`, `fingerprint TEXT`, `duration_ms`, `fingerprint_sha256`, `created_at`; unique `(source_track_id, audio_sha256, algorithm, version)` | Permanent fingerprint evidence. |
| `mb_candidates` | `id PK`, `source_track_id FK`, `fingerprint_id FK`, `recording_mbid UUID`, `release_mbid UUID`, `artist_mbid UUID`, `score NUMERIC`, `duration_delta_seconds`, `title_similarity`, `artist_similarity`, `evidence_json JSONB`, `status`, `selected_release_mbid UUID`, `reviewed_by`, `reviewed_at`, `review_note`, `created_at` | Candidate matches and review decisions. |
| `musicbrainz_entities` | `entity_type`, `mbid UUID`, `raw_json JSONB`, `fetched_at`, `etag`; PK `(entity_type, mbid)` | Raw MusicBrainz responses. `entity_type` includes recording, release, release_group, artist. |

### 7.4 Canonical metadata

| Table | Key columns | Purpose |
|---|---|---|
| `artists` | `mbid UUID PK`, `name`, `sort_name`, `country`, `aliases_json JSONB`, `updated_at` | Canonical artist identities. |
| `release_groups` | `mbid UUID PK`, `title`, `primary_type`, `first_release_date_text`, `artist_mbid FK`, `updated_at` | Release-group identity. |
| `releases` | `mbid UUID PK`, `title`, `release_group_mbid FK`, `date_text`, `date_precision`, `country`, `status`, `format`, `track_count`, `updated_at` | Selected release details. |
| `recordings` | `mbid UUID PK`, `title`, `artist_mbid FK`, `length_ms`, `genres_json JSONB`, `tags_json JSONB`, `updated_at` | Canonical recording details. |
| `library_tracks` | `id PK`, `source_track_id UNIQUE FK`, `accepted_candidate_id FK`, `recording_mbid`, `release_mbid`, `artist_mbid`, `release_group_mbid`, `title`, `artist`, `album_artist`, `album`, `track_number`, `disc_number`, `duration_seconds`, `release_date_text`, `release_date_precision`, `match_status`, `proposed_metadata_json JSONB`, `final_metadata_json JSONB`, `metadata_source_json JSONB`, `created_at`, `updated_at` | Canonical central track row. |
| `audio_features` | `id PK`, `library_track_id FK`, `feature_name`, `model_name`, `model_version`, `value_json JSONB`, `created_at`; unique `(library_track_id, feature_name, model_name, model_version)` | Extensible hook for future BPM/key/audio-derived features. Initially unused. |

`match_status`: `MB_MATCHED`, `MANUAL_OVERRIDE`, `ORIGINAL_ONLY`.

### 7.5 Genres and similarity

| Table | Key columns | Purpose |
|---|---|---|
| `genres` | `id PK`, `normalized_name UNIQUE`, `display_name`, `aliases_json JSONB`, `source_priority`, `created_at` | Normalized genre catalog entries. |
| `track_genres` | `id PK`, `library_track_id FK`, `genre_id FK`, `source`, `score`, `rank`, `model_name`, `model_version`, `created_at`; unique `(library_track_id, genre_id, source, model_name, model_version)` | Track/genre association with provenance. |
| `genre_catalog` | `genre_id FK`, `source`, `revision`, `display_name`, `track_count`, `generated_at`; PK `(genre_id, source, revision)` | Rebuildable showcase/frontend catalog rows. |
| `track_similarities` | `library_track_id FK`, `neighbor_library_track_id FK`, `rank`, `score DOUBLE PRECISION`, `model_name`, `model_version`, `pooling`, `revision`, `policy`, `generated_at`; PK `(library_track_id, neighbor_library_track_id, model_name, model_version, pooling, revision, policy)` | Top-100 neighbors with scores and rebuild identity. |

Indexes:

- `source_tracks(navidrome_track_id)`, `source_tracks(original_metadata_sha256)`.
- `migration_state` partial indexes by each status and `lease_until`.
- `mb_candidates(source_track_id, status)`, `mb_candidates(recording_mbid)`, `mb_candidates(status, score DESC)`.
- `library_tracks(recording_mbid)`, `library_tracks(release_mbid)`, `library_tracks(match_status)`.
- `track_similarities(library_track_id, revision, rank)`.
- `track_genres(genre_id)`, `track_genres(library_track_id)`.
- GIN indexes on JSONB columns only if queries need them; do not add them speculatively.

### 7.6 Concurrency

- Claim work with PostgreSQL row locks: `SELECT ... FOR UPDATE SKIP LOCKED` on `migration_state`, or a per-track advisory lock.
- Set `lease_owner` and `lease_until` when a phase starts.
- Reclaim rows whose lease expired.
- Keep transactions short and per track. Do not hold a transaction open across HTTP calls or audio download.

---

## 8. External dependencies and tools

| Dependency | Purpose | Notes |
|---|---|---|
| PostgreSQL | New central DB | Connection via `MIGRATION_DATABASE_URL`. Use parameterized SQL only. |
| `psycopg[binary]` | PostgreSQL driver | No ORM. |
| Navidrome / `lib_manager.py` | Metadata and audio source | Reuse existing client unchanged. |
| Chromaprint `fpcalc` | Audio fingerprint generation | System binary; wrapped in `providers.py`. Avoid new audio models. |
| AcoustID API | Fingerprint → recording MBIDs | Requires `MIGRATION_ACOUSTID_API_KEY`. |
| MusicBrainz API | Recording/release/artist enrichment | Requires descriptive User-Agent and contact. Respect 1 req/s default. |
| `requests` | HTTP client | Already a project dependency. |
| `numpy` | Cosine similarity math | Already a project dependency. |
| `python-dotenv` | `.env` loading | Already a project dependency; load explicitly with `override=False`. |
| ffmpeg | Decode/convert only when fingerprint input requires it | Existing external tool pattern; not required if `fpcalc` handles the delivered format. |
| Mutagen | **Not needed initially** | No audio tag reads/writes are in scope under the confirmed DB-only retag decision. |

Configuration keys:

```text
MIGRATION_DATABASE_URL
MIGRATION_SOURCE_DB_PATH            # default: SONGANALYSER_DB_PATH
MIGRATION_TEMP_DIR                  # default: absolute SONGANALYSER_TEMP_DIR
MIGRATION_ACOUSTID_API_KEY
MIGRATION_ACOUSTID_DELAY_SECONDS
MIGRATION_ACOUSTID_SCORE_THRESHOLD
MIGRATION_MUSICBRAINZ_USER_AGENT
MIGRATION_MUSICBRAINZ_CONTACT
MIGRATION_MUSICBRAINZ_DELAY_SECONDS
MIGRATION_MAX_DURATION_DELTA_SECONDS
MIGRATION_BATCH_SIZE
MIGRATION_MAX_TRACKS
MIGRATION_SIMILARITY_TOP_N          # default 100
MIGRATION_SIMILARITY_MODEL_NAME
MIGRATION_SIMILARITY_MODEL_VERSION
MIGRATION_SIMILARITY_POOLING
MIGRATION_GENRE_SOURCE_POLICY
MIGRATION_AUTO_APPROVE              # false by default
MIGRATION_IMPORT_UNMATCHED          # false by default
```

Never log credentials or full request URLs containing API keys.

---

## 9. Error handling and recovery

### Per-phase failures

| Failure | Behavior |
|---|---|
| Source DB unreadable or wrong schema | Abort phase before writing; report exact DB path/version. |
| PostgreSQL unavailable | Abort phase; no partial writes because schema bootstrap is transactional. |
| Navidrome auth failure | Abort run; do not mark tracks failed. |
| Navidrome network/download failure | Mark track `audio_status=FAILED`, increment attempt, keep temp cleanup, continue with next track. |
| Invalid/empty downloaded file | Same as download failure with `audio_invalid` event. |
| Chromaprint failure | `fingerprint_status=FAILED`, retry with backoff. |
| AcoustID 401/config error | Abort phase; do not mark all tracks failed. |
| AcoustID 429/5xx/timeout | Per-track retry with backoff; eventually `FAILED` and resumable. |
| No MB candidate | `mb_status=SUCCEEDED`, `review_status=UNMATCHED`; no canonical row unless configured. |
| Ambiguous candidates | `review_status=NEEDS_REVIEW`; stop that track at the gate. |
| MusicBrainz malformed response | Retry; store response preview in event log; candidate remains staging-only. |
| Metadata conflict | Apply documented precedence; store source per field; never delete original. |
| Similarity mismatch/dim mismatch | Record discrepancy, skip affected track from that revision, do not silently reshape. |
| Duplicate releases | Store alternatives; do not create duplicate library tracks. |

### Recovery rules

- Every phase is resumable from `migration_state`.
- `RUNNING` rows older than `lease_until` are reclaimed.
- `NEEDS_REVIEW` and `REJECTED` are terminal until human action or explicit `--force`.
- Failed phases use bounded attempts with exponential backoff.
- All temp audio cleanup happens in `finally`; leftover unique migration run dirs older than a configurable age are removed at startup.
- No destructive deletes during normal operation. Pruning old revisions is a separate explicit command.
- `--dry-run` computes proposals and prints counts; `--apply` performs writes.
- `--limit` and `--track-id` allow small-batch verification before full runs.

### Idempotency keys

| Operation | Idempotency key |
|---|---|
| Source scan | `navidrome_track_id` + `original_metadata_sha256` |
| Audio observation | `source_track_id` + `audio_sha256` |
| Fingerprint | `source_track_id` + `audio_sha256` + algorithm/version |
| MB candidate | `fingerprint_id` + `recording_mbid` + release/artist evidence |
| MB entity | `entity_type` + `mbid` |
| Canonical metadata | `source_track_id` + accepted `candidate_id` + proposal hash |
| Similarity | model/version/pooling/revision/policy |
| Genre catalog | source/revision |

---

## 10. Incremental implementation roadmap

| Step | Deliverable | Done when |
|---|---|---|
| 0 | Save this plan under `migration/` after Plan mode. | Single markdown doc exists; no source changes. |
| 1 | Migration skeleton: config, PostgreSQL connection, `db init`, `schema_migrations`, `migration_runs`. | `db init` is idempotent; no network calls; tests pass with mocked/real test DB. |
| 2 | Phase A scan and `source_db.py` read-only access. | A copy of the source DB can be scanned; row counts match; no source writes. |
| 3 | `migration_state`, event logging, CLI `status`, lease/recovery helpers. | Interrupted runs can resume; stale leases are reclaimed. |
| 4 | Phase B audio download/observation using existing `download_track`. | One temp file at a time; cleanup verified on success/failure. |
| 5 | Phase C Chromaprint + AcoustID + MusicBrainz providers with mocked HTTP tests. | Candidates staged; no `library_tracks` writes; rate limits and retries verified. |
| 6 | Review gate and candidate scoring. | Ambiguous candidates are held; approved choices persist with reviewer metadata. |
| 7 | Phase D canonicalization and Phase E metadata commit. | Accepted tracks produce canonical rows; original/enriched/proposed/final metadata coexist; unmatched policy respected. |
| 8 | Phase F similarity persistence. | Top 100 rows per track stored under an active revision; rerun skips unchanged revision. |
| 9 | Phase G genre catalog and export. | Normalized genre list, counts, provenance, and active revision available. |
| 10 | End-to-end verification on 1 → 10 → 100 tracks, then full library. | No source DB writes; no audio tag writes; summary counts reconcile; full suite green. |

Test strategy:

- Unit tests use mocked AcoustID/MusicBrainz responses and a temporary/real test Postgres schema.
- No test contacts live Navidrome, AcoustID, or MusicBrainz by default.
- Optional integration tests use `MIGRATION_TEST_DATABASE_URL`.
- Existing test suite must remain green; migration tests live under `migration/tests/`.

---

## 11. Unresolved questions and risks

1. **PostgreSQL target details** — connection URL, schema name, permissions, SSL, and whether the DB is shared with other services.
2. **AcoustID API key and policy** — key availability, allowed request rate, attribution requirements.
3. **MusicBrainz User-Agent/contact** — required for compliant API use.
4. **Metadata enrichment source** — current Subsonic client does not provide track/disc/genre/MBIDs. Decide whether migration should make read-only `getSong` requests or inspect original downloaded audio tags. Both are read-only and can be implemented without changing `lib_manager.py`, but the contract should be verified on one real track before full rollout.
5. **Unmatched tracks** — import as `ORIGINAL_ONLY`, or hold indefinitely? Recommended: hold by default, opt in to original-only import.
6. **Auto-approval thresholds** — AcoustID score, duration delta, title/artist similarity, and candidate-margin values need tuning on a sample set.
7. **Release selection** — for recordings with many releases, prefer exact album/date match, otherwise earliest official release; confirm this policy.
8. **Duplicate policy** — whether duplicate source tracks should remain visible, be marked, or be hidden from similarity results. Recommended: keep rows, mark duplicates, hide by default in consumers.
9. **Similarity model choice** — EffNet covers 17,415 tracks; MusicNN covers only 8,537 and has dedupe behavior by default. Recommended initial active revision: EffNet pooled `mean`.
10. **Genre semantics** — MB genres, MB tags, Discogs genre predictions, and MSD tags are different vocabularies. Keep source labels separate; only merge into a showcase catalog with an explicit policy.
11. **Rate limits and large-library duration** — 17k tracks with per-track downloads and serialized MB requests will take a long time. Batch limits and resumability are essential.
12. **Source DB staleness** — `FAILED`/`PROCESSING` rows and the 6 tracks without pooled embeddings need explicit handling.
13. **Transcoded audio** — Navidrome may ignore requested formats; fingerprints should be computed on the delivered file, with audio hash recorded for provenance.
14. **License/attribution** — MusicBrainz and AcoustID data usage must follow their license and attribution requirements.
15. **Storage growth** — do not copy 21.9 GB of embeddings into PostgreSQL. Store hashes and derived similarity/genre results only.

---

## 12. Recommended first implementation slice

The safest first slice is:

1. `db init` with the full PostgreSQL schema.
2. `scan --limit 0 --dry-run` against a copy of the source DB.
3. `status` report reconciling source track count, candidate reasons, and already-migrated count.
4. One real track through `fetch` → `identify` → `review` in a single combined run, with `--apply` disabled until the candidate is inspected.
5. Only after review: `canonicalize` and `import-metadata` for that one track.
6. Then compute similarity and genre catalog for that one track before scaling to batches.

This validates the whole contract without downloading the library, modifying audio, or making broad external requests.
