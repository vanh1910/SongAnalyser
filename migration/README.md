# Music Database Migration Runner

> **Status**: The migration package implements the full 3-phase identification design in [MIGRATION_PLAN.md](MIGRATION_PLAN.md) plus a separate, read-only genre-prediction pipeline. The PostgreSQL DDL and persistence path were smoke-tested against a temporary PostgreSQL 15 container; a persistent production target has not been validated here. See the root [Architecture Overview](../docs/ARCHITECTURE.md) for how this directory sits alongside the core pipeline.

This folder contains the migration runner for track selection, Chromaprint
fingerprinting, AcoustID/MusicBrainz enrichment, canonical metadata transform,
and optional PostgreSQL persistence. It also contains the isolated
`python -m migration.genres` pipeline for stored top-10 genre predictions.

Scope:

- reads the existing SQLite database **read-only**;
- selects only tracks with a pooled `discogs-effnet-bs64` v1 `mean` 1280-d
  embedding;
- downloads **one track at a time** with the existing
  `NavidromeClient.download_track()`;
- fingerprints the temporary audio with `fpcalc`;
- queries AcoustID and MusicBrainz sequentially;
- transforms matched metadata and L2-normalizes the embedding;
- optionally upserts the five migration tables in one short transaction per
  track;
- supports `--mode full`/`--mode test`, deterministic `t.id` selection, and a
  local SQLite checkpoint with retries and stale-processing recovery;
- exports raw and extracted responses to JSON;
- removes each downloaded file in a `finally` block;
- migrates stored top-10 genre predictions separately with
  `python -m migration.genres`, without downloads or external API calls.

Non-goals: retagging, audio tag writes, similarity persistence, queues,
PostgreSQL staging/audit tables, and changes to the main processing pipeline.
The genre pipeline intentionally uses only data already stored in SQLite and the
local migration checkpoint.

## Requirements

- Python environment from the project root (`.venv` recommended).
- Python packages from `requirements.txt` (`requests`, `python-dotenv`,
  `psycopg[binary]`, `numpy`).
- System tool: Chromaprint `fpcalc` (verify with `fpcalc -version`).
- Navidrome credentials in `.env` or the process environment.
- AcoustID application API key.
- MusicBrainz User-Agent plus contact information.
- A PostgreSQL database and `MIGRATION_DATABASE_URL` for `--init-db`/`--apply`.

The default MusicBrainz delay is 1 request/second.

## Configuration

The PoC loads the project `.env` with `override=False`, so real environment
variables win. Add these to `.env` (never commit real credentials):

```dotenv
# Navidrome (already used by the main app)
NAVIDROME_URL=http://localhost:4533
NAVIDROME_USERNAME=...
NAVIDROME_PASSWORD=...

# Source/temp/output paths
MIGRATION_SOURCE_DB_PATH=temp/songanalyser.db
MIGRATION_TEMP_DIR=temp
MIGRATION_OUTPUT_DIR=migration/output
MIGRATION_FPCALC_BINARY=fpcalc
# Defaults to <MIGRATION_TEMP_DIR>/migration_checkpoint.sqlite3
# MIGRATION_CHECKPOINT_PATH=temp/migration_checkpoint.sqlite3

# PostgreSQL target (required by PostgreSQL commands, not by --select-only)
MIGRATION_DATABASE_URL=postgresql://user:password@localhost:5432/songanalyser
# Source embedding filter (Phase 1 selector)
MIGRATION_EMBED_MODEL_NAME=discogs-effnet-bs64
MIGRATION_EMBED_MODEL_VERSION=1
MIGRATION_EMBED_DIM=1280

# Genre-only migration source model
MIGRATION_GENRE_MODEL_NAME=genre-discogs400-discogs-effnet
MIGRATION_GENRE_MODEL_VERSION=1

# Cover-art-only migration (Cover Art Archive + MusicBrainz fallback)
MIGRATION_CAA_DELAY_SECONDS=1.0
MIGRATION_CAA_TIMEOUT_SECONDS=20
MIGRATION_CAA_MAX_RETRIES=3
MIGRATION_CAA_RETRY_BACKOFF_SECONDS=1.0
# Defaults to <MIGRATION_TEMP_DIR>/coverart_checkpoint.sqlite3
# MIGRATION_COVERART_CHECKPOINT_PATH=temp/coverart_checkpoint.sqlite3

# AcoustID
MIGRATION_ACOUSTID_API_KEY=...
# Optional but recommended as AcoustID will require user keys in 2027:
# MIGRATION_ACOUSTID_USER_KEY=...
MIGRATION_ACOUSTID_META=recordings releases releasegroups isrcs

# MusicBrainz
MIGRATION_MUSICBRAINZ_USER_AGENT=SongAnalyserMigrationPoC/0.1
MIGRATION_MUSICBRAINZ_CONTACT=you@example.com
MIGRATION_MUSICBRAINZ_DELAY_SECONDS=1.0
```

AcoustID `meta` values must be space-separated. A legacy `+`-separated value
is normalized to spaces automatically, because `requests` would otherwise send
`%2B` and AcoustID would silently omit the requested recording data.

Optional tuning:

```dotenv
MIGRATION_REQUEST_TIMEOUT_SECONDS=15
MIGRATION_FINGERPRINT_TIMEOUT_SECONDS=120
MIGRATION_MAX_RETRIES=3
MIGRATION_RETRY_BACKOFF_SECONDS=1.0
MIGRATION_ACOUSTID_DELAY_SECONDS=0.5
MIGRATION_ACOUSTID_TIMEOUT_SECONDS=15
MIGRATION_ACOUSTID_MAX_RETRIES=3
MIGRATION_ACOUSTID_RETRY_BACKOFF_SECONDS=1.0
MIGRATION_MUSICBRAINZ_RECORDING_INCLUDES=artist-credits+isrcs+releases+release-groups+media+genres+tags+url-rels
MIGRATION_MUSICBRAINZ_ARTIST_INCLUDES=aliases+url-rels
MIGRATION_DOWNLOAD_FORMAT=wav
# MIGRATION_DOWNLOAD_MAX_BITRATE=128
MIGRATION_USE_DOWNLOAD_ENDPOINT=false
MIGRATION_LOG_LEVEL=INFO

# Run selection and local checkpoint retries
# 0 in full mode means unlimited; test mode falls back to MIGRATION_TEST_MAX_TRACKS
MIGRATION_MAX_TRACKS_PER_RUN=0
MIGRATION_TEST_MAX_TRACKS=5
MIGRATION_CHECKPOINT_MAX_RETRIES=3
MIGRATION_CHECKPOINT_RETRY_DELAY_SECONDS=60
MIGRATION_CHECKPOINT_STALE_SECONDS=1800
```

`MIGRATION_SOURCE_DB_PATH`, `MIGRATION_TEMP_DIR`, `MIGRATION_DOWNLOAD_FORMAT`,
`MIGRATION_DOWNLOAD_MAX_BITRATE`, and `MIGRATION_USE_DOWNLOAD_ENDPOINT` fall
back to their `SONGANALYSER_*` counterparts when unset. `MIGRATION_TEMP_DIR`
is applied to `SONGANALYSER_TEMP_DIR` for the PoC process before the Navidrome
client is created. Downloads go to
`<MIGRATION_TEMP_DIR>/migration/<track-id>-<uuid>/` and are cleaned up there.

The PostgreSQL schema lives in [`sql/0001_init.sql`](sql/0001_init.sql). Apply
it with `python -m migration --init-db`; it is not applied automatically by
ordinary dry runs. The additive genre table lives in
[`sql/0002_track_genres.sql`](sql/0002_track_genres.sql) and is applied with
`python -m migration.genres --init-db` after the `tracks` table exists. The
additive cover-art table lives in
[`sql/0003_track_release_cover_art.sql`](sql/0003_track_release_cover_art.sql)
and is applied with `python -m migration.coverart --init-db`.

`MIGRATION_CHECKPOINT_PATH` defaults to
`<MIGRATION_TEMP_DIR>/migration_checkpoint.sqlite3`. The checkpoint is used
**only with `--apply`**; dry runs never read or write it. It records
`PENDING`/`PROCESSING`/`MIGRATED`/`NO_MATCH`/`FAILED`, processing attempts,
retry times, stale `PROCESSING` recovery, and errors. `MIGRATED` and `NO_MATCH`
are terminal, so later full runs skip them without adding PostgreSQL
staging/audit tables. Use `--no-checkpoint` to force reprocessing; explicit
`--track-ids` are always processed. If the old
`<temp>/migration_checkpoint.jsonl` file exists, its terminal records are
imported once into the SQLite checkpoint.

## Commands

Run from the repository root:

```bash
# Create the PostgreSQL schema (run once on a clean target DB)
python -m migration --init-db

# Dry-run the full eligible library in deterministic t.id order (no writes)
python -m migration --mode full

# Test mode: cap at MIGRATION_TEST_MAX_TRACKS when no max is supplied
python -m migration --mode test

# Persist matched tracks to PostgreSQL, skipping checkpointed IDs
python -m migration --mode full --max-tracks 100 --apply

# Ignore the resume checkpoint for this run
python -m migration --mode full --max-tracks 100 --apply --no-checkpoint

# Test specific Navidrome track IDs (overrides --max-tracks)
python -m migration --track-ids 12345 67890 --apply

# Diagnostic mode: select only, no download and no external API calls
python -m migration --select-only --max-tracks 5

# Override output/binary/logging for one run
python -m migration --mode test --output-dir /tmp/opencode/poc-output --fpcalc /usr/bin/fpcalc --log-level DEBUG
```

`--limit` remains as a deprecated alias for `--max-tracks`. Supplying both is
a configuration error.

Exit codes:

- `0`: all processed tracks succeeded or had no AcoustID/MBID match; or
  `--select-only`/`--init-db` succeeded.
- `1`: run finished but at least one track failed; other tracks were still attempted.
- `2`: global configuration/preflight failure (missing DB, missing API key,
  missing `fpcalc`, bad Navidrome credentials, invalid MusicBrainz config, or
  an API configuration/auth rejection).

## Genre-only migration

`python -m migration.genres` migrates only the stored top-10 genre predictions.
It does **not** download tracks, run `fpcalc`, or call AcoustID/MusicBrainz. It
reads the existing SQLite database and the local migration checkpoint in
read-only mode.

Mapping rules:

- only checkpoint rows with `status = 'MIGRATED'` and a `primary_mbid` are
  considered;
- `NO_MATCH`, `FAILED`, and other non-migrated rows are skipped;
- target `tracks.id` is resolved through `tracks.primary_mbid`;
- when several source tracks map to the same target track, one source row is
  chosen by lowest source `tracks.id`, then lowest `navidrome_track_id`;
- the top-10 genres are decoded from `labels_json` + `scores_blob` with
  `db_manager.deserialize_float32_vector`, sorted by score descending then genre
  name, and written with `rank = 1..10`.

Commands:

```bash
# Create the additive track_genres table (requires the main migration schema)
python -m migration.genres --init-db

# Dry-run: read/transform only, PostgreSQL is opened read-only
python -m migration.genres --dry-run --limit 5

# Persist a small sample, then the full mapped set
python -m migration.genres --apply --limit 5
python -m migration.genres --apply

# Rebuild after clearing existing genre rows
python -m migration.genres --apply --replace-all

# Repair specific target tracks
python -m migration.genres --apply --target-track-ids 42 43

# Write a JSON run summary
python -m migration.genres --dry-run --report temp/genre-report.json
```

`--limit` applies after the deterministic one-source-per-target selection and
counts target tracks. `--replace-all` deletes all `track_genres` rows before the
rebuild.

Genre exit codes:

- `0`: complete success;
- `1`: some rows were malformed or some per-track writes failed;
- `2`: configuration, checkpoint, source, schema, or global database failure.

The genre target table is:

```sql
CREATE TABLE track_genres (
    track_id       BIGINT NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    model_version  SMALLINT NOT NULL DEFAULT 1,
    rank           SMALLINT NOT NULL CHECK (rank BETWEEN 1 AND 10),
    genre          TEXT NOT NULL,
    score          REAL NOT NULL CHECK (score BETWEEN 0 AND 1),
    PRIMARY KEY (track_id, model_version, rank),
    UNIQUE (track_id, model_version, genre)
);
```

## Cover-art migration

`python -m migration.coverart` populates Cover Art Archive image metadata for
target tracks. Per track it:

1. reads `tracks.id` + `tracks.primary_mbid` from PostgreSQL;
2. resolves release candidates from the stored PoC JSON files in
   `MIGRATION_OUTPUT_DIR` (`musicbrainz.recordings[].raw_response.releases[]`);
3. falls back to a MusicBrainz recording lookup when the recording is not in
   local output;
4. verifies each candidate against the Cover Art Archive;
5. stores the CAA `images` array for one release per distinct release title.

Rules:

- one row = one distinct release title per target track;
- releases whose titles normalize to the same value (case/punctuation/width)
  form one group; the first candidate with CAA artwork is saved;
- if every candidate in a title group has no artwork (`400`/`404` or an empty
  images array), the first deterministic candidate is still saved with
  `image_url = NULL` and `images = []`;
- releases with different normalized titles are stored as separate rows,
  whether or not they have artwork;
- `429`/`5xx`/timeouts are retried with backoff; a request failure keeps the
  track's existing rows rather than replacing them with incomplete results;
- when present, the full CAA `images` JSON array is stored, plus the front
  image URL in `image_url`. No image bytes are downloaded.

Commands:

```bash
# Create the additive track_release_cover_art table
python -m migration.coverart --init-db

# Dry-run: reads PostgreSQL read-only and probes CAA; writes nothing
python -m migration.coverart --dry-run --limit 10

# Persist a small sample, then the full target set
python -m migration.coverart --apply --limit 10
python -m migration.coverart --apply

# Rebuild after clearing existing cover-art rows (resets the checkpoint)
python -m migration.coverart --apply --replace-all

# Restart ordered apply from track ID zero without clearing target rows
python -m migration.coverart --apply --reset-checkpoint

# Override the local SQLite checkpoint path
python -m migration.coverart --apply --checkpoint temp/coverart-run.sqlite3

# Repair specific target tracks (bypasses and does not advance the checkpoint)
python -m migration.coverart --apply --track-ids 42 43

# Write a JSON run summary
python -m migration.coverart --dry-run --report temp/coverart-report.json
```

Ordered `--apply` runs resume from a local SQLite high-water mark at
`<MIGRATION_TEMP_DIR>/coverart_checkpoint.sqlite3` (override with
`MIGRATION_COVERART_CHECKPOINT_PATH` or `--checkpoint`). On first use, the
cursor is seeded from `MAX(track_id)` in `track_release_cover_art`; only tracks
with larger IDs are selected. After each track's PostgreSQL transaction commits,
the checkpoint advances. If a track fails, the ordered run stops before moving
the cursor past it; rerunning retries that track. A crash after the PostgreSQL
commit but before the checkpoint write safely reprocesses that track.

Dry-runs read/report the cursor but never create or update it. `--track-ids`
runs bypass and do not advance it. `--reset-checkpoint` restarts ordered
processing at ID zero without clearing target rows; `--replace-all` resets it
to zero and deletes all cover-art rows before rebuilding. `--limit` caps the
remaining ordered selection after checkpoint filtering. The initial maximum-ID
seed assumes all lower IDs are done, even if the table has gaps; use
`--reset-checkpoint` to revisit them. A CAA failure keeps a track's existing
rows instead of deleting them.

Cover-art exit codes:

- `0`: complete success;
- `1`: some CAA/MusicBrainz requests or per-track writes failed, or requested
  target IDs were missing;
- `2`: configuration, schema, source, or global database failure.

The cover-art target table is:

```sql
CREATE TABLE track_release_cover_art (
    track_id           BIGINT NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    release_mbid       UUID NOT NULL,
    release_title      TEXT NOT NULL,
    title_norm         TEXT NOT NULL,
    release_artist     TEXT,
    caa_release_url    TEXT NOT NULL,
    image_url          TEXT,
    images             JSONB NOT NULL,
    verified_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (track_id, release_mbid),
    UNIQUE (track_id, title_norm)
);
```

## Output

Each live run writes one JSON file:

```text
migration/output/poc-<timestamp>-<ordered|explicit>-<count>.json
```

Top-level structure:

```json
{
  "run": {},
  "summary": {},
  "tracks": [
    {
      "source_track": {},
      "audio": {"inspection": {}},
      "fingerprint": {},
      "acoustid": {"matches": [], "raw_response": {}},
      "musicbrainz": {"recordings": [], "artists": []},
      "status": "success",
      "error": null,
      "reason": null,
      "migration": {
        "mode": "apply",
        "status": "persisted",
        "primary_mbid": "...",
        "track_id": 1
      }
    }
  ]
}
```

What to inspect for each track:

- `status`, `error`, and `reason`: `success` means identification data was
  collected; `no_match` means AcoustID returned no recordings or no valid
  recording MBID was resolved; `failed` means the per-track workflow raised an
  error.
- `migration`: `ready` in dry-run, `persisted` after a successful `--apply`
  write, `no_match` when skipped, or `failed` with the error.
- `fingerprint.value`, `fingerprint.duration`, `fingerprint.audio_sha256`:
  the exact audio evidence sent to AcoustID.
- `acoustid.raw_response.status`: whether AcoustID recognized the fingerprint.
- `acoustid.matches`: **all** matches, with each `score`, `acoustid_id`,
  `recording_mbid`, and raw recording/release/group objects. Lower-scoring
  matches are not discarded.
- `musicbrainz.recordings`: one entry per distinct recording MBID, including
  `raw_response` and extracted title, artist credits, releases, release dates,
  media/tracks, genres, tags, ISRCs, and URL relations.
- `musicbrainz.recordings[].error`: per-MBID lookup failures.
- `musicbrainz.artists`: separate lookups providing artist aliases.
- `source_track` vs extracted MusicBrainz title/artist/album: quick agreement
  check against the original Navidrome metadata.

## API notes and limitations

- AcoustID valid `meta` values include `recordings`, `recordingids`,
  `releases`, `releaseids`, `releasegroups`, `releasegroupids`, `tracks`,
  `compress`, `usermeta`, `sources`, `isrcs`. `artists` is **not** a valid
  AcoustID `meta` value; artist data comes inside recording objects.
  Send `meta` space-separated. `+` values are normalized, and non-2xx response
  bodies (for example `invalid API key`) are included in reported errors.
- AcoustID asks for no more than 3 requests/second. The PoC defaults to one
  request every 0.5 seconds.
- MusicBrainz requires at most 1 request/second and a descriptive User-Agent.
  The PoC enforces a 1.0-second minimum.
- MusicBrainz recording lookups can include releases, release groups, media,
  artist credits, genres, tags, ISRCs, and URL relations. Artist aliases require
  separate `/ws/2/artist/<mbid>?inc=aliases` requests, so the PoC performs those
  follow-ups for distinct artist MBIDs.
- Linked entities are limited to 25 per MusicBrainz lookup; browse requests
  would be needed for complete large lists. That is out of scope for this PoC.
- AcoustID and MusicBrainz data are community-maintained. Missing or incorrect
  matches are expected and are preserved in the output for inspection.
- If Navidrome transcodes the download, the fingerprint reflects the delivered
  bytes. The output records the audio SHA-256 and inspection details.

## Tests

From the repository root:

```bash
.venv/bin/python -m unittest discover -s migration/tests -p "test_*.py" -v
```

The unit suite uses mocked HTTP/subprocess calls and temporary SQLite files.
It does not require live API credentials and does not contact external services.
It includes the genre-only pipeline tests (`test_genres_*.py`) for checkpoint
mapping, read-only source access, top-10 extraction, the additive DDL, and
dry-run/apply CLI behavior, plus the cover-art pipeline tests
(`test_coverart_*.py`) for stored-output indexing, same-title selection, the
CAA client, the additive DDL, and dry-run/apply CLI behavior.

For a manual live integration check, start with one explicitly selected track
(or use `--mode test --max-tracks 1`):

```bash
python -m migration --track-ids <ONE_NAVIDROME_TRACK_ID> --log-level DEBUG
python -m migration --mode test --max-tracks 1 --log-level DEBUG
```

Check the generated JSON in `migration/output/`, then verify that the temporary
download directory was removed.
