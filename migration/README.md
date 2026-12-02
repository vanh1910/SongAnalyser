# External Music Metadata API PoC

This folder contains an isolated proof of concept for testing track selection,
Chromaprint fingerprinting, AcoustID lookup, and MusicBrainz enrichment before
building the full migration.

Scope:

- reads the existing SQLite database **read-only**;
- downloads **one track at a time** with the existing
  `NavidromeClient.download_track()`;
- fingerprints the temporary audio with `fpcalc`;
- queries AcoustID and MusicBrainz sequentially;
- exports raw and extracted responses to JSON;
- removes each downloaded file in a `finally` block.

Non-goals: PostgreSQL, schema changes, canonical metadata, retagging, audio
tag writes, similarity persistence, genre catalog migration, queues, and
changes to the main processing pipeline.

## Requirements

- Python environment from the project root (`.venv` recommended).
- Existing Python packages: `requests`, `python-dotenv`.
- System tool: Chromaprint `fpcalc` (verify with `fpcalc -version`).
- Navidrome credentials in `.env` or the process environment.
- AcoustID application API key.
- MusicBrainz User-Agent plus contact information.

No new pip package is required. The default MusicBrainz delay is 1 request/second.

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
MIGRATION_DOWNLOAD_FORMAT=wav
MIGRATION_USE_DOWNLOAD_ENDPOINT=false
MIGRATION_LOG_LEVEL=INFO
```

`MIGRATION_TEMP_DIR` is applied to `SONGANALYSER_TEMP_DIR` for the PoC process
before the Navidrome client is created. Downloads go to
`<MIGRATION_TEMP_DIR>/migration/<track-id>-<uuid>/` and are cleaned up there.

## Commands

Run from the repository root:

```bash
# Select 5 random tracks and run the full PoC
python -m migration --limit 5

# Select 10 random tracks
python -m migration --limit 10

# Test specific Navidrome track IDs (overrides --limit and --seed)
python -m migration --track-ids 12345 67890

# Deterministic random selection
python -m migration --limit 5 --seed 42

# Diagnostic mode: select only, no download and no external API calls
python -m migration --select-only --limit 5

# Override output/binary/logging for one run
python -m migration --limit 2 --output-dir /tmp/opencode/poc-output --fpcalc /usr/bin/fpcalc --log-level DEBUG
```

Exit codes:

- `0`: all processed tracks succeeded or had no AcoustID match, or `--select-only`
  succeeded.
- `1`: run finished but at least one track failed; other tracks were still attempted.
- `2`: global configuration/preflight failure (missing DB, missing API key,
  missing `fpcalc`, bad Navidrome credentials, invalid MusicBrainz config, or
  an API configuration/auth rejection).

## Output

Each live run writes one JSON file:

```text
migration/output/poc-<timestamp>-<random|explicit>-<count>.json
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
      "reason": null
    }
  ]
}
```

What to inspect for each track:

- `status`, `error`, and `reason`: `success` means identification data was
  collected; `no_match` means AcoustID returned no recordings (with
  `reason: "no_acoustid_matches"` and an empty MusicBrainz object);
  `failed` means the per-track workflow raised an error.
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

For a manual live integration check, start with one explicitly selected track
(or use `--limit 1`):

```bash
python -m migration --track-ids <ONE_NAVIDROME_TRACK_ID> --log-level DEBUG
python -m migration --limit 1 --log-level DEBUG
```

Check the generated JSON in `migration/output/`, then verify that the temporary
download directory was removed.
