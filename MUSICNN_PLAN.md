# MusiCNN integration plan

Status: **Phase 3 complete; all phases implemented**. This file is the handoff for future sessions and records the completed design.

## Decisions (confirmed with user)

- MusiCNN is an **opt-in, additive** model in the existing pipeline. EffNet stays the mandatory baseline; existing EffNet/genre data is never overwritten.
- Produce both: 200-d embeddings (frame + pooled) and the 50 MSD tags.
- Extend `inference_worker.py` with a model-family flag; one worker invocation per enabled family per track (no coupled subprocess).
- Store embeddings in `track_embeddings` under a new model name/version; store tags in a **new `tag_predictions` table** with a schema bump.
- Existing `COMPLETED` tracks are backfilled via a dedicated flag; default behavior is unchanged.

## Model facts (verified from Essentia metadata)

- Files: `https://essentia.upf.edu/models/feature-extractors/musicnn/msd-musicnn-1.pb` and `.../msd-musicnn-1.json`.
- Algorithm: `TensorflowPredictMusiCNN`; same 16 kHz mono WAV preparation as EffNet.
- Embedding node `model/dense/BiasAdd` → `(N, 200)` float32.
- Tag node `model/Sigmoid` → `(N, 50)` float32; labels are the 50 entries in the JSON `classes` array.
- `N` is variable; never hardcode or reshape mismatches. Model files live in gitignored `models/`.

---

## Phase 1 — Plumbing (no pipeline behavior change)

Goal: every config/DB/worker primitive exists, but with MusicNN disabled the app behaves exactly as today.

Files: `pipeline_config.py`, `db_manager.py`, `inference_worker.py`, `pipeline.py` (flags/preflight only), tests.

- Add config/env: `SONGANALYSER_ENABLE_MUSICNN` (default `false`), `SONGANALYSER_MUSICNN_MODEL` (`msd-musicnn-1.pb`), `SONGANALYSER_MUSICNN_LABELS` (`msd-musicnn-1.json`), `SONGANALYSER_MUSICNN_MODEL_NAME` (`msd-musicnn`), `SONGANALYSER_MUSICNN_MODEL_VERSION` (`1`). Reuse existing timeout/thread settings.
- Add CLI flags `--enable-musicnn` and `--backfill-musicnn` (the latter implies the former), but do not wire them into processing yet.
- Extend `preflight_models()` to require MusicNN model + labels when enabled, and validate the label JSON has exactly 50 classes.
- Bump `schema_version` to 2 and add `tag_predictions` additively (`CREATE TABLE IF NOT EXISTS`, cascade FK to `tracks`, unique `(track_id, model_name, model_version)`, blob/dtype/len columns, created_at). Never drop or rewrite existing rows.
- Extend `inference_worker.py`: `--model-family {effnet,musicnn}` (default `effnet`), `--musicnn-model`, `--musicnn-output`, `--tag-output`, `--enable-tags`, node-name defaults from the metadata. MusicNN path runs two `TensorflowPredictMusiCNN` instances over the same loaded audio (one per output node), validates `(N, 200)` embeddings and `(N, 50)` tags as float32/finite/variable `N`, and extends the result JSON with tag shape. EffNet path unchanged.
- Tests: config defaults/overrides; additive schema creation on an existing v1 DB; worker arg parsing and output validation with mocked Essentia/numpy. All existing tests remain green.

**Done when:** full suite passes with MusicNN off; preflight and worker unit tests exist; no production run path has changed.

**State: implemented.** Config/CLI flags, preflight validation, additive v2 schema, and worker `--model-family musicnn` support are in place with 12 new tests.

## Phase 2 — Pipeline orchestration and backfill

Goal: real per-track processing, persistence, smoke test, and backfill.

Files: `pipeline.py`, `db_manager.py` (tag persistence helper if needed), tests.

- Generalize `validate_embedding_file(path, expected_dim=...)`; add `validate_tag_file(...)` with expected class count and matching frame count.
- Replace the growing worker output tuples with a small `WorkerOutputs` dataclass.
- Add `scope` to `process_track`: `effnet`, `musicnn`, or both. Run one worker per enabled family; persist only that family's outputs. MusicNN embeddings use its configured model name/version; tags go to `tag_predictions`.
- Failure semantics: a MusicNN failure marks the track `FAILED` with an error code, same as genre failures today. Partial success is not silently accepted.
- Extend `iter_eligible_tracks` so `--backfill-musicnn` selects `COMPLETED` tracks missing MusicNN embeddings (reuse `get_tracks_missing_embedding` with MusicNN model name/version) and routes them through `scope="musicnn"`; EffNet rows are untouched.
- Extend `run_smoke_test()` to exercise every enabled family so bad model files fail at startup.
- Tests: worker command flags/output paths, `(N, 200)`/`(N, 50)` validation, tag label-count mismatch, persistence into both tables, backfill selection, failure marking, smoke test with both families, and unchanged behavior with MusicNN off.

**Done when:** full suite green; a test-mode run with `--enable-musicnn` writes both embedding sets and tags; `--backfill-musicnn` only fills missing MusicNN rows.

**State: implemented.** Processing scope, per-family worker invocations and artifact validation, tag persistence, MusicNN failure semantics, backfill selection, and multi-family smoke tests are in place with 9 new tests (86 total green).

## Phase 3 — Reporting, docs, and verification

Goal: make results visible and the feature usable by a human.

Files: `similarity_report.py`, `README.md`, `.env.example`, `models/`, tests.

- Download the two model files into gitignored `models/` using the URLs above.
- Extend `similarity_report.py` with `--tag-model/--tag-version` reading `tag_predictions`, keeping existing `--genre-*` behavior backward compatible. Embedding selection already works via `--embedding-model msd-musicnn --embedding-version 1`.
- Document new env vars/flags and model files in README and `.env.example`; note tags are Last.fm/MSD tags, not Discogs genres.
- Manual verification:
  - `.venv/bin/python -m unittest discover -s tests -p "test_*.py"`
  - `.venv/bin/python pipeline.py --mode test --skip-sync --max-tracks 1 --enable-musicnn`
  - `.venv/bin/python pipeline.py --backfill-musicnn --max-tracks N`
  - `.venv/bin/python similarity_report.py --embedding-model msd-musicnn --embedding-version 1 --tag-model msd-musicnn --tag-version 1 --limit 5`

**Done when:** report shows MusicNN neighbors and MSD tags; README commands work; full suite green.

**State: implemented and verified.** `similarity_report.py` has opt-in `--tag-model/--tag-version/--tags` support for `tag_predictions` (genre behavior unchanged), README/.env.example document the MusiCNN files, flags, and variables, and the two model files are in gitignored `models/`. Verification: 94 tests green; dual-family smoke test `(9, 1280)/(9, 400)/(5, 200)/(5, 50)`; a temp-DB backfill downloaded/processed one real Navidrome track into `(155, 200)` embeddings plus 50 tags while leaving EffNet rows untouched; text reports show MSD tags only when explicitly enabled.

---

## Constraints and assumptions

- Do not change EffNet architecture, tensor I/O, or frame/hop/batch settings from `docs/PIPELINE_SPECS.md`.
- Backfill temporarily flips a `COMPLETED` track to `PROCESSING` and back, updating `last_processed_at`; no EffNet data is deleted.
- One worker subprocess per family doubles inference startup when both are enabled; backfill only touches tracks missing MusicNN data.
- This file remains the single source of truth for the intended design; Phases 1, 2, and 3 are implemented.

---

## Addendum — similarity report deduplication (2026-11-24)

Because the library can contain the same album on more than one server (e.g. `ARTIFACTS:VØID` vs `ARTIFACTS：VØID`, with different Navidrome IDs and sometimes translated titles/artist aliases), `similarity_report.py` now collapses duplicate songs by default when the selected embedding model matches `SONGANALYSER_MUSICNN_MODEL_NAME` (`msd-musicnn` by default). EffNet reports are unchanged.

- Duplicate rule: cosine >= `0.999`, or cosine >= `0.99` with NFKC-normalized matching title and matching album or artist. The lowest local track ID is the representative.
- The report shows one row per song, lists the hidden copies under `duplicates`, and excludes all copies in a group from every neighbor list. JSON adds a `deduplication` summary.
- Overrides: `--dedupe` / `--no-dedupe`, `--dedupe-threshold`, `--dedupe-metadata-threshold`.
- Verified against `temp/songanalyser.db`: 11 duplicate groups hidden from 368 MusicNN-covered tracks; all were genuine cross-server copies, including alias/translated-title pairs.
