-- SongAnalyser migration target schema (Phase 1).
-- PostgreSQL stores only the canonical/clean migration tables.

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
