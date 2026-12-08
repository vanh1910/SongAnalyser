-- SongAnalyser migration target schema: Cover Art Archive images.
-- Additive migration for the separate cover-art-only pipeline.

CREATE TABLE IF NOT EXISTS track_release_cover_art (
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

CREATE INDEX IF NOT EXISTS idx_track_release_cover_art_release_mbid
    ON track_release_cover_art (release_mbid);
