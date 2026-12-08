-- SongAnalyser migration target schema: top genre predictions.
-- Additive migration for the separate genre-only pipeline.

CREATE TABLE IF NOT EXISTS track_genres (
    track_id       BIGINT NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
    model_version  SMALLINT NOT NULL DEFAULT 1,
    rank           SMALLINT NOT NULL CHECK (rank BETWEEN 1 AND 10),
    genre          TEXT NOT NULL,
    score          REAL NOT NULL CHECK (score BETWEEN 0 AND 1),

    PRIMARY KEY (track_id, model_version, rank),
    UNIQUE (track_id, model_version, genre)
);

CREATE INDEX IF NOT EXISTS idx_track_genres_genre
    ON track_genres (genre, score DESC);
