"""Read-only genre-prediction migration from SQLite to PostgreSQL.

This package is intentionally isolated from ``migration.main``: it performs no
Navidrome downloads, no fingerprinting, and no AcoustID/MusicBrainz calls. It
reuses the stored genre predictions and the local migration checkpoint.
"""
