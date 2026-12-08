"""Cover Art Archive image migration from stored releases to PostgreSQL.

This package is intentionally isolated from ``migration.main``: it never
downloads audio, runs ``fpcalc``, or calls AcoustID/MusicBrainz fingerprint
lookups. It reads the target tracks, resolves releases from the local PoC
output (falling back to a MusicBrainz recording lookup), verifies each release
against the Cover Art Archive, and stores the returned image metadata.
"""
