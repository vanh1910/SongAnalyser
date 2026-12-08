from __future__ import annotations

import re
import unittest
from pathlib import Path


SQL_PATH = Path(__file__).resolve().parents[1] / "sql" / "0001_init.sql"

EXPECTED_TABLES = {
    "tracks",
    "track_recording_variants",
    "artists",
    "track_artists",
    "track_embeddings",
}

EXPECTED_INDEXES = {
    "idx_tracks_norm_exact",
    "idx_tracks_artist_trgm",
    "idx_tracks_title_trgm",
    "idx_track_recording_variants_track_id",
    "idx_track_artists_artist_id",
}


class MigrationSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sql = SQL_PATH.read_text(encoding="utf-8")

    def _names(self, pattern: str) -> set[str]:
        return {match.group(1).lower() for match in re.finditer(pattern, self.sql, re.I)}

    def _table_body(self, name: str) -> str:
        match = re.search(
            rf"CREATE\s+TABLE\s+{re.escape(name)}\s*\((.*?)\)\s*;",
            self.sql,
            re.I | re.S,
        )
        self.assertIsNotNone(match, f"missing CREATE TABLE {name}")
        assert match is not None
        return match.group(1)

    def test_extension_and_tables(self) -> None:
        self.assertRegex(self.sql, r"CREATE\s+EXTENSION\s+IF\s+NOT\s+EXISTS\s+pg_trgm", re.I)
        tables = self._names(
            r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?([a-z_][a-z0-9_]*)\b"
        )
        self.assertEqual(tables, EXPECTED_TABLES)

    def test_indexes(self) -> None:
        indexes = self._names(
            r"CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?"
            r"([a-z_][a-z0-9_]*)\b"
        )
        self.assertEqual(indexes, EXPECTED_INDEXES)
        self.assertEqual(self.sql.count("gin_trgm_ops"), 2)

    def test_tracks_contract(self) -> None:
        body = self._table_body("tracks")
        self.assertRegex(body, r"\bprimary_mbid\s+UUID\s+UNIQUE\s+NOT NULL")
        self.assertRegex(body, r"\balias_mbids\s+UUID\[\]\s+NOT NULL")
        self.assertRegex(body, r"\breleases_summary\s+JSONB\s+NOT NULL")
        self.assertRegex(body, r"\brelations\s+JSONB\s+NOT NULL")
        self.assertRegex(body, r"\bnorm_title\s+TEXT\s+NOT NULL")
        self.assertRegex(body, r"\bnorm_artist\s+TEXT\s+NOT NULL")

    def test_variants_and_artists_contract(self) -> None:
        variants = self._table_body("track_recording_variants")
        self.assertRegex(variants, r"\brecording_mbid\s+UUID\s+NOT NULL")
        self.assertRegex(variants, r"\bacoustid_id\s+UUID\s+NOT NULL")
        self.assertRegex(variants, r"UNIQUE\s*\(track_id,\s*recording_mbid\)")

        artists = self._table_body("artists")
        self.assertRegex(artists, r"\brelations\s+JSONB\s+NOT NULL")

        track_artists = self._table_body("track_artists")
        self.assertRegex(track_artists, r"\bjoin_phrase\s+VARCHAR\(32\)\s+NOT NULL")
        self.assertRegex(track_artists, r"\bposition\s+SMALLINT\s+NOT NULL")
        self.assertRegex(
            track_artists,
            r"PRIMARY\s+KEY\s*\(track_id,\s*artist_id,\s*position\)",
        )

    def test_embedding_contract(self) -> None:
        body = self._table_body("track_embeddings")
        self.assertRegex(body, r"\bmodel_version\s+SMALLINT\s+NOT NULL")
        self.assertRegex(body, r"\bdim\s+SMALLINT\s+NOT NULL")
        self.assertRegex(body, r"\bvector_blob\s+BYTEA\s+NOT NULL")
        self.assertRegex(body, r"PRIMARY\s+KEY\s*\(track_id,\s*model_version\)")
        self.assertIn("float16", body)
        self.assertIn("2,560 bytes", body)


if __name__ == "__main__":
    unittest.main()
