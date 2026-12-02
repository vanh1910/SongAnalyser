from __future__ import annotations

import io
import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import similarity_report
from db_manager import DatabaseManager, serialize_float32_vector


class SimilarityReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "report.db"

        db = DatabaseManager(self.db_path)
        db.initialize()
        db.upsert_album({"id": "alb-1", "name": "Album One", "artist": "Artist A"})
        self.track_id = db.upsert_track(
            {
                "id": "trk-1",
                "album_id": "alb-1",
                "title": "Track One",
                "artist": "Artist A",
                "album_name": "Album One",
                "suffix": "mp3",
                "path": "Album One/Track One.mp3",
            }
        )
        db.save_embedding(
            track_id=self.track_id,
            embedding_kind="pooled",
            model_name="msd-musicnn",
            model_version="1",
            values=[1.0, 0.0, 0.5],
            pooling="mean",
        )
        db.save_tag_predictions(
            track_id=self.track_id,
            labels=["rock", "pop", "jazz"],
            scores=[0.1, 0.9, 0.5],
            model_name="msd-musicnn",
            model_version="1",
        )
        db.close()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _insert_tag_row(
        self,
        *,
        model_version: str,
        labels_json: str,
        scores: list[float],
        scores_dtype: str = "float32",
        scores_len: int | None = None,
    ) -> None:
        blob, length = serialize_float32_vector(scores)
        conn = sqlite3.connect(self.db_path)
        try:
            conn.execute(
                """
                INSERT INTO tag_predictions (
                    track_id, model_name, model_version, labels_json,
                    scores_blob, scores_dtype, scores_len, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.track_id,
                    "msd-musicnn",
                    model_version,
                    labels_json,
                    blob,
                    scores_dtype,
                    length if scores_len is None else scores_len,
                    "2026-01-01T00:00:00+00:00",
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def _read_report_data(self) -> tuple[list[dict], dict, dict, dict]:
        conn = similarity_report.connect_readonly(self.db_path)
        try:
            tracks = similarity_report.load_tracks(conn)
            vectors, _ = similarity_report.load_embeddings(
                conn,
                model_name="msd-musicnn",
                model_version="1",
                preferred="mean",
            )
            tags, _ = similarity_report.load_tags(
                conn, model_name="msd-musicnn", model_version="1"
            )
            genres, _ = similarity_report.load_genres(
                conn, model_name="genre-discogs400-discogs-effnet", model_version="1"
            )
        finally:
            conn.close()
        return tracks, vectors, tags, genres

    def test_load_tags_reads_valid_predictions(self) -> None:
        conn = similarity_report.connect_readonly(self.db_path)
        try:
            tags, skipped = similarity_report.load_tags(
                conn, model_name="msd-musicnn", model_version="1"
            )
        finally:
            conn.close()

        self.assertEqual(set(tags), {self.track_id})
        self.assertEqual(tags[self.track_id]["labels"], ["rock", "pop", "jazz"])
        self.assertAlmostEqual(float(tags[self.track_id]["scores"][1]), 0.9, places=5)
        self.assertEqual(skipped, {})

    def test_load_tags_skips_malformed_rows(self) -> None:
        self._insert_tag_row(
            model_version="bad-dtype",
            labels_json='["rock"]',
            scores=[0.5],
            scores_dtype="float64",
        )
        self._insert_tag_row(
            model_version="bad-length",
            labels_json='["rock", "pop", "jazz"]',
            scores=[0.5, 0.4],
        )
        self._insert_tag_row(
            model_version="bad-json",
            labels_json='{"not": "a list"}',
            scores=[0.5],
        )
        self._insert_tag_row(
            model_version="bad-len-column",
            labels_json='["rock"]',
            scores=[0.5],
            scores_len=0,
        )

        expected = {
            "bad-dtype": "unsupported scores dtype 'float64'",
            "bad-length": "label/score length mismatch (3 vs 2)",
            "bad-json": "labels_json is not a list",
            "bad-len-column": "scores_len is not positive",
        }
        conn = similarity_report.connect_readonly(self.db_path)
        try:
            for version, reason in expected.items():
                with self.subTest(version=version):
                    tags, skipped = similarity_report.load_tags(
                        conn, model_name="msd-musicnn", model_version=version
                    )
                    self.assertEqual(tags, {})
                    self.assertEqual(skipped[self.track_id], reason)
        finally:
            conn.close()

    def test_parse_args_tag_defaults_and_overrides(self) -> None:
        defaults = similarity_report.parse_args([])
        self.assertIsNone(defaults.tag_model)
        self.assertIsNone(defaults.tag_version)
        self.assertIsNone(defaults.tags)
        self.assertEqual(defaults.genres, 10)

        args = similarity_report.parse_args(
            ["--tag-model", "custom-musicnn", "--tag-version", "2", "--tags", "3"]
        )
        self.assertEqual(args.tag_model, "custom-musicnn")
        self.assertEqual(args.tag_version, "2")
        self.assertEqual(args.tags, 3)
        self.assertEqual(args.genres, 10)

    def test_build_report_includes_tags_only_when_enabled(self) -> None:
        tracks, vectors, tags, genres = self._read_report_data()
        neighbors = similarity_report.similarity_neighbors(
            [self.track_id], vectors, neighbors=0, min_similarity=None
        )

        off = similarity_report.build_report(
            tracks, vectors, genres, neighbors, neighbor_limit=0, genre_limit=0
        )
        self.assertNotIn("tags", off[0])

        on = similarity_report.build_report(
            tracks,
            vectors,
            genres,
            neighbors,
            neighbor_limit=0,
            genre_limit=0,
            tags=tags,
            tag_limit=2,
        )
        self.assertEqual(
            [item["label"] for item in on[0]["tags"]], ["pop", "jazz"]
        )
        self.assertNotIn("genres", on[0])

    def test_print_text_shows_tag_summary_and_scores(self) -> None:
        tracks, vectors, tags, genres = self._read_report_data()
        neighbors = similarity_report.similarity_neighbors(
            [self.track_id], vectors, neighbors=0, min_similarity=None
        )
        report = similarity_report.build_report(
            tracks,
            vectors,
            genres,
            neighbors,
            neighbor_limit=0,
            genre_limit=0,
            tags=tags,
            tag_limit=3,
        )

        output = io.StringIO()
        with redirect_stdout(output):
            similarity_report.print_text(
                report,
                db_path=self.db_path,
                embedding_label="msd-musicnn v1 (pooled=mean)",
                genre_label="genre-discogs400-discogs-effnet v1",
                track_count=1,
                embedding_count=1,
                genre_count=0,
                embedding_skips={},
                show_missing=False,
                tag_label="msd-musicnn v1",
                tag_count=1,
            )
        text = output.getvalue()
        self.assertIn("Tags: 1/1 track(s) [msd-musicnn v1]", text)
        self.assertIn("      Tags:", text)
        self.assertIn("pop", text)
        self.assertIn("0.9000", text)

    def test_main_json_reports_tags_when_requested(self) -> None:
        argv = [
            "--db",
            str(self.db_path),
            "--embedding-model",
            "msd-musicnn",
            "--embedding-version",
            "1",
            "--tag-model",
            "msd-musicnn",
            "--tag-version",
            "1",
            "--neighbors",
            "0",
            "--genres",
            "0",
            "--json",
        ]
        output = io.StringIO()
        with (
            patch.object(similarity_report, "load_env", lambda: None),
            patch.dict(os.environ, {}, clear=True),
            redirect_stdout(output),
        ):
            code = similarity_report.main(argv)

        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["tag"]["model"], "msd-musicnn")
        self.assertEqual(payload["tag"]["version"], "1")
        self.assertEqual(payload["tag"]["tracks"], 1)
        self.assertEqual(payload["skipped_tags"], [])
        tags = payload["tracks"][0]["tags"]
        self.assertEqual(tags[0]["label"], "pop")
        self.assertEqual(tags[0]["score"], 0.9)

    def test_main_omits_tags_without_explicit_request(self) -> None:
        argv = [
            "--db",
            str(self.db_path),
            "--embedding-model",
            "msd-musicnn",
            "--embedding-version",
            "1",
            "--neighbors",
            "0",
            "--genres",
            "0",
            "--json",
        ]
        output = io.StringIO()
        with (
            patch.object(similarity_report, "load_env", lambda: None),
            patch.dict(os.environ, {}, clear=True),
            redirect_stdout(output),
        ):
            code = similarity_report.main(argv)

        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertNotIn("tag", payload)
        self.assertNotIn("skipped_tags", payload)
        self.assertNotIn("tags", payload["tracks"][0])

    def test_main_tags_zero_disables_explicit_tag_model(self) -> None:
        argv = [
            "--db",
            str(self.db_path),
            "--embedding-model",
            "msd-musicnn",
            "--embedding-version",
            "1",
            "--tag-model",
            "msd-musicnn",
            "--tags",
            "0",
            "--neighbors",
            "0",
            "--genres",
            "0",
            "--json",
        ]
        output = io.StringIO()
        with (
            patch.object(similarity_report, "load_env", lambda: None),
            patch.dict(os.environ, {}, clear=True),
            redirect_stdout(output),
        ):
            code = similarity_report.main(argv)

        self.assertEqual(code, 0)
        payload = json.loads(output.getvalue())
        self.assertNotIn("tag", payload)
        self.assertNotIn("tags", payload["tracks"][0])


if __name__ == "__main__":
    unittest.main()
