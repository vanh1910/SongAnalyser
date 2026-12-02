from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import similarity_report
from db_manager import DatabaseManager


class SimilarityReportDedupeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "dedupe.db"

        db = DatabaseManager(self.db_path)
        db.initialize()
        for album_id, name in (
            ("alb-ascii", "Artifacts:VØID"),
            ("alb-wide", "Artifacts：VØID"),
            ("alb-other", "Other Album"),
        ):
            db.upsert_album({"id": album_id, "name": name, "artist": "Various Artists"})

        # (key, navidrome id, album id, album name, title, artist, vector)
        fixtures = [
            ("a", "trk-a", "alb-ascii", "Artifacts:VØID", "Atraqiria", "Connexio", [1.0, 0.0, 0.0]),
            ("b", "trk-b", "alb-wide", "Artifacts：VØID", "Atraqiria", "Connexio", [1.0, 0.0, 0.0]),
            ("c", "trk-c", "alb-ascii", "Artifacts:VØID", "Back to (0, 0)", "Chroma", [0.0, 1.0, 0.0]),
            ("d", "trk-d", "alb-wide", "Artifacts：VØID", "Back to (0,0)", "黒魔", [0.0, 1.0, 0.0]),
            ("e", "trk-e", "alb-other", "Other Album", "Different Song", "Someone", [0.0, 0.0, 1.0]),
            (
                "f",
                "trk-f",
                "alb-ascii",
                "Artifacts:VØID",
                "Atraqiria (Extended)",
                "Connexio",
                [1.0, 0.2, 0.0],
            ),
            ("g", "trk-g", "alb-ascii", "Artifacts:VØID", "Shattered Onyx", "Xeudo Code", [1.0, 0.05, 0.0]),
            ("h", "trk-h", "alb-wide", "Artifacts：VØID", "Shattered Onyx", "Xeudo Code", [1.0, 0.1, 0.0]),
        ]
        self.ids: dict[str, int] = {}
        for key, track_id, album_id, album_name, title, artist, values in fixtures:
            self.ids[key] = db.upsert_track(
                {
                    "id": track_id,
                    "album_id": album_id,
                    "album_name": album_name,
                    "title": title,
                    "artist": artist,
                    "suffix": "flac",
                    "path": f"{album_name}/{title}.flac",
                }
            )
            for model_name in ("msd-musicnn", "discogs-effnet-bs64", "custom-musicnn"):
                db.save_embedding(
                    track_id=self.ids[key],
                    embedding_kind="pooled",
                    model_name=model_name,
                    model_version="1",
                    values=values,
                    pooling="mean",
                )
        db.close()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def _load(self, model_name: str = "msd-musicnn"):
        conn = similarity_report.connect_readonly(self.db_path)
        try:
            tracks = similarity_report.load_tracks(conn)
            vectors, _ = similarity_report.load_embeddings(
                conn, model_name=model_name, model_version="1", preferred="mean"
            )
        finally:
            conn.close()
        return tracks, vectors

    def _groups(self):
        tracks, vectors = self._load()
        by_id = {int(track["id"]): track for track in tracks}
        return similarity_report.find_duplicate_groups(
            [int(track["id"]) for track in tracks], vectors, by_id
        )

    def _run_json(self, argv: list[str], env: dict[str, str] | None = None) -> dict:
        output = io.StringIO()
        with (
            patch.object(similarity_report, "load_env", lambda: None),
            patch.dict(os.environ, env or {}, clear=True),
            redirect_stdout(output),
        ):
            code = similarity_report.main(
                [
                    "--db",
                    str(self.db_path),
                    "--neighbors",
                    "5",
                    "--genres",
                    "0",
                    "--json",
                    *argv,
                ]
            )
        self.assertEqual(code, 0)
        return json.loads(output.getvalue())

    def test_normalize_metadata_folds_width_case_and_punctuation(self) -> None:
        self.assertEqual(
            similarity_report.normalize_metadata(" ARTIFACTS：VØID "), "artifacts vøid"
        )
        self.assertEqual(
            similarity_report.normalize_metadata("Artifacts:VØID"), "artifacts vøid"
        )
        self.assertEqual(similarity_report.normalize_metadata(None), "")

    def test_find_duplicate_groups_uses_audio_and_metadata(self) -> None:
        groups = self._groups()

        self.assertEqual(
            set(groups), {self.ids["a"], self.ids["c"], self.ids["g"]}
        )
        self.assertEqual(
            [duplicate_id for duplicate_id, _ in groups[self.ids["a"]]],
            [self.ids["b"]],
        )
        self.assertEqual(
            [duplicate_id for duplicate_id, _ in groups[self.ids["c"]]],
            [self.ids["d"]],
        )
        # Lower cosine but matching normalized title/album: metadata tier.
        duplicates = groups[self.ids["g"]]
        self.assertEqual([duplicate_id for duplicate_id, _ in duplicates], [self.ids["h"]])
        self.assertGreaterEqual(duplicates[0][1], 0.99)
        self.assertLess(duplicates[0][1], 0.999)

        hidden = {
            duplicate_id
            for copies in groups.values()
            for duplicate_id, _ in copies
        }
        self.assertNotIn(self.ids["e"], hidden)
        self.assertNotIn(self.ids["f"], hidden)

    def test_distinct_version_is_not_a_duplicate(self) -> None:
        groups = self._groups()
        all_grouped = set(groups) | {
            duplicate_id for copies in groups.values() for duplicate_id, _ in copies
        }
        self.assertNotIn(self.ids["f"], all_grouped)

    def test_build_report_collapses_rows_and_lists_duplicates(self) -> None:
        tracks, vectors = self._load()
        groups = self._groups()
        hidden = {
            duplicate_id for copies in groups.values() for duplicate_id, _ in copies
        }
        candidates = [
            int(track["id"]) for track in tracks if int(track["id"]) not in hidden
        ]
        neighbors = similarity_report.similarity_neighbors(
            candidates, vectors, neighbors=3, min_similarity=None
        )
        report = similarity_report.build_report(
            tracks,
            vectors,
            {},
            neighbors,
            neighbor_limit=3,
            genre_limit=0,
            duplicate_groups=groups,
        )

        self.assertEqual(
            {entry["id"] for entry in report},
            {self.ids[key] for key in ("a", "c", "e", "f", "g")},
        )
        by_id = {entry["id"]: entry for entry in report}
        duplicate = by_id[self.ids["a"]]["duplicates"][0]
        self.assertEqual(duplicate["id"], self.ids["b"])
        self.assertEqual(duplicate["title"], "Atraqiria")
        self.assertEqual(duplicate["album"], "Artifacts：VØID")
        self.assertAlmostEqual(duplicate["similarity"], 1.0, places=5)
        self.assertEqual(by_id[self.ids["e"]]["duplicates"], [])

    def test_neighbors_never_include_duplicate_copies(self) -> None:
        tracks, vectors = self._load()
        groups = self._groups()
        hidden = {
            duplicate_id for copies in groups.values() for duplicate_id, _ in copies
        }
        candidates = [
            int(track["id"]) for track in tracks if int(track["id"]) not in hidden
        ]
        neighbors = similarity_report.similarity_neighbors(
            candidates, vectors, neighbors=5, min_similarity=None
        )

        self.assertTrue(neighbors)
        for track_id, items in neighbors.items():
            self.assertFalse({neighbor_id for neighbor_id, _ in items} & hidden, track_id)
        self.assertNotIn(self.ids["b"], [neighbor_id for neighbor_id, _ in neighbors[self.ids["a"]]])
        self.assertNotIn(self.ids["h"], [neighbor_id for neighbor_id, _ in neighbors[self.ids["g"]]])

        filtered = similarity_report.similarity_neighbors(
            candidates, vectors, neighbors=5, min_similarity=0.99
        )
        self.assertTrue(
            all(similarity >= 0.99 for items in filtered.values() for _, similarity in items)
        )

    def test_musicnn_dedupes_by_default_and_effnet_does_not(self) -> None:
        musicnn = self._run_json(["--embedding-model", "msd-musicnn"])
        self.assertEqual(musicnn["deduplication"]["groups"], 3)
        self.assertEqual(musicnn["deduplication"]["duplicate_tracks"], 3)
        self.assertEqual(
            {entry["id"] for entry in musicnn["tracks"]},
            {self.ids[key] for key in ("a", "c", "e", "f", "g")},
        )
        self.assertTrue(all("duplicates" in entry for entry in musicnn["tracks"]))

        effnet = self._run_json(["--embedding-model", "discogs-effnet-bs64"])
        self.assertNotIn("deduplication", effnet)
        self.assertEqual(len(effnet["tracks"]), 8)
        self.assertTrue(all("duplicates" not in entry for entry in effnet["tracks"]))

    def test_explicit_flags_override_model_default(self) -> None:
        off = self._run_json(["--embedding-model", "msd-musicnn", "--no-dedupe"])
        self.assertNotIn("deduplication", off)
        self.assertEqual(len(off["tracks"]), 8)

        on = self._run_json(["--embedding-model", "discogs-effnet-bs64", "--dedupe"])
        self.assertEqual(on["deduplication"]["groups"], 3)
        self.assertEqual(len(on["tracks"]), 5)

    def test_custom_musicnn_model_name_controls_default(self) -> None:
        payload = self._run_json(
            ["--embedding-model", "custom-musicnn"],
            env={"SONGANALYSER_MUSICNN_MODEL_NAME": "custom-musicnn"},
        )
        self.assertEqual(payload["deduplication"]["model"], "custom-musicnn")
        self.assertEqual(payload["deduplication"]["groups"], 3)

    def test_invalid_threshold_is_rejected(self) -> None:
        output = io.StringIO()
        errors = io.StringIO()
        with (
            patch.object(similarity_report, "load_env", lambda: None),
            patch.dict(os.environ, {}, clear=True),
            redirect_stdout(output),
            redirect_stderr(errors),
        ):
            code = similarity_report.main(
                [
                    "--db",
                    str(self.db_path),
                    "--embedding-model",
                    "msd-musicnn",
                    "--dedupe-threshold",
                    "2",
                    "--json",
                ]
            )
        self.assertEqual(code, 2)
        self.assertEqual(output.getvalue(), "")
        self.assertIn("--dedupe-threshold must be between -1 and 1", errors.getvalue())

    def test_print_text_shows_dedupe_summary_and_copies(self) -> None:
        tracks, vectors = self._load()
        groups = self._groups()
        hidden = {
            duplicate_id for copies in groups.values() for duplicate_id, _ in copies
        }
        candidates = [
            int(track["id"]) for track in tracks if int(track["id"]) not in hidden
        ]
        neighbors = similarity_report.similarity_neighbors(
            candidates, vectors, neighbors=3, min_similarity=None
        )
        report = similarity_report.build_report(
            tracks,
            vectors,
            {},
            neighbors,
            neighbor_limit=3,
            genre_limit=0,
            duplicate_groups=groups,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            similarity_report.print_text(
                report,
                db_path=self.db_path,
                embedding_label="msd-musicnn v1 (pooled=mean)",
                genre_label="genre v1",
                track_count=len(tracks),
                embedding_count=len(vectors),
                genre_count=0,
                embedding_skips={},
                show_missing=False,
                dedupe_summary={
                    "model": "msd-musicnn",
                    "groups": 3,
                    "duplicate_tracks": 3,
                },
            )
        text = output.getvalue()
        self.assertIn("Deduplication: on [msd-musicnn] | 3 group(s) | 3 duplicate row(s) hidden", text)
        self.assertIn("Duplicate copies:", text)
        self.assertIn("Connexio — Atraqiria [Artifacts：VØID]", text)

    def test_dimension_mismatch_and_zero_vector_are_ignored(self) -> None:
        vectors = {
            1: {"values": [1.0, 0.0, 0.0], "pooling": "mean"},
            2: {"values": [1.0, 0.0, 0.0], "pooling": "mean"},
            3: {"values": [1.0, 0.0], "pooling": "mean"},
            4: {"values": [0.0, 0.0, 0.0], "pooling": "mean"},
        }
        prepared = similarity_report.prepared_vectors([1, 2, 3, 4], vectors)
        groups = similarity_report.find_duplicate_groups(
            [1, 2, 3, 4], vectors, {}, prepared=prepared
        )
        self.assertEqual(set(groups), {1})
        self.assertEqual([duplicate_id for duplicate_id, _ in groups[1]], [2])

        neighbors = similarity_report.similarity_neighbors(
            [1, 2, 3, 4],
            vectors,
            neighbors=2,
            min_similarity=None,
            prepared=prepared,
        )
        self.assertEqual(neighbors[3], [])
        self.assertEqual(neighbors[4], [])


if __name__ == "__main__":
    unittest.main()
