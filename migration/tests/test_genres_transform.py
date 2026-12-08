from __future__ import annotations

import json
import struct
import unittest

from migration.genres.transform import GenreTransformError, top_genre_predictions


def pack_scores(scores: list[float]) -> bytes:
    return struct.pack(f"<{len(scores)}f", *scores)


class GenreTransformTests(unittest.TestCase):
    def _top(self, labels, scores, *, dtype="float32", limit=10):
        return top_genre_predictions(
            json.dumps(labels),
            pack_scores(scores),
            len(scores),
            scores_dtype=dtype,
            limit=limit,
        )

    def test_returns_top_ten_in_descending_score_order(self) -> None:
        labels = [f"genre-{index:02d}" for index in range(15)]
        scores = [index / 100.0 for index in range(15)]

        result = self._top(labels, scores)

        self.assertEqual(len(result), 10)
        self.assertEqual([item.rank for item in result], list(range(1, 11)))
        self.assertEqual(
            [item.genre for item in result],
            [f"genre-{index:02d}" for index in range(14, 4, -1)],
        )
        self.assertAlmostEqual(result[0].score, 0.14, places=6)

    def test_ties_are_broken_by_genre_name(self) -> None:
        result = self._top(["zeta", "alpha", "middle"], [0.5, 0.5, 0.5])

        self.assertEqual([item.genre for item in result], ["alpha", "middle", "zeta"])

    def test_fewer_than_ten_labels_are_returned(self) -> None:
        result = self._top(["a", "b", "c"], [0.1, 0.3, 0.2])

        self.assertEqual([item.genre for item in result], ["b", "c", "a"])
        self.assertEqual([item.rank for item in result], [1, 2, 3])

    def test_duplicate_labels_keep_the_highest_score(self) -> None:
        result = self._top(["x", "x", "y"], [0.2, 0.5, 0.1])

        self.assertEqual(
            [(item.rank, item.genre) for item in result],
            [(1, "x"), (2, "y")],
        )
        self.assertAlmostEqual(result[0].score, 0.5, places=6)
        self.assertAlmostEqual(result[1].score, 0.1, places=6)

    def test_limit_is_applied_before_ranking(self) -> None:
        result = self._top(["a", "b", "c"], [0.1, 0.3, 0.2], limit=2)

        self.assertEqual([item.genre for item in result], ["b", "c"])

    def test_invalid_json_is_rejected(self) -> None:
        with self.assertRaises(GenreTransformError):
            top_genre_predictions("not json", pack_scores([0.5]), 1)

    def test_label_and_score_count_mismatch_is_rejected(self) -> None:
        with self.assertRaises(GenreTransformError):
            top_genre_predictions(
                json.dumps(["a", "b"]),
                pack_scores([0.5]),
                1,
            )

    def test_non_finite_scores_are_rejected(self) -> None:
        with self.assertRaises(GenreTransformError):
            self._top(["a", "b"], [0.5, float("nan")])

    def test_out_of_range_scores_are_rejected(self) -> None:
        with self.assertRaises(GenreTransformError):
            self._top(["a"], [1.5])
        with self.assertRaises(GenreTransformError):
            self._top(["a"], [-0.1])

    def test_unsupported_dtype_is_rejected(self) -> None:
        with self.assertRaises(GenreTransformError):
            self._top(["a"], [0.5], dtype="float64")

    def test_limit_bounds_are_validated(self) -> None:
        with self.assertRaises(GenreTransformError):
            self._top(["a"], [0.5], limit=0)
        with self.assertRaises(GenreTransformError):
            self._top(["a"], [0.5], limit=11)

    def test_empty_or_non_string_labels_are_rejected(self) -> None:
        with self.assertRaises(GenreTransformError):
            top_genre_predictions(json.dumps([]), b"", 0)
        with self.assertRaises(GenreTransformError):
            self._top(["a", 3], [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
