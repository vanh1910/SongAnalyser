from __future__ import annotations

import struct
import unittest

import numpy as np

from migration.embeddings import (
    EmbeddingConversionError,
    encode_embedding,
)


def float32_blob(values: list[float]) -> bytes:
    return struct.pack(f"<{len(values)}f", *values)


def decode_float16(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype="<f2").astype(np.float32)


class EmbeddingConversionTests(unittest.TestCase):
    def test_output_is_normalized_little_endian_float16(self) -> None:
        values = [3.0, 4.0, 0.0, 12.0]
        encoded = encode_embedding(float32_blob(values), dim=4)

        self.assertEqual(encoded.dim, 4)
        self.assertEqual(len(encoded.vector_blob), 4 * 2)
        self.assertEqual(len(encoded), len(encoded.vector_blob))

        decoded = decode_float16(encoded.vector_blob)
        norm = float(np.linalg.norm(decoded))
        self.assertAlmostEqual(norm, 1.0, places=3)
        np.testing.assert_allclose(
            decoded,
            np.asarray(values, dtype=np.float32) / 13.0,
            atol=1e-3,
        )

    def test_default_dim_matches_effnet(self) -> None:
        values = [1.0] * 1280
        encoded = encode_embedding(float32_blob(values))

        self.assertEqual(encoded.dim, 1280)
        self.assertEqual(len(encoded.vector_blob), 2560)

    def test_wrong_blob_length_raises(self) -> None:
        with self.assertRaises(EmbeddingConversionError):
            encode_embedding(float32_blob([1.0, 2.0]), dim=4)

    def test_non_finite_values_raise(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(EmbeddingConversionError):
                    encode_embedding(float32_blob([1.0, bad]), dim=2)

    def test_zero_vector_raises(self) -> None:
        with self.assertRaises(EmbeddingConversionError):
            encode_embedding(float32_blob([0.0, 0.0, 0.0]), dim=3)

    def test_invalid_dim_raises(self) -> None:
        with self.assertRaises(EmbeddingConversionError):
            encode_embedding(float32_blob([1.0]), dim=0)

    def test_non_bytes_input_raises(self) -> None:
        with self.assertRaises(EmbeddingConversionError):
            encode_embedding("not bytes", dim=1)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
