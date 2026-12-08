"""Conversion of source float32 embeddings into migration-ready vectors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from db_manager import deserialize_float32_vector

from .config import DEFAULT_EMBEDDING_DIM


class EmbeddingConversionError(ValueError):
    """Raised when a source embedding cannot be normalized or packed."""


@dataclass(frozen=True)
class EncodedEmbedding:
    """L2-normalized little-endian float16 vector for PostgreSQL BYTEA."""

    vector_blob: bytes
    dim: int

    def __len__(self) -> int:
        return len(self.vector_blob)


def encode_embedding(
    blob: bytes | bytearray | memoryview,
    *,
    dim: int = DEFAULT_EMBEDDING_DIM,
) -> EncodedEmbedding:
    """Decode a pooled SQLite float32 blob and return normalized ``<f2`` bytes."""
    if dim <= 0:
        raise EmbeddingConversionError("dim must be > 0")
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise EmbeddingConversionError(
            f"embedding blob must be bytes-like, got {type(blob).__name__}"
        )

    try:
        values = deserialize_float32_vector(bytes(blob), dim)
    except (TypeError, ValueError) as exc:
        raise EmbeddingConversionError(str(exc)) from exc

    vector = np.asarray(values, dtype=np.float32)
    if vector.shape != (dim,):
        raise EmbeddingConversionError(
            f"embedding shape mismatch: expected ({dim},), got {vector.shape}"
        )
    if not np.isfinite(vector).all():
        raise EmbeddingConversionError("embedding contains non-finite values")

    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 0.0:
        raise EmbeddingConversionError("embedding norm must be finite and > 0")

    normalized = (vector / np.float32(norm)).astype(np.float32, copy=False)
    packed = normalized.astype(np.dtype("<f2"), copy=False).tobytes(order="C")
    expected_bytes = dim * 2
    if len(packed) != expected_bytes:
        raise EmbeddingConversionError(
            f"packed embedding size mismatch: expected {expected_bytes} bytes, "
            f"got {len(packed)}"
        )
    return EncodedEmbedding(vector_blob=packed, dim=dim)


__all__ = ["EmbeddingConversionError", "EncodedEmbedding", "encode_embedding"]
