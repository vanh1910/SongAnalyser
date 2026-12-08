"""Pure top-N extraction from stored genre predictions."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

from db_manager import deserialize_float32_vector


MAX_GENRE_RANK = 10
SUPPORTED_SCORE_DTYPES = frozenset({"float32"})


class GenreTransformError(ValueError):
    """Raised when a stored genre prediction row cannot be converted."""


@dataclass(frozen=True)
class GenrePrediction:
    """One ranked genre for a migrated track."""

    rank: int
    genre: str
    score: float


def top_genre_predictions(
    labels_json: str,
    scores_blob: bytes | bytearray | memoryview,
    scores_len: int,
    *,
    scores_dtype: str = "float32",
    limit: int = MAX_GENRE_RANK,
) -> list[GenrePrediction]:
    """Decode one source row and return its top ``limit`` genres.

    The source stores every label and a float32 vector in one row. Ties are
    broken by genre name so reruns produce identical ranks. Repeated labels
    keep their highest score.
    """
    if not 1 <= int(limit) <= MAX_GENRE_RANK:
        raise GenreTransformError(
            f"limit must be between 1 and {MAX_GENRE_RANK}, got {limit}"
        )
    if int(scores_len) <= 0:
        raise GenreTransformError("scores_len must be > 0")
    if str(scores_dtype).strip().lower() not in SUPPORTED_SCORE_DTYPES:
        raise GenreTransformError(
            f"unsupported scores_dtype {scores_dtype!r}; expected float32"
        )

    labels = _decode_labels(labels_json)
    if len(labels) != int(scores_len):
        raise GenreTransformError(
            f"label count {len(labels)} does not match scores_len {scores_len}"
        )

    try:
        scores = deserialize_float32_vector(bytes(scores_blob), int(scores_len))
    except (TypeError, ValueError) as exc:
        raise GenreTransformError(str(exc)) from exc

    if len(scores) != len(labels):
        raise GenreTransformError(
            f"decoded score count {len(scores)} does not match label count {len(labels)}"
        )

    best: dict[str, float] = {}
    for label, raw_score in zip(labels, scores):
        score = float(raw_score)
        if not math.isfinite(score):
            raise GenreTransformError(f"genre {label!r} has a non-finite score")
        if score < 0.0 or score > 1.0:
            raise GenreTransformError(
                f"genre {label!r} score {score!r} is outside [0, 1]"
            )
        previous = best.get(label)
        if previous is None or score > previous:
            best[label] = score

    ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[: int(limit)]
    return [
        GenrePrediction(rank=index, genre=genre, score=score)
        for index, (genre, score) in enumerate(ranked, start=1)
    ]


def _decode_labels(labels_json: str) -> list[str]:
    if not isinstance(labels_json, str):
        raise GenreTransformError(
            f"labels_json must be text, got {type(labels_json).__name__}"
        )
    try:
        raw_labels = json.loads(labels_json)
    except json.JSONDecodeError as exc:
        raise GenreTransformError(f"labels_json is not valid JSON: {exc}") from exc

    if not isinstance(raw_labels, list) or not raw_labels:
        raise GenreTransformError("labels_json must contain a non-empty list")

    labels: list[str] = []
    for value in raw_labels:
        if not isinstance(value, str):
            raise GenreTransformError("labels_json entries must be strings")
        label = value.strip()
        if not label:
            raise GenreTransformError("labels_json entries must not be empty")
        labels.append(label)
    return labels


__all__ = [
    "GenrePrediction",
    "GenreTransformError",
    "MAX_GENRE_RANK",
    "top_genre_predictions",
]
