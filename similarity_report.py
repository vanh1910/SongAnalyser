#!/usr/bin/env python3
"""Top-N similar tracks + top-N genre/MSD tag scores for every track.

For each track with a pooled embedding in the SongAnalyser DB, print the most
similar tracks (cosine similarity, self excluded) and its top genre scores.
MSD tags are opt-in via --tag-model/--tag-version (or --tags). Duplicate songs
are collapsed by default for the MusiCNN model; see --dedupe/--no-dedupe.

Read-only: opens SQLite with mode=ro; never contacts Navidrome, never imports
Essentia/TensorFlow, never writes to the DB or temp workspace.

    python similarity_report.py
    python similarity_report.py --neighbors 5 --genres 5 --limit 20
    python similarity_report.py --min-similarity 0.5
    python similarity_report.py --json > similarity-report.json
    python similarity_report.py --embedding-model msd-musicnn \
        --embedding-version 1 --tag-model msd-musicnn --tag-version 1 --limit 5
    python similarity_report.py --embedding-model msd-musicnn --no-dedupe
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import struct
import sys
import unicodedata
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from db_manager import deserialize_float32_vector

ROOT = Path(__file__).resolve().parent


def load_env() -> None:
    """Load .env like lib_manager: existing environment variables win."""
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    else:
        load_dotenv(env_path, override=False)


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Report similar tracks, genre scores, and optional MSD tags."
    )
    parser.add_argument(
        "--db",
        default=None,
        help="SQLite path (default: SONGANALYSER_DB_PATH or temp/songanalyser.db).",
    )
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-version", default=None)
    parser.add_argument("--genre-model", default=None)
    parser.add_argument("--genre-version", default=None)
    parser.add_argument(
        "--tag-model",
        default=None,
        help="Tag prediction model name; enables MSD tag reporting.",
    )
    parser.add_argument(
        "--tag-version",
        default=None,
        help="Tag prediction model version; enables MSD tag reporting.",
    )
    parser.add_argument("--pooling", default="mean", help="Preferred pooling (default: mean).")
    parser.add_argument(
        "--neighbors", type=int, default=10, help="Similar tracks per track (0 = off)."
    )
    parser.add_argument("--genres", type=int, default=10, help="Genres per track (0 = off).")
    parser.add_argument(
        "--tags",
        type=int,
        default=None,
        help="MSD tags per track (default: 10 when tags are enabled; 0 = off).",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Only print first N tracks (0 = all)."
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=None,
        help="Omit neighbors below this cosine similarity.",
    )
    dedupe_group = parser.add_mutually_exclusive_group()
    dedupe_group.add_argument(
        "--dedupe",
        dest="dedupe",
        action="store_true",
        default=None,
        help="Collapse duplicate songs (default on for the MusiCNN model).",
    )
    dedupe_group.add_argument(
        "--no-dedupe",
        dest="dedupe",
        action="store_false",
        default=None,
        help="Disable duplicate collapsing even for the MusiCNN model.",
    )
    parser.add_argument(
        "--dedupe-threshold",
        type=float,
        default=0.999,
        help="Cosine at or above which two embeddings are duplicates (default: 0.999).",
    )
    parser.add_argument(
        "--dedupe-metadata-threshold",
        type=float,
        default=0.99,
        help=(
            "Lower cosine bound for duplicates that also share normalized "
            "metadata (default: 0.99)."
        ),
    )
    parser.add_argument(
        "--show-missing",
        action="store_true",
        help="List tracks with no usable pooled embedding.",
    )
    parser.add_argument("--json", action="store_true", dest="as_json")
    return parser.parse_args(argv)


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_tracks(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, navidrome_track_id, title, artist, album_name, status
        FROM tracks
        ORDER BY artist COLLATE NOCASE, album_name COLLATE NOCASE,
                 title COLLATE NOCASE, id
        """
    ).fetchall()
    return [dict(row) for row in rows]


def pooling_rank(pooling: Any, preferred: str) -> int:
    if pooling == preferred:
        return 0
    if pooling is None:
        return 1
    return 2


def load_embeddings(
    conn: sqlite3.Connection,
    *,
    model_name: str,
    model_version: str,
    preferred: str,
) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    """Return {track_id: {pooling, values}} and {track_id: skip_reason}."""
    rows = conn.execute(
        """
        SELECT track_id, pooling, dim, dtype, embedding_blob
        FROM track_embeddings
        WHERE embedding_kind = 'pooled' AND model_name = ? AND model_version = ?
        ORDER BY track_id
        """,
        (model_name, model_version),
    ).fetchall()

    chosen: dict[int, dict[str, Any]] = {}
    skipped: dict[int, str] = {}

    for row in rows:
        track_id = int(row["track_id"])
        dim = row["dim"]
        dtype = str(row["dtype"] or "")
        if dim is None or int(dim) <= 0:
            skipped[track_id] = "embedding has no dimension"
            continue
        if dtype and dtype != "float32":
            skipped[track_id] = f"unsupported embedding dtype {dtype!r}"
            continue
        try:
            values = deserialize_float32_vector(row["embedding_blob"], int(dim))
        except (ValueError, struct.error) as exc:
            skipped[track_id] = f"cannot decode embedding: {exc}"
            continue

        existing = chosen.get(track_id)
        if existing is None or pooling_rank(row["pooling"], preferred) < pooling_rank(
            existing["pooling"], preferred
        ):
            chosen[track_id] = {"pooling": row["pooling"], "values": values}
            skipped.pop(track_id, None)

    return chosen, skipped


PREDICTION_TABLES = frozenset({"genre_predictions", "tag_predictions"})


def load_predictions(
    conn: sqlite3.Connection,
    *,
    table: str,
    model_name: str,
    model_version: str,
) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    """Return {track_id: {labels, scores}} and {track_id: skip_reason}."""
    if table not in PREDICTION_TABLES:
        raise ValueError(f"unsupported prediction table {table!r}")

    rows = conn.execute(
        f"""
        SELECT track_id, labels_json, scores_blob, scores_dtype, scores_len
        FROM {table}
        WHERE model_name = ? AND model_version = ?
        ORDER BY track_id
        """,
        (model_name, model_version),
    ).fetchall()

    predictions: dict[int, dict[str, Any]] = {}
    skipped: dict[int, str] = {}

    for row in rows:
        track_id = int(row["track_id"])
        dtype = str(row["scores_dtype"] or "")
        if dtype and dtype != "float32":
            skipped[track_id] = f"unsupported scores dtype {dtype!r}"
            continue
        try:
            labels = json.loads(row["labels_json"])
        except (TypeError, ValueError) as exc:
            skipped[track_id] = f"invalid labels_json: {exc}"
            continue
        if not isinstance(labels, list):
            skipped[track_id] = "labels_json is not a list"
            continue
        scores_len = int(row["scores_len"] or 0)
        if scores_len <= 0:
            skipped[track_id] = "scores_len is not positive"
            continue
        try:
            scores = deserialize_float32_vector(row["scores_blob"], scores_len)
        except (ValueError, struct.error) as exc:
            skipped[track_id] = f"cannot decode scores: {exc}"
            continue
        if len(labels) != len(scores):
            skipped[track_id] = (
                f"label/score length mismatch ({len(labels)} vs {len(scores)})"
            )
            continue
        predictions[track_id] = {"labels": labels, "scores": scores}

    return predictions, skipped


def load_genres(
    conn: sqlite3.Connection,
    *,
    model_name: str,
    model_version: str,
) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    """Load Discogs genre predictions (backward-compatible wrapper)."""
    return load_predictions(
        conn,
        table="genre_predictions",
        model_name=model_name,
        model_version=model_version,
    )


def load_tags(
    conn: sqlite3.Connection,
    *,
    model_name: str,
    model_version: str,
) -> tuple[dict[int, dict[str, Any]], dict[int, str]]:
    """Load MusiCNN MSD tag predictions."""
    return load_predictions(
        conn,
        table="tag_predictions",
        model_name=model_name,
        model_version=model_version,
    )


PreparedVectors = tuple[list[int], list[int], np.ndarray, np.ndarray]


def normalize_metadata(value: Any) -> str:
    """Fold case, width, and punctuation so duplicate metadata compares equal."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(re.sub(r"[^\w\s]+", " ", text).split())


def prepared_vectors(
    track_ids: Sequence[int],
    vectors: dict[int, dict[str, Any]],
) -> PreparedVectors:
    """Return (embedded ids, valid ids, normalized matrix, nonzero mask).

    As before, only vectors whose dimension matches the most common dimension
    participate in comparisons.
    """
    embedded = [track_id for track_id in track_ids if track_id in vectors]
    if len(embedded) < 2:
        return embedded, [], np.zeros((0, 0), dtype=np.float32), np.zeros(0, dtype=bool)

    dims = [len(vectors[track_id]["values"]) for track_id in embedded]
    expected = max(set(dims), key=dims.count)
    valid = [track_id for track_id, dim in zip(embedded, dims) if dim == expected]
    matrix = np.asarray([vectors[track_id]["values"] for track_id in valid], dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1)
    normalized = np.zeros_like(matrix)
    nonzero = norms > 0
    normalized[nonzero] = matrix[nonzero] / norms[nonzero, None]
    return embedded, valid, normalized, nonzero


def similarity_neighbors(
    track_ids: Sequence[int],
    vectors: dict[int, dict[str, Any]],
    *,
    neighbors: int,
    min_similarity: float | None,
    prepared: PreparedVectors | None = None,
) -> dict[int, list[tuple[int, float]]]:
    """Cosine top-N per track; only vectors sharing the most common dimension."""
    if neighbors <= 0:
        return {}

    if prepared is None:
        prepared = prepared_vectors(track_ids, vectors)
    embedded, valid, normalized, nonzero = prepared
    result: dict[int, list[tuple[int, float]]] = {track_id: [] for track_id in embedded}
    if len(valid) < 2:
        return result

    for index, track_id in enumerate(valid):
        if not nonzero[index]:
            continue

        sims = normalized @ normalized[index]
        sims[index] = -np.inf
        if min_similarity is not None:
            sims = np.where(sims >= min_similarity, sims, -np.inf)

        count = min(neighbors, len(sims))
        if count < len(sims):
            candidates = np.argpartition(-sims, count - 1)[:count]
        else:
            candidates = np.arange(len(sims))
        order = candidates[np.argsort(-sims[candidates])]
        result[track_id] = [
            (valid[int(position)], float(sims[int(position)]))
            for position in order
            if np.isfinite(sims[int(position)])
        ]

    return result


def find_duplicate_groups(
    track_ids: Sequence[int],
    vectors: dict[int, dict[str, Any]],
    tracks_by_id: dict[int, dict[str, Any]] | None,
    *,
    high_threshold: float = 0.999,
    metadata_threshold: float = 0.99,
    prepared: PreparedVectors | None = None,
) -> dict[int, list[tuple[int, float]]]:
    """Return {representative_id: [(duplicate_id, cosine), ...]}.

    Very similar embeddings are duplicates even when metadata differs
    (translations and artist aliases are common). Slightly less similar
    embeddings need matching normalized title plus album or artist. The
    lowest track id is the representative, so results are deterministic.
    """
    if prepared is None:
        prepared = prepared_vectors(track_ids, vectors)
    _embedded, valid, normalized, nonzero = prepared
    if len(valid) < 2:
        return {}

    parent = {track_id: track_id for track_id in valid}

    def find(track_id: int) -> int:
        while parent[track_id] != track_id:
            parent[track_id] = parent[parent[track_id]]
            track_id = parent[track_id]
        return track_id

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root

    def metadata_match(left: int, right: int) -> bool:
        if tracks_by_id is None:
            return False
        left_track, right_track = tracks_by_id.get(left), tracks_by_id.get(right)
        if not left_track or not right_track:
            return False
        left_title = normalize_metadata(left_track.get("title"))
        right_title = normalize_metadata(right_track.get("title"))
        if not left_title or left_title != right_title:
            return False
        left_album = normalize_metadata(
            left_track.get("album_name") or left_track.get("album")
        )
        right_album = normalize_metadata(
            right_track.get("album_name") or right_track.get("album")
        )
        left_artist = normalize_metadata(left_track.get("artist"))
        right_artist = normalize_metadata(right_track.get("artist"))
        album_match = bool(left_album and left_album == right_album)
        artist_match = bool(left_artist and left_artist == right_artist)
        return album_match or artist_match

    for index in range(len(valid) - 1):
        if not nonzero[index]:
            continue
        sims = normalized[index + 1 :] @ normalized[index]
        for offset, value in enumerate(sims):
            other = index + 1 + int(offset)
            if not nonzero[other]:
                continue
            similarity = float(value)
            if similarity >= high_threshold or (
                similarity >= metadata_threshold
                and metadata_match(valid[index], valid[other])
            ):
                union(valid[index], valid[other])

    components: dict[int, list[int]] = {}
    for track_id in valid:
        components.setdefault(find(track_id), []).append(track_id)

    positions = {track_id: position for position, track_id in enumerate(valid)}
    groups: dict[int, list[tuple[int, float]]] = {}
    for members in components.values():
        if len(members) < 2:
            continue
        members = sorted(members)
        representative = members[0]
        rep_vector = normalized[positions[representative]]
        groups[representative] = [
            (member, float(np.dot(rep_vector, normalized[positions[member]])))
            for member in members[1:]
        ]
    return dict(sorted(groups.items()))


def top_predictions(entry: dict[str, Any], limit: int) -> list[tuple[str, float]]:
    scores = np.asarray(entry["scores"], dtype=np.float32)
    labels = entry["labels"]
    order = np.argsort(-scores, kind="stable")[: min(limit, len(scores))]
    return [(str(labels[int(index)]), float(scores[int(index)])) for index in order]


def top_genres(entry: dict[str, Any], limit: int) -> list[tuple[str, float]]:
    return top_predictions(entry, limit)


def top_tags(entry: dict[str, Any], limit: int) -> list[tuple[str, float]]:
    return top_predictions(entry, limit)


def track_label(track: dict[str, Any]) -> str:
    artist = track.get("artist") or "<unknown artist>"
    title = track.get("title") or "<untitled>"
    album = track.get("album_name") or track.get("album")
    return f"{artist} — {title}" + (f" [{album}]" if album else "")


def build_report(
    tracks: Sequence[dict[str, Any]],
    vectors: dict[int, dict[str, Any]],
    genres: dict[int, dict[str, Any]],
    neighbor_map: dict[int, list[tuple[int, float]]],
    *,
    neighbor_limit: int,
    genre_limit: int,
    tags: dict[int, dict[str, Any]] | None = None,
    tag_limit: int = 0,
    duplicate_groups: dict[int, list[tuple[int, float]]] | None = None,
) -> list[dict[str, Any]]:
    by_id = {int(track["id"]): track for track in tracks}
    hidden = (
        {duplicate_id for copies in duplicate_groups.values() for duplicate_id, _ in copies}
        if duplicate_groups is not None
        else set()
    )
    report: list[dict[str, Any]] = []

    for track in tracks:
        track_id = int(track["id"])
        if track_id not in vectors or track_id in hidden:
            continue

        entry: dict[str, Any] = {
            "id": track_id,
            "navidrome_track_id": track.get("navidrome_track_id"),
            "title": track.get("title"),
            "artist": track.get("artist"),
            "album": track.get("album_name"),
            "status": track.get("status"),
            "pooling": vectors[track_id]["pooling"],
        }

        if duplicate_groups is not None:
            entry["duplicates"] = [
                {
                    "id": duplicate_id,
                    "navidrome_track_id": by_id.get(duplicate_id, {}).get("navidrome_track_id"),
                    "title": by_id.get(duplicate_id, {}).get("title"),
                    "artist": by_id.get(duplicate_id, {}).get("artist"),
                    "album": by_id.get(duplicate_id, {}).get("album_name"),
                    "similarity": round(similarity, 6),
                }
                for duplicate_id, similarity in duplicate_groups.get(track_id, [])
            ]

        if neighbor_limit > 0:
            entry["similar"] = [
                {
                    "id": neighbor_id,
                    "title": by_id.get(neighbor_id, {}).get("title"),
                    "artist": by_id.get(neighbor_id, {}).get("artist"),
                    "album": by_id.get(neighbor_id, {}).get("album_name"),
                    "similarity": round(similarity, 6),
                }
                for neighbor_id, similarity in neighbor_map.get(track_id, [])
            ]

        if genre_limit > 0:
            entry["genres"] = (
                [
                    {"label": label, "score": round(score, 6)}
                    for label, score in top_genres(genres[track_id], genre_limit)
                ]
                if track_id in genres
                else []
            )

        if tag_limit > 0:
            entry["tags"] = (
                [
                    {"label": label, "score": round(score, 6)}
                    for label, score in top_tags(tags[track_id], tag_limit)
                ]
                if tags and track_id in tags
                else []
            )

        report.append(entry)

    return report


def print_text(
    report: Sequence[dict[str, Any]],
    *,
    db_path: Path,
    embedding_label: str,
    genre_label: str,
    track_count: int,
    embedding_count: int,
    genre_count: int,
    embedding_skips: dict[int, str],
    show_missing: bool,
    tag_label: str | None = None,
    tag_count: int = 0,
    dedupe_summary: dict[str, Any] | None = None,
) -> None:
    print(f"Database: {db_path}")
    print(f"Embeddings: {embedding_count}/{track_count} track(s) [{embedding_label}]")
    print(f"Genres: {genre_count}/{track_count} track(s) [{genre_label}]")
    if tag_label is not None:
        print(f"Tags: {tag_count}/{track_count} track(s) [{tag_label}]")
    if dedupe_summary is not None:
        print(
            f"Deduplication: on [{dedupe_summary['model']}] | "
            f"{dedupe_summary['groups']} group(s) | "
            f"{dedupe_summary['duplicate_tracks']} duplicate row(s) hidden"
        )
    if embedding_skips:
        print(f"Skipped pooled embeddings: {len(embedding_skips)}")
        if show_missing:
            for track_id, reason in sorted(embedding_skips.items()):
                print(f"  - track {track_id}: {reason}")
    if not report:
        print("\nNo tracks with a usable pooled embedding.")
        return

    print(f"Reporting {len(report)} track(s)\n")
    for index, track in enumerate(report, start=1):
        print(f"{index}/{len(report)}  {track_label(track)}")
        details = [f"status: {track.get('status')}", f"pooling: {track.get('pooling')}"]
        if track.get("navidrome_track_id"):
            details.insert(0, f"navidrome: {track['navidrome_track_id']}")
        print(f"      {' | '.join(details)}")

        if track.get("duplicates"):
            print("      Duplicate copies:")
            for duplicate in track["duplicates"]:
                print(
                    f"        {duplicate['similarity']:.4f}  "
                    f"{track_label(duplicate)}"
                )

        if "similar" in track:
            print("      Similar tracks:")
            for rank, neighbor in enumerate(track["similar"], start=1):
                print(
                    f"        {rank:>2}. {neighbor['similarity']:.4f}  "
                    f"{track_label(neighbor)}"
                )
            if not track["similar"]:
                print("        (none)")

        if "genres" in track:
            print("      Genres:")
            for rank, genre in enumerate(track["genres"], start=1):
                print(f"        {rank:>2}. {genre['label']:<28} {genre['score']:.4f}")
            if not track["genres"]:
                print("        (none)")

        if "tags" in track:
            print("      Tags:")
            for rank, tag in enumerate(track["tags"], start=1):
                print(f"        {rank:>2}. {tag['label']:<28} {tag['score']:.4f}")
            if not track["tags"]:
                print("        (none)")
        print()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    load_env()

    db_path = project_path(
        args.db or os.getenv("SONGANALYSER_DB_PATH", "temp/songanalyser.db")
    )
    if not db_path.is_file():
        print(f"Database not found: {db_path}", file=sys.stderr)
        return 2

    embedding_model = args.embedding_model or os.getenv(
        "SONGANALYSER_EMBED_MODEL_NAME", "discogs-effnet-bs64"
    )
    embedding_version = str(
        args.embedding_version
        if args.embedding_version is not None
        else os.getenv("SONGANALYSER_EMBED_MODEL_VERSION", "1")
    )
    genre_model = args.genre_model or os.getenv(
        "SONGANALYSER_GENRE_MODEL_NAME", "genre-discogs400-discogs-effnet"
    )
    genre_version = str(
        args.genre_version
        if args.genre_version is not None
        else os.getenv("SONGANALYSER_GENRE_MODEL_VERSION", "1")
    )
    tag_model = args.tag_model or os.getenv(
        "SONGANALYSER_MUSICNN_MODEL_NAME", "msd-musicnn"
    )
    tag_version = str(
        args.tag_version
        if args.tag_version is not None
        else os.getenv("SONGANALYSER_MUSICNN_MODEL_VERSION", "1")
    )
    # Environment values supply identities, but only an explicit tag flag turns
    # tag reporting on, so existing reports stay byte-for-byte unchanged.
    tag_requested = any(
        value is not None for value in (args.tag_model, args.tag_version, args.tags)
    )
    tag_limit = (
        max(0, args.tags) if args.tags is not None else (10 if tag_requested else 0)
    )

    neighbors = max(0, args.neighbors)
    genre_limit = max(0, args.genres)

    for label, threshold in (
        ("--dedupe-threshold", args.dedupe_threshold),
        ("--dedupe-metadata-threshold", args.dedupe_metadata_threshold),
    ):
        if not -1.0 <= threshold <= 1.0:
            print(f"{label} must be between -1 and 1", file=sys.stderr)
            return 2

    musicnn_model = os.getenv("SONGANALYSER_MUSICNN_MODEL_NAME", "msd-musicnn")
    dedupe_enabled = (
        args.dedupe if args.dedupe is not None else embedding_model == musicnn_model
    )

    tags: dict[int, dict[str, Any]] = {}
    tag_skips: dict[int, str] = {}

    conn = connect_readonly(db_path)
    try:
        tracks = load_tracks(conn)
        vectors, embedding_skips = load_embeddings(
            conn,
            model_name=embedding_model,
            model_version=embedding_version,
            preferred=args.pooling,
        )
        genres, _genre_skips = load_genres(
            conn, model_name=genre_model, model_version=genre_version
        )
        if tag_limit > 0:
            tags, tag_skips = load_tags(
                conn, model_name=tag_model, model_version=tag_version
            )
    except sqlite3.DatabaseError as exc:
        print(f"Unable to read {db_path}: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()

    track_ids = [int(track["id"]) for track in tracks]
    prepared = prepared_vectors(track_ids, vectors)
    duplicate_groups: dict[int, list[tuple[int, float]]] = {}
    if dedupe_enabled:
        duplicate_groups = find_duplicate_groups(
            track_ids,
            vectors,
            {int(track["id"]): track for track in tracks},
            high_threshold=args.dedupe_threshold,
            metadata_threshold=args.dedupe_metadata_threshold,
            prepared=prepared,
        )

    hidden = {
        duplicate_id
        for copies in duplicate_groups.values()
        for duplicate_id, _ in copies
    }
    candidate_prepared = prepared
    if hidden:
        embedded_ids, valid_ids, normalized, nonzero = prepared
        keep = [index for index, track_id in enumerate(valid_ids) if track_id not in hidden]
        candidate_prepared = (
            [track_id for track_id in embedded_ids if track_id not in hidden],
            [valid_ids[index] for index in keep],
            normalized[keep],
            nonzero[keep],
        )

    neighbor_map = similarity_neighbors(
        candidate_prepared[0],
        vectors,
        neighbors=neighbors,
        min_similarity=args.min_similarity,
        prepared=candidate_prepared,
    )
    report = build_report(
        tracks,
        vectors,
        genres,
        neighbor_map,
        neighbor_limit=neighbors,
        genre_limit=genre_limit,
        tags=tags,
        tag_limit=tag_limit,
        duplicate_groups=duplicate_groups if dedupe_enabled else None,
    )
    if args.limit > 0:
        report = report[: args.limit]

    dedupe_summary: dict[str, Any] | None = None
    if dedupe_enabled:
        dedupe_summary = {
            "enabled": True,
            "model": embedding_model,
            "audio_threshold": args.dedupe_threshold,
            "metadata_threshold": args.dedupe_metadata_threshold,
            "groups": len(duplicate_groups),
            "duplicate_tracks": sum(len(copies) for copies in duplicate_groups.values()),
            "reported_tracks": len(report),
        }

    embedding_label = f"{embedding_model} v{embedding_version} (pooled={args.pooling})"
    genre_label = f"{genre_model} v{genre_version}"
    tag_label = f"{tag_model} v{tag_version}" if tag_limit > 0 else None

    if args.as_json:
        payload: dict[str, Any] = {
            "database": str(db_path),
            "embedding": {
                "model": embedding_model,
                "version": embedding_version,
                "pooling": args.pooling,
                "tracks": len(vectors),
            },
            "genre": {
                "model": genre_model,
                "version": genre_version,
                "tracks": len(genres),
            },
            "total_tracks": len(tracks),
            "skipped_embeddings": [
                {"track_id": track_id, "reason": reason}
                for track_id, reason in sorted(embedding_skips.items())
            ],
            "tracks": report,
        }
        if dedupe_summary is not None:
            payload["deduplication"] = dedupe_summary
        if tag_limit > 0:
            payload["tag"] = {
                "model": tag_model,
                "version": tag_version,
                "tracks": len(tags),
            }
            payload["skipped_tags"] = [
                {"track_id": track_id, "reason": reason}
                for track_id, reason in sorted(tag_skips.items())
            ]
        print(json.dumps(payload, indent=2))
        return 0

    print_text(
        report,
        db_path=db_path,
        embedding_label=embedding_label,
        genre_label=genre_label,
        track_count=len(tracks),
        embedding_count=len(vectors),
        genre_count=len(genres),
        embedding_skips=embedding_skips,
        show_missing=args.show_missing,
        tag_label=tag_label,
        tag_count=len(tags),
        dedupe_summary=dedupe_summary,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
