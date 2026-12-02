from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

EMBEDDING_DIM = 1280
GENRE_CLASSES = 400
MUSICNN_EMBEDDING_DIM = 200
MUSICNN_TAG_CLASSES = 50


def _set_thread_limits(threads: int) -> None:
    value = str(max(1, threads))
    os.environ.setdefault("OMP_NUM_THREADS", value)
    os.environ.setdefault("MKL_NUM_THREADS", value)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", value)
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", value)
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", value)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _result_payload(success: bool, **kwargs: Any) -> dict[str, Any]:
    payload = {"success": success}
    payload.update(kwargs)
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _validate_musicnn_matrix(array: Any, expected_dim: int, label: str, np: Any) -> None:
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] != expected_dim:
        raise RuntimeError(f"Unexpected {label} shape: {array.shape}, expected (N, {expected_dim})")
    if not np.isfinite(array).all():
        raise RuntimeError(f"{label.capitalize()} contains non-finite values")


def _run_effnet(args: argparse.Namespace, np: Any, audio: Any) -> dict[str, Any]:
    if args.enable_genre and not (args.genre_model and args.genre_output):
        raise RuntimeError("Genre inference requires --genre-model and --genre-output")

    from essentia.standard import TensorflowPredict2D, TensorflowPredictEffnetDiscogs

    effnet = TensorflowPredictEffnetDiscogs(
        graphFilename=args.effnet_model,
        input=args.effnet_input,
        output=args.effnet_output,
        patchHopSize=62,
        batchSize=64,
        lastPatchMode="discard",
        lastBatchMode="same",
    )

    emb = np.asarray(effnet(audio), dtype=np.float32)
    if emb.ndim != 2 or emb.shape[1] != EMBEDDING_DIM:
        raise RuntimeError(f"Unexpected embedding shape: {emb.shape}, expected (N, {EMBEDDING_DIM})")
    if not np.isfinite(emb).all():
        raise RuntimeError("Embedding output contains non-finite values")

    emb_path = Path(args.embedding_output)
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)

    genre_shape: tuple[int, ...] | None = None
    if args.enable_genre:
        classifier = TensorflowPredict2D(
            graphFilename=args.genre_model,
            input=args.genre_input,
            output=args.genre_output_node,
        )
        preds = np.asarray(classifier(emb), dtype=np.float32)
        if preds.ndim != 2 or preds.shape[1] != GENRE_CLASSES:
            raise RuntimeError(
                f"Unexpected genre prediction shape: {preds.shape}, expected (N, {GENRE_CLASSES})"
            )
        if not np.isfinite(preds).all():
            raise RuntimeError("Genre prediction output contains non-finite values")

        preds_path = Path(args.genre_output)
        preds_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(preds_path, preds)
        genre_shape = tuple(int(v) for v in preds.shape)

    return _result_payload(
        True,
        model_family="effnet",
        embedding_path=str(emb_path),
        embedding_shape=[int(v) for v in emb.shape],
        embedding_dtype=str(emb.dtype),
        genre_enabled=bool(args.enable_genre),
        genre_path=str(args.genre_output) if args.enable_genre else None,
        genre_shape=list(genre_shape) if genre_shape is not None else None,
    )


def _run_musicnn(args: argparse.Namespace, np: Any, audio: Any) -> dict[str, Any]:
    from essentia.standard import TensorflowPredictMusiCNN

    embedding_model = TensorflowPredictMusiCNN(
        graphFilename=args.musicnn_model,
        output=args.musicnn_embedding_node,
    )
    emb = np.asarray(embedding_model(audio), dtype=np.float32)
    _validate_musicnn_matrix(emb, MUSICNN_EMBEDDING_DIM, "embedding", np)

    emb_path = Path(args.embedding_output)
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)

    tag_shape: tuple[int, ...] | None = None
    tag_path = Path(args.tag_output) if args.enable_tags else None
    if args.enable_tags:
        assert tag_path is not None
        tag_model = TensorflowPredictMusiCNN(
            graphFilename=args.musicnn_model,
            output=args.musicnn_tag_node,
        )
        tags = np.asarray(tag_model(audio), dtype=np.float32)
        _validate_musicnn_matrix(tags, MUSICNN_TAG_CLASSES, "tag prediction", np)
        if tags.shape[0] != emb.shape[0]:
            raise RuntimeError(
                f"Tag rows ({tags.shape[0]}) do not match embedding rows ({emb.shape[0]})"
            )
        tag_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(tag_path, tags)
        tag_shape = tuple(int(v) for v in tags.shape)

    return _result_payload(
        True,
        model_family="musicnn",
        embedding_path=str(emb_path),
        embedding_shape=[int(v) for v in emb.shape],
        embedding_dtype=str(emb.dtype),
        tags_enabled=bool(args.enable_tags),
        tag_path=str(tag_path) if tag_path is not None else None,
        tag_shape=list(tag_shape) if tag_shape is not None else None,
    )


def _run(args: argparse.Namespace) -> dict[str, Any]:
    _set_thread_limits(args.threads)

    audio_path = Path(args.audio_path)
    if not audio_path.is_file() or audio_path.stat().st_size <= 0:
        raise RuntimeError(f"Audio file is missing or empty: {audio_path}")

    import numpy as np
    import essentia
    from essentia.standard import MonoLoader

    essentia.log.warningActive = False
    essentia.log.infoActive = False

    audio = MonoLoader(
        filename=args.audio_path,
        sampleRate=args.target_sr,
        resampleQuality=4,
    )()

    if args.max_seconds > 0:
        audio = audio[: args.target_sr * args.max_seconds]

    if audio.size == 0:
        raise RuntimeError("Audio is empty after loading/preprocessing.")

    if args.model_family == "musicnn":
        return _run_musicnn(args, np, audio)
    return _run_effnet(args, np, audio)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Essentia inference in isolated subprocess")
    parser.add_argument("--model-family", choices=("effnet", "musicnn"), default="effnet")
    parser.add_argument("--audio-path", required=True)
    parser.add_argument("--effnet-model")
    parser.add_argument("--genre-model")
    parser.add_argument("--musicnn-model")
    parser.add_argument("--embedding-output", required=True)
    parser.add_argument("--genre-output")
    parser.add_argument("--tag-output")
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--target-sr", type=int, default=16000)
    parser.add_argument("--max-seconds", type=int, default=0)
    parser.add_argument("--enable-genre", action="store_true")
    parser.add_argument("--enable-tags", action="store_true")

    parser.add_argument("--effnet-input", default="serving_default_melspectrogram")
    parser.add_argument("--effnet-output", default="PartitionedCall:1")
    parser.add_argument("--genre-input", default="serving_default_model_Placeholder")
    parser.add_argument("--genre-output-node", default="PartitionedCall:0")
    parser.add_argument("--musicnn-embedding-node", default="model/dense/BiasAdd")
    parser.add_argument("--musicnn-tag-node", default="model/Sigmoid")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.model_family == "effnet" and not args.effnet_model:
        parser.error("--effnet-model is required for --model-family effnet")
    if args.model_family == "musicnn":
        if not args.musicnn_model:
            parser.error("--musicnn-model is required for --model-family musicnn")
        if args.enable_tags and not args.tag_output:
            parser.error("--enable-tags requires --tag-output")
    if args.enable_genre and not (args.genre_model and args.genre_output):
        parser.error("--enable-genre requires --genre-model and --genre-output")

    result_path = Path(args.result_json)

    try:
        payload = _run(args)
        _write_json(result_path, payload)
        print(json.dumps(payload))
        return 0
    except Exception as exc:  # pragma: no cover - fail path by design
        payload = _result_payload(
            False,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        _write_json(result_path, payload)
        print(json.dumps(payload))
        return 1


if __name__ == "__main__":
    sys.exit(main())
