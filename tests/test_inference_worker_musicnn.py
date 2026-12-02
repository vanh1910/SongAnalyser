from __future__ import annotations

import argparse
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import inference_worker


class _FakeLog:
    warningActive = True
    infoActive = True


def _fake_modules(embedding: np.ndarray, tags: np.ndarray) -> dict[str, types.ModuleType]:
    class FakeMonoLoader:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

        def __call__(self) -> np.ndarray:
            return np.zeros(1600, dtype=np.float32)

    class FakeMusiCNN:
        def __init__(self, *, graphFilename: str, output: str) -> None:
            self.graph_filename = graphFilename
            self.output = output

        def __call__(self, audio: np.ndarray) -> np.ndarray:
            if self.output == "model/dense/BiasAdd":
                return embedding
            if self.output == "model/Sigmoid":
                return tags
            raise AssertionError(f"unexpected output node: {self.output}")

    essentia = types.ModuleType("essentia")
    essentia.log = _FakeLog()  # type: ignore[attr-defined]
    standard = types.ModuleType("essentia.standard")
    standard.MonoLoader = FakeMonoLoader  # type: ignore[attr-defined]
    standard.TensorflowPredictMusiCNN = FakeMusiCNN  # type: ignore[attr-defined]
    essentia.standard = standard  # type: ignore[attr-defined]
    return {"essentia": essentia, "essentia.standard": standard}


def _args(root: Path, **overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "model_family": "musicnn",
        "threads": 1,
        "audio_path": str(root / "audio.wav"),
        "target_sr": 16000,
        "max_seconds": 0,
        "musicnn_model": "msd-musicnn-1.pb",
        "embedding_output": str(root / "embedding.npy"),
        "tag_output": str(root / "tag.npy"),
        "enable_tags": True,
        "musicnn_embedding_node": "model/dense/BiasAdd",
        "musicnn_tag_node": "model/Sigmoid",
    }
    values.update(overrides)
    return argparse.Namespace(**values)


class MusicNNWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp_dir.name)
        (self.root / "audio.wav").write_bytes(b"fake-wav")

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_parser_defaults_for_musicnn(self) -> None:
        args = inference_worker.build_parser().parse_args(
            [
                "--model-family",
                "musicnn",
                "--audio-path",
                "audio.wav",
                "--musicnn-model",
                "msd-musicnn-1.pb",
                "--embedding-output",
                "embedding.npy",
                "--result-json",
                "result.json",
                "--enable-tags",
                "--tag-output",
                "tag.npy",
            ]
        )
        self.assertEqual(args.musicnn_embedding_node, "model/dense/BiasAdd")
        self.assertEqual(args.musicnn_tag_node, "model/Sigmoid")
        self.assertTrue(args.enable_tags)

    def test_musicnn_run_writes_embeddings_and_tags(self) -> None:
        embedding = np.ones((3, 200), dtype=np.float32)
        tags = np.full((3, 50), 0.25, dtype=np.float32)

        with patch.dict(sys.modules, _fake_modules(embedding, tags)):
            payload = inference_worker._run(_args(self.root))

        self.assertTrue(payload["success"])
        self.assertEqual(payload["model_family"], "musicnn")
        self.assertEqual(payload["embedding_shape"], [3, 200])
        self.assertEqual(payload["tag_shape"], [3, 50])
        self.assertEqual(np.load(self.root / "embedding.npy").shape, (3, 200))
        self.assertEqual(np.load(self.root / "tag.npy").shape, (3, 50))

    def test_musicnn_run_rejects_wrong_embedding_shape(self) -> None:
        embedding = np.ones((3, 199), dtype=np.float32)
        tags = np.full((3, 50), 0.25, dtype=np.float32)

        with patch.dict(sys.modules, _fake_modules(embedding, tags)):
            with self.assertRaises(RuntimeError) as ctx:
                inference_worker._run(_args(self.root))

        self.assertIn("Unexpected embedding shape", str(ctx.exception))

    def test_musicnn_run_rejects_tag_row_mismatch(self) -> None:
        embedding = np.ones((3, 200), dtype=np.float32)
        tags = np.full((2, 50), 0.25, dtype=np.float32)

        with patch.dict(sys.modules, _fake_modules(embedding, tags)):
            with self.assertRaises(RuntimeError) as ctx:
                inference_worker._run(_args(self.root))

        self.assertIn("Tag rows (2) do not match embedding rows (3)", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
