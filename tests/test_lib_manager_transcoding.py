from __future__ import annotations

import io
import os
import tempfile
import unittest
import wave
from pathlib import Path
from typing import Iterator
from unittest.mock import patch

from lib_manager import NavidromeClient, NavidromeDownloadError


class _MockResponse:
    def __init__(self, *, headers: dict[str, str], chunks: list[bytes] | None = None, content: bytes = b"") -> None:
        self.headers = headers
        self._chunks = chunks if chunks is not None else [content]
        self._content = content
        self.status_code = 200
        self.closed = False

    @property
    def content(self) -> bytes:
        return self._content

    def iter_content(self, chunk_size: int = 8192) -> Iterator[bytes]:
        for chunk in self._chunks:
            if chunk:
                yield chunk

    def close(self) -> None:
        self.closed = True


class _FailingResponse(_MockResponse):
    def iter_content(self, chunk_size: int = 8192) -> Iterator[bytes]:
        yield b"partial"
        raise RuntimeError("stream interrupted")


class NavidromeDownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        os.environ["NAVIDROME_URL"] = "http://example.test"
        os.environ["NAVIDROME_USERNAME"] = "user"
        os.environ["NAVIDROME_PASSWORD"] = "pass"

        self.tmpdir = tempfile.TemporaryDirectory()
        self.client = NavidromeClient()
        self.client.temp_dir = Path(self.tmpdir.name)

        self.track = {
            "id": "track-1",
            "title": "Song One",
            "suffix": "mp3",
            "path": "Artist/Album/Song One.mp3",
        }

    def tearDown(self) -> None:
        self.client.close()
        self.tmpdir.cleanup()

    @staticmethod
    def _make_wav_bytes(sample_rate: int = 16000, channels: int = 1, seconds: float = 0.1) -> bytes:
        frames = int(sample_rate * seconds)
        frame_width = 2
        silence = (b"\x00" * frame_width * channels) * frames
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(channels)
            wav_file.setsampwidth(frame_width)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(silence)
        return buffer.getvalue()

    def test_download_original_format(self) -> None:
        audio = b"fake-mp3-data"
        response = _MockResponse(
            headers={
                "Content-Type": "audio/mpeg",
                "Content-Length": str(len(audio)),
            },
            chunks=[audio],
        )

        with patch.object(self.client, "_request", return_value=response) as request_mock:
            file_path = self.client.download_track(self.track, temp_dir=self.tmpdir.name)

        request_mock.assert_called_once()
        self.assertTrue(file_path.endswith(".mp3"))
        self.assertTrue(Path(file_path).exists())
        self.assertGreater(Path(file_path).stat().st_size, 0)

    def test_download_wav_transcoded_format(self) -> None:
        wav_bytes = self._make_wav_bytes(sample_rate=22050, channels=2)
        response = _MockResponse(
            headers={
                "Content-Type": "audio/wav",
                "Content-Length": str(len(wav_bytes)),
            },
            chunks=[wav_bytes],
        )

        with patch.object(self.client, "_request", return_value=response) as request_mock:
            file_path = self.client.download_track(
                self.track,
                temp_dir=self.tmpdir.name,
                format="wav",
                max_bitrate=128,
            )

        _, kwargs = request_mock.call_args
        self.assertEqual(kwargs["params"]["format"], "wav")
        self.assertEqual(kwargs["params"]["maxBitRate"], 128)
        self.assertTrue(file_path.endswith(".wav"))

        info = self.client.inspect_audio_file(file_path)
        self.assertTrue(info.get("valid"))
        self.assertEqual(info.get("channels"), 2)
        self.assertEqual(info.get("sample_rate"), 22050)

    def test_server_ignoring_wav_request_returns_delivered_format(self) -> None:
        ogg_bytes = b"OggS\x00\x02fake-opus-payload"
        response = _MockResponse(
            headers={
                "Content-Type": "audio/ogg",
                "Content-Length": str(len(ogg_bytes)),
            },
            chunks=[ogg_bytes],
        )

        with patch.object(self.client, "_request", return_value=response):
            file_path = self.client.download_track(
                self.track, temp_dir=self.tmpdir.name, format="wav"
            )

        self.assertTrue(file_path.endswith(".ogg"))
        self.assertEqual(Path(file_path).read_bytes(), ogg_bytes)

    def test_unsupported_format_returns_xml_error(self) -> None:
        xml_error = (
            b'<?xml version="1.0" encoding="UTF-8"?>'
            b'<subsonic-response status="failed" version="1.16.1">'
            b'<error code="0" message="unsupported transcode format"/>'
            b"</subsonic-response>"
        )
        response = _MockResponse(
            headers={"Content-Type": "text/xml"},
            content=xml_error,
            chunks=[xml_error],
        )

        with patch.object(self.client, "_request", return_value=response):
            with self.assertRaises(NavidromeDownloadError):
                self.client.download_track(self.track, temp_dir=self.tmpdir.name, format="wav")

    def test_interrupted_download_cleans_temp_file(self) -> None:
        response = _FailingResponse(
            headers={
                "Content-Type": "audio/mpeg",
                "Content-Length": "999",
            },
            chunks=[],
        )

        with patch.object(self.client, "_request", return_value=response):
            with self.assertRaises(NavidromeDownloadError):
                self.client.download_track(self.track, temp_dir=self.tmpdir.name)

        leftovers = list(Path(self.tmpdir.name).glob("*.download"))
        self.assertEqual(leftovers, [])

    def test_invalid_wav_is_rejected(self) -> None:
        invalid_wav = b"not-a-wav"
        response = _MockResponse(
            headers={
                "Content-Type": "audio/wav",
                "Content-Length": str(len(invalid_wav)),
            },
            chunks=[invalid_wav],
        )

        with patch.object(self.client, "_request", return_value=response):
            with self.assertRaises(NavidromeDownloadError):
                self.client.download_track(self.track, temp_dir=self.tmpdir.name, format="wav")

        self.assertEqual(list(Path(self.tmpdir.name).glob("*.wav")), [])
        self.assertEqual(list(Path(self.tmpdir.name).glob("*.download")), [])

    def test_cleanup_temp_file_behavior(self) -> None:
        inside = Path(self.client.temp_dir) / "inside.tmp"
        inside.write_bytes(b"ok")
        outside = Path(self.tmpdir.name).parent / "outside.tmp"
        outside.write_bytes(b"no")

        self.assertTrue(self.client.cleanup_temp_file(inside))
        self.assertFalse(self.client.cleanup_temp_file(outside))

        if outside.exists():
            outside.unlink()


if __name__ == "__main__":
    unittest.main()
