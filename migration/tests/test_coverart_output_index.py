from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from migration.coverart.output_index import (
    OutputIndexError,
    build_output_index,
)


def write_output(path: Path, document) -> None:
    path.write_text(json.dumps(document), encoding="utf-8")


class OutputIndexTests(unittest.TestCase):
    def test_indexes_recordings_from_stored_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "poc.json"
            write_output(
                path,
                {
                    "tracks": [
                        {
                            "status": "success",
                            "musicbrainz": {
                                "recordings": [
                                    {
                                        "mbid": "REC-1",
                                        "raw_response": {
                                            "id": "REC-1",
                                            "releases": [
                                                {"id": "REL-1", "title": "Album"},
                                                {"id": "REL-2", "title": "Other"},
                                            ],
                                        },
                                    }
                                ]
                            },
                        },
                        {
                            "status": "no_match",
                            "musicbrainz": {"recordings": []},
                        },
                    ]
                },
            )

            index = build_output_index(tmp)

        self.assertEqual(index.files_scanned, 1)
        self.assertEqual(index.files_failed, 0)
        self.assertEqual(index.recordings_indexed, 1)
        self.assertEqual(
            [item.release_mbid for item in index.releases_for("rec-1")],
            ["rel-1", "rel-2"],
        )
        self.assertEqual(index.releases_for("missing"), ())

    def test_malformed_files_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "broken.json").write_text("{not json", encoding="utf-8")
            write_output(
                Path(tmp) / "valid.json",
                {
                    "tracks": [
                        {
                            "musicbrainz": {
                                "recordings": [
                                    {
                                        "mbid": "rec",
                                        "raw_response": {
                                            "releases": [
                                                {"id": "rel", "title": "Album"}
                                            ]
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

            index = build_output_index(tmp)

        self.assertEqual(index.files_scanned, 2)
        self.assertEqual(index.files_failed, 1)
        self.assertEqual(index.recordings_indexed, 1)

    def test_duplicate_releases_are_collapsed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_output(
                Path(tmp) / "poc.json",
                {
                    "tracks": [
                        {
                            "musicbrainz": {
                                "recordings": [
                                    {
                                        "mbid": "rec",
                                        "raw_response": {
                                            "releases": [
                                                {"id": "rel", "title": "Album"},
                                                {"id": "REL", "title": "Album"},
                                            ]
                                        },
                                    }
                                ]
                            }
                        }
                    ]
                },
            )

            index = build_output_index(tmp)

        self.assertEqual(
            [item.release_mbid for item in index.releases_for("rec")], ["rel"]
        )

    def test_missing_directory_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            index = build_output_index(Path(tmp) / "absent")

        self.assertEqual(index.files_scanned, 0)
        self.assertEqual(index.releases_by_recording, {})

    def test_file_path_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file_path = Path(tmp) / "not-a-dir"
            file_path.write_text("{}", encoding="utf-8")
            with self.assertRaises(OutputIndexError):
                build_output_index(file_path)


if __name__ == "__main__":
    unittest.main()
