from __future__ import annotations

import unittest

from migration.coverart.source import (
    CoverArtSourceError,
    TargetTrack,
    load_target_tracks,
    select_target_tracks,
)


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.closed = False

    def execute(self, sql, params=None):
        self.sql = sql

    def fetchall(self):
        return self.rows

    def close(self):
        self.closed = True


class FakeConnection:
    def __init__(self, rows=None, error: Exception | None = None):
        self.rows = rows or []
        self.error = error

    def cursor(self):
        if self.error is not None:
            raise self.error
        return FakeCursor(self.rows)


class SourceTests(unittest.TestCase):
    def test_loads_and_normalizes_tracks(self) -> None:
        connection = FakeConnection([(2, "ABC"), (1, "def"), (3, None)])

        tracks = load_target_tracks(connection)

        self.assertEqual(
            tracks,
            [
                TargetTrack(2, "abc"),
                TargetTrack(1, "def"),
            ],
        )

    def test_read_errors_are_wrapped(self) -> None:
        with self.assertRaises(CoverArtSourceError):
            load_target_tracks(FakeConnection(error=RuntimeError("nope")))

    def test_select_filters_requested_ids(self) -> None:
        tracks = [
            TargetTrack(1, "a"),
            TargetTrack(2, "b"),
            TargetTrack(3, "c"),
        ]

        selected, requested, missing = select_target_tracks(tracks, [3, 9, 3])

        self.assertEqual([track.track_id for track in selected], [3])
        self.assertEqual(requested, 2)
        self.assertEqual(missing, 1)

    def test_select_without_filter_returns_all(self) -> None:
        tracks = [TargetTrack(1, "a")]

        selected, requested, missing = select_target_tracks(tracks, None)

        self.assertEqual(selected, tracks)
        self.assertEqual((requested, missing), (0, 0))


if __name__ == "__main__":
    unittest.main()
