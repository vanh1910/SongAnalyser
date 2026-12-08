from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from migration.config import normalize_acoustid_meta
from migration.metadata_provider import (
    APIConfigError,
    APIResponseError,
    AcoustIDClient,
    MusicBrainzClient,
    distinct_recording_mbids,
    simplify_url_relations,
)


class FakeLimiter:
    def __init__(self) -> None:
        self.calls = 0

    def wait(self) -> None:
        self.calls += 1


def fake_response(
    payload,
    *,
    status_code: int = 200,
    headers: dict | None = None,
    text: str = "",
):
    return SimpleNamespace(
        status_code=status_code,
        headers=headers or {},
        json=lambda: payload,
        text=text,
    )


ACOUSTID_PAYLOAD = {
    "status": "ok",
    "results": [
        {
            "id": "acoustid-1",
            "score": 0.95,
            "recordings": [
                {
                    "id": "recording-1",
                    "title": "Song One",
                    "artists": [{"id": "artist-1", "name": "Artist One"}],
                }
            ],
        },
        {
            "id": "acoustid-2",
            "score": 0.71,
            "recordings": [
                {
                    "id": "recording-2",
                    "title": "Song Two",
                    "artists": [{"id": "artist-2", "name": "Artist Two"}],
                },
                {"id": "recording-1"},
            ],
        },
    ],
}


RECORDING_1 = {
    "id": "recording-1",
    "title": "Song One",
    "length": 200000,
    "artist-credit": [
        {
            "name": "Artist One",
            "joinphrase": "",
            "artist": {"id": "artist-1", "name": "Artist One", "sort-name": "One, Artist"},
        }
    ],
    "releases": [
        {
            "id": "release-1",
            "title": "Album One",
            "date": "2020-01-02",
            "country": "US",
            "status": "Official",
            "release-group": {"id": "rg-1"},
        }
    ],
    "release-groups": [
        {
            "id": "rg-1",
            "title": "Album One",
            "first-release-date": "2020-01-02",
            "primary-type": "Album",
            "secondary-types": [],
        }
    ],
    "media": [
        {
            "position": 1,
            "format": "CD",
            "track-count": 1,
            "tracks": [
                {
                    "id": "track-1",
                    "number": "1",
                    "position": 1,
                    "title": "Song One",
                    "length": 200000,
                }
            ],
        }
    ],
    "genres": [{"count": 2, "genre": {"id": "genre-1", "name": "rock"}}],
    "tags": [{"count": 1, "tag": {"name": "energetic"}}],
    "relations": [
        {
            "type": "URL",
            "target-type": "url",
            "target": "url-1",
            "url": {"id": "url-1", "resource": "https://example.com/song-one"},
        }
    ],
    "isrcs": ["USAAA2000001"],
}

RECORDING_2 = {
    "id": "recording-2",
    "title": "Song Two",
    "artist-credit": [
        {"name": "Artist Two", "artist": {"id": "artist-2", "name": "Artist Two"}}
    ],
    "releases": [],
}

ARTIST_1 = {
    "id": "artist-1",
    "name": "Artist One",
    "aliases": [{"name": "A. One"}, {"name": "Artist One Official"}],
}

ARTIST_2 = {
    "id": "artist-2",
    "name": "Artist Two",
    "aliases": [],
}


class AcoustIDClientTests(unittest.TestCase):
    def test_lookup_preserves_all_matches_and_scores(self) -> None:
        session = Mock()
        session.get.return_value = fake_response(ACOUSTID_PAYLOAD)
        limiter = FakeLimiter()
        client = AcoustIDClient("test-key", session=session, limiter=limiter, sleep=Mock())

        result = client.lookup("AQABxyz", 123)

        self.assertEqual(result.status, "ok")
        self.assertEqual(len(result.matches), 3)
        self.assertEqual([match.score for match in result.matches], [0.95, 0.71, 0.71])
        self.assertEqual(
            [match.recording_mbid for match in result.matches],
            ["recording-1", "recording-2", "recording-1"],
        )
        self.assertIs(result.raw_response, ACOUSTID_PAYLOAD)
        self.assertEqual(distinct_recording_mbids(result.matches), ["recording-1", "recording-2"])
        self.assertEqual(limiter.calls, 1)

        kwargs = session.get.call_args.kwargs
        self.assertEqual(kwargs["headers"]["Acoustid-App-Key"], "test-key")
        self.assertEqual(kwargs["params"]["meta"], "recordings releases releasegroups isrcs")

    def test_missing_api_key_is_configuration_error(self) -> None:
        with self.assertRaises(APIConfigError):
            AcoustIDClient("")

    def test_plus_separated_meta_is_normalized_to_spaces(self) -> None:
        session = Mock()
        session.get.return_value = fake_response(ACOUSTID_PAYLOAD)
        client = AcoustIDClient(
            "test-key",
            meta="recordings+releases+releasegroups+isrcs",
            session=session,
            limiter=FakeLimiter(),
            sleep=Mock(),
        )

        result = client.lookup("AQABxyz", 123)

        self.assertEqual(client.meta, "recordings releases releasegroups isrcs")
        self.assertEqual(normalize_acoustid_meta(client.meta), client.meta)
        self.assertEqual(
            session.get.call_args.kwargs["params"]["meta"],
            "recordings releases releasegroups isrcs",
        )
        self.assertEqual(result.request["meta"], "recordings releases releasegroups isrcs")

    def test_http_400_invalid_api_key_body_is_configuration_error(self) -> None:
        session = Mock()
        session.get.return_value = fake_response(
            {"status": "error", "error": {"code": 4, "message": "invalid API key"}},
            status_code=400,
        )
        client = AcoustIDClient(
            "bad-key",
            session=session,
            limiter=FakeLimiter(),
            sleep=Mock(),
            max_retries=3,
        )

        with self.assertRaises(APIConfigError) as context:
            client.lookup("AQAB", 10)

        self.assertIn("HTTP 400", str(context.exception))
        self.assertIn("invalid API key", str(context.exception))
        self.assertEqual(session.get.call_count, 1)

    def test_invalid_key_response_is_configuration_error(self) -> None:
        session = Mock()
        session.get.return_value = fake_response(
            {"status": "error", "error": {"code": 3, "message": "invalid client key"}}
        )
        client = AcoustIDClient("bad-key", session=session, limiter=FakeLimiter(), sleep=Mock())

        with self.assertRaises(APIConfigError):
            client.lookup("AQAB", 10)

    def test_http_400_is_not_retried_and_preserves_body(self) -> None:
        session = Mock()
        session.get.return_value = fake_response(
            {"status": "error", "error": {"message": "bad fingerprint"}},
            status_code=400,
        )
        client = AcoustIDClient(
            "test-key",
            session=session,
            limiter=FakeLimiter(),
            sleep=Mock(),
            max_retries=3,
        )

        with self.assertRaises(APIResponseError) as context:
            client.lookup("AQAB", 10)

        self.assertIn("HTTP 400", str(context.exception))
        self.assertIn("bad fingerprint", str(context.exception))
        self.assertEqual(session.get.call_count, 1)

    def test_transient_error_is_retried(self) -> None:
        session = Mock()
        session.get.side_effect = [
            fake_response({}, status_code=503, headers={"Retry-After": "0"}),
            fake_response(ACOUSTID_PAYLOAD),
        ]
        limiter = FakeLimiter()
        client = AcoustIDClient(
            "test-key",
            session=session,
            limiter=limiter,
            sleep=Mock(),
            max_retries=1,
        )

        result = client.lookup("AQAB", 10)

        self.assertEqual(result.status, "ok")
        self.assertEqual(session.get.call_count, 2)
        self.assertEqual(limiter.calls, 2)


class MusicBrainzClientTests(unittest.TestCase):
    def _client(self, session: Mock, limiter: FakeLimiter) -> MusicBrainzClient:
        return MusicBrainzClient(
            "SongAnalyserPoC/0.1",
            "test@example.com",
            session=session,
            limiter=limiter,
            sleep=Mock(),
        )

    def test_lookup_deduplicates_mbids_and_extracts_fields(self) -> None:
        session = Mock()
        session.get.side_effect = [
            fake_response(RECORDING_1),
            fake_response(RECORDING_2),
            fake_response(ARTIST_1),
            fake_response(ARTIST_2),
        ]
        limiter = FakeLimiter()
        client = self._client(session, limiter)

        result = client.lookup_recordings(["recording-1", "recording-1", "recording-2"])

        self.assertEqual(session.get.call_count, 4)
        called_urls = [call.args[0] for call in session.get.call_args_list]
        self.assertEqual(
            called_urls,
            [
                "https://musicbrainz.org/ws/2/recording/recording-1",
                "https://musicbrainz.org/ws/2/recording/recording-2",
                "https://musicbrainz.org/ws/2/artist/artist-1",
                "https://musicbrainz.org/ws/2/artist/artist-2",
            ],
        )
        self.assertEqual(len(result.recordings), 2)
        self.assertEqual(limiter.calls, 4)

        first = result.recordings[0]
        self.assertIsNone(first.error)
        self.assertEqual(first.extracted["title"], "Song One")
        self.assertEqual(first.extracted["artist_credit"][0]["mbid"], "artist-1")
        self.assertEqual(first.extracted["releases"][0]["date"], "2020-01-02")
        self.assertEqual(first.extracted["media"][0]["tracks"][0]["number"], "1")
        self.assertEqual(first.extracted["genres"][0]["name"], "rock")
        self.assertEqual(first.extracted["url_rels"][0]["url"], "https://example.com/song-one")
        self.assertEqual(
            first.extracted["artist_aliases"]["artist-1"],
            ["A. One", "Artist One Official"],
        )
        self.assertEqual(len(result.artists), 2)
        self.assertEqual(result.artists[0].aliases, ("A. One", "Artist One Official"))
        self.assertEqual(result.artists[1].aliases, ())

    def test_per_mbid_404_is_reported_without_aborting(self) -> None:
        session = Mock()
        session.get.side_effect = [
            fake_response({}, status_code=404),
            fake_response(RECORDING_2),
            fake_response(ARTIST_2),
        ]
        client = self._client(session, FakeLimiter())

        result = client.lookup_recordings(["missing", "recording-2"])

        self.assertEqual(len(result.recordings), 2)
        self.assertIn("HTTP 404", result.recordings[0].error or "")
        self.assertIsNone(result.recordings[1].error)
        self.assertEqual(result.recordings[1].extracted["title"], "Song Two")

    def test_invalid_user_agent_configuration_is_error(self) -> None:
        session = Mock()
        with self.assertRaises(APIConfigError):
            MusicBrainzClient("", "test@example.com", session=session, limiter=FakeLimiter())
        with self.assertRaises(APIConfigError):
            MusicBrainzClient("SongAnalyserPoC/0.1", "", session=session, limiter=FakeLimiter())
        with self.assertRaises(APIConfigError):
            MusicBrainzClient(
                "SongAnalyserPoC/0.1",
                "test@example.com",
                session=session,
                limiter=FakeLimiter(),
                delay_seconds=0.5,
            )

    def test_user_agent_includes_contact(self) -> None:
        session = Mock()
        client = MusicBrainzClient(
            "SongAnalyserPoC/0.1",
            "test@example.com",
            session=session,
            limiter=FakeLimiter(),
        )
        self.assertEqual(client.headers["User-Agent"], "SongAnalyserPoC/0.1 (test@example.com)")


class SimplifyUrlRelationsTests(unittest.TestCase):
    def test_keeps_only_url_relations_and_deduplicates(self) -> None:
        relations = [
            {
                "type": "official homepage",
                "target-type": "url",
                "url": {"resource": " https://example.com "},
            },
            {
                "type": "official homepage",
                "target-type": "url",
                "url": {"resource": "https://example.com"},
            },
            {
                "type": "discogs",
                "target-type": "url",
                "url": {"resource": ""},
            },
            {
                "type": "wikidata",
                "target-type": "url",
                "url": {"resource": "https://wikidata.org/wiki/Q1"},
            },
            {
                "type": "member of band",
                "target-type": "artist",
                "url": {"resource": "https://example.com/band"},
            },
            {
                "type": "official homepage",
                "target-type": "url",
                "ended": True,
                "url": {"resource": "https://ended.example"},
            },
            {
                "type": "no target type",
                "url": {"resource": "https://no-target.example"},
            },
            {"type": "streaming", "url": "https://stream.example"},
        ]

        self.assertEqual(
            simplify_url_relations(relations),
            [
                {"type": "official homepage", "url": "https://example.com"},
                {"type": "wikidata", "url": "https://wikidata.org/wiki/Q1"},
                {"type": "streaming", "url": "https://stream.example"},
            ],
        )

    def test_artist_lookup_retains_simplified_relations(self) -> None:
        session = Mock()
        session.get.side_effect = [
            fake_response(RECORDING_1),
            fake_response(
                {
                    "id": "artist-1",
                    "name": "Artist One",
                    "aliases": [],
                    "relations": [
                        {
                            "type": "official homepage",
                            "target-type": "url",
                            "url": {"resource": "https://example.com/artist"},
                        }
                    ],
                }
            ),
        ]
        client = MusicBrainzClient(
            "SongAnalyserPoC/0.1",
            "test@example.com",
            session=session,
            limiter=FakeLimiter(),
            sleep=Mock(),
        )

        result = client.lookup_recordings(["recording-1"])

        self.assertEqual(len(result.artists), 1)
        self.assertEqual(
            result.artists[0].url_rels,
            ({"type": "official homepage", "url": "https://example.com/artist"},),
        )
        self.assertEqual(
            result.recordings[0].extracted["url_rels"],
            [{"type": "URL", "url": "https://example.com/song-one"}],
        )


if __name__ == "__main__":
    unittest.main()
