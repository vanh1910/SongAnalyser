from __future__ import annotations

import unittest

import requests

from migration.coverart.caa import (
    CAAError,
    CAATransientError,
    RateLimiter,
    fetch_cover,
)


class FakeResponse:
    def __init__(self, status_code: int, payload=None, *, malformed: bool = False):
        self.status_code = status_code
        self._payload = payload
        self._malformed = malformed
        self.headers = {}

    def json(self):
        if self._malformed:
            raise ValueError("bad json")
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_limiter() -> RateLimiter:
    return RateLimiter(0.0, sleep=lambda _: None)


class CAATests(unittest.TestCase):
    def test_cover_response_returns_images(self) -> None:
        session = FakeSession(
            [
                FakeResponse(
                    200,
                    {
                        "release": "https://musicbrainz.org/release/abc",
                        "images": [
                            {
                                "id": 1,
                                "image": "http://example/abc/1.png",
                                "front": True,
                                "types": ["Front"],
                            }
                        ],
                    },
                )
            ]
        )

        result = fetch_cover(
            session,
            "ABC",
            user_agent="test-agent",
            limiter=make_limiter(),
        )

        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result.release_mbid, "abc")
        self.assertEqual(
            result.caa_release_url,
            "https://coverartarchive.org/release/abc",
        )
        self.assertEqual(result.images[0]["image"], "http://example/abc/1.png")
        self.assertEqual(
            session.calls[0]["url"],
            "https://coverartarchive.org/release/abc",
        )

    def test_not_found_returns_none(self) -> None:
        session = FakeSession([FakeResponse(404, None)])

        result = fetch_cover(
            session, "abc", user_agent="test-agent", limiter=make_limiter()
        )

        self.assertIsNone(result)

    def test_empty_images_returns_none(self) -> None:
        session = FakeSession([FakeResponse(200, {"images": []})])

        result = fetch_cover(
            session, "abc", user_agent="test-agent", limiter=make_limiter()
        )

        self.assertIsNone(result)

    def test_transient_status_is_retried(self) -> None:
        session = FakeSession(
            [
                FakeResponse(503, {}),
                FakeResponse(200, {"images": [{"image": "u"}]}),
            ]
        )
        sleeps: list[float] = []

        result = fetch_cover(
            session,
            "abc",
            user_agent="test-agent",
            max_retries=1,
            backoff_seconds=0.5,
            limiter=make_limiter(),
            sleep=sleeps.append,
        )

        self.assertIsNotNone(result)
        self.assertEqual(len(session.calls), 2)
        self.assertEqual(sleeps, [0.5])

    def test_retries_exhausted_raise_transient_error(self) -> None:
        session = FakeSession(
            [FakeResponse(429, {}), FakeResponse(429, {}), FakeResponse(429, {})]
        )

        with self.assertRaises(CAATransientError):
            fetch_cover(
                session,
                "abc",
                user_agent="test-agent",
                max_retries=2,
                limiter=make_limiter(),
                sleep=lambda _: None,
            )
        self.assertEqual(len(session.calls), 3)

    def test_network_error_is_retried_then_raised(self) -> None:
        session = FakeSession([requests.exceptions.ConnectionError("down")])

        with self.assertRaises(CAATransientError):
            fetch_cover(
                session,
                "abc",
                user_agent="test-agent",
                max_retries=0,
                limiter=make_limiter(),
                sleep=lambda _: None,
            )

    def test_unexpected_status_raises(self) -> None:
        session = FakeSession([FakeResponse(403, {})])

        with self.assertRaises(CAAError):
            fetch_cover(
                session, "abc", user_agent="test-agent", limiter=make_limiter()
            )

    def test_malformed_json_raises(self) -> None:
        session = FakeSession([FakeResponse(200, None, malformed=True)])

        with self.assertRaises(CAAError):
            fetch_cover(
                session, "abc", user_agent="test-agent", limiter=make_limiter()
            )

    def test_empty_mbid_is_rejected(self) -> None:
        with self.assertRaises(CAAError):
            fetch_cover(
                FakeSession([]), "", user_agent="test-agent", limiter=make_limiter()
            )


if __name__ == "__main__":
    unittest.main()
