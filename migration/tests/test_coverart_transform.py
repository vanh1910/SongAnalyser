from __future__ import annotations

import unittest

from migration.coverart.transform import (
    ReleaseCandidate,
    build_cover_record,
    group_candidates,
    main_image_url,
    normalize_title,
    release_artist_text,
    release_candidates_from_raw,
)


class ReleaseCandidatesTests(unittest.TestCase):
    def test_raw_releases_are_deduplicated_and_keep_display_artist(self) -> None:
        releases = [
            {
                "id": "AAAA",
                "title": "Album A",
                "artist-credit": [
                    {"name": "Artist One", "joinphrase": " & "},
                    {"name": "Artist Two"},
                ],
            },
            {"id": "aaaa", "title": "Album A duplicate"},
            {"id": "BBBB", "title": "Album B"},
            {"id": None, "title": "No MBID"},
            {"id": "CCCC", "title": ""},
        ]

        result = release_candidates_from_raw(releases)

        self.assertEqual(
            [item.release_mbid for item in result], ["aaaa", "bbbb"]
        )
        self.assertEqual(result[0].release_artist, "Artist One & Artist Two")
        self.assertIsNone(result[1].release_artist)

    def test_release_artist_text_handles_missing_artist(self) -> None:
        self.assertIsNone(release_artist_text(None))
        self.assertIsNone(release_artist_text([{"name": ""}]))
        self.assertEqual(
            release_artist_text({"name": "Solo"}),
            "Solo",
        )


class GroupingTests(unittest.TestCase):
    def test_same_normalized_title_is_one_group(self) -> None:
        candidates = [
            ReleaseCandidate("b", "DEPTH"),
            ReleaseCandidate("a", "depth"),
            ReleaseCandidate("c", "Other"),
        ]

        groups = group_candidates(candidates)

        self.assertEqual(len(groups), 2)
        depth = groups[normalize_title("DEPTH")]
        self.assertEqual([item.release_mbid for item in depth], ["a", "b"])
        self.assertEqual(
            [item.release_mbid for item in groups[normalize_title("Other")]],
            ["c"],
        )

    def test_normalize_title_falls_back_for_punctuation_only(self) -> None:
        self.assertEqual(normalize_title("..."), "...")
        self.assertEqual(normalize_title("A---B"), "a b")

    def test_empty_candidates_produce_no_groups(self) -> None:
        self.assertEqual(group_candidates([]), {})


class ImageSelectionTests(unittest.TestCase):
    def test_front_image_is_preferred(self) -> None:
        images = [
            {"image": "http://example/back.png", "front": False},
            {"image": "http://example/front.png", "front": True},
        ]
        self.assertEqual(main_image_url(images), "http://example/front.png")

    def test_first_image_is_used_without_front_flag(self) -> None:
        images = [
            {"image": ""},
            {"image": "http://example/one.png"},
            {"image": "http://example/two.png"},
        ]
        self.assertEqual(main_image_url(images), "http://example/one.png")

    def test_no_image_returns_none(self) -> None:
        self.assertIsNone(main_image_url([{"thumbnails": {}}]))

    def test_coverart_archive_urls_are_upgraded_to_https(self) -> None:
        images = [
            {
                "image": "http://coverartarchive.org/release/abc/1.png",
                "front": True,
            }
        ]
        self.assertEqual(
            main_image_url(images),
            "https://coverartarchive.org/release/abc/1.png",
        )
        self.assertEqual(
            images[0]["image"],
            "http://coverartarchive.org/release/abc/1.png",
        )

    def test_build_cover_record_sets_canonical_url(self) -> None:
        candidate = ReleaseCandidate("ABCD", "Album", "Artist")
        record = build_cover_record(
            7,
            candidate,
            images=[{"image": "http://example/front.png", "front": True}],
        )

        self.assertEqual(record.track_id, 7)
        self.assertEqual(record.release_mbid, "abcd")
        self.assertEqual(record.title_norm, "album")
        self.assertEqual(
            record.caa_release_url,
            "https://coverartarchive.org/release/abcd",
        )
        self.assertEqual(record.image_url, "http://example/front.png")

    def test_build_cover_record_allows_empty_images(self) -> None:
        record = build_cover_record(
            1, ReleaseCandidate("abcd", "Album"), images=[]
        )

        self.assertEqual(record.release_mbid, "abcd")
        self.assertIsNone(record.image_url)
        self.assertEqual(record.images, ())
        self.assertEqual(
            record.caa_release_url,
            "https://coverartarchive.org/release/abcd",
        )


if __name__ == "__main__":
    unittest.main()
