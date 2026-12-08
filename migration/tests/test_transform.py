from __future__ import annotations

import unittest

from migration.models import (
    AcoustIDLookupResult,
    AcoustIDMatch,
    IdentificationResult,
    MusicBrainzArtistLookup,
    MusicBrainzLookupResult,
    MusicBrainzRecordingLookup,
    SelectedTrack,
)
from migration.transform import (
    NO_ACOUSTID_MATCHES,
    NO_RESOLVED_RECORDING_MBID,
    NO_USABLE_ACOUSTID_MATCH,
    transform_identification,
    transform_track,
)


def source_track(**overrides) -> SelectedTrack:
    values = dict(
        local_id=1,
        navidrome_id="trk-1",
        title="Song One",
        artist="Artist One",
        artist_id="artist-local",
        album="Local Album",
        duration_seconds=200.0,
        year=1999,
        suffix="flac",
        path="/music/one.flac",
        status="COMPLETED",
    )
    values.update(overrides)
    return SelectedTrack(**values)


def acoustid_match(
    *,
    mbid: str = "rec-1",
    score: float = 0.95,
    acoustid_id: str = "acoustid-1",
    title: str = "Song One",
    artists: list[dict] | None = None,
    result_raw: dict | None = None,
) -> AcoustIDMatch:
    return AcoustIDMatch(
        acoustid_id=acoustid_id,
        score=score,
        recording_mbid=mbid,
        recording_raw={
            "id": mbid,
            "title": title,
            "artists": (
                artists
                if artists is not None
                else [{"id": "artist-1", "name": "Artist One"}]
            ),
        },
        result_raw=result_raw or {"id": acoustid_id, "score": score},
    )


def recording(
    *,
    mbid: str = "rec-1",
    title: str = "Song One",
    length_ms: int | None = 200000,
    artist_credit: list[dict] | None = None,
    releases: list[dict] | None = None,
    url_rels: list[dict] | None = None,
    disambiguation: str | None = None,
    error: str | None = None,
) -> MusicBrainzRecordingLookup:
    credits = artist_credit or [
        {
            "name": "Artist One",
            "mbid": "artist-1",
            "sort_name": "One, Artist",
            "joinphrase": "",
        }
    ]
    return MusicBrainzRecordingLookup(
        mbid=mbid,
        raw_response={"id": mbid},
        extracted={
            "mbid": mbid,
            "title": title,
            "length_ms": length_ms,
            "disambiguation": disambiguation,
            "artist_credit": credits,
            "releases": releases or [],
            "url_rels": url_rels or [],
        },
        error=error,
    )


def musicbrainz(
    recordings: list[MusicBrainzRecordingLookup] | None = None,
    artists: list[MusicBrainzArtistLookup] | None = None,
) -> MusicBrainzLookupResult:
    return MusicBrainzLookupResult(
        recordings=tuple(recordings or []),
        artists=tuple(artists or []),
    )


def acoustid(matches: list[AcoustIDMatch] | None = None) -> AcoustIDLookupResult:
    return AcoustIDLookupResult(
        status="ok",
        raw_response={"status": "ok"},
        matches=tuple(matches or []),
    )


class TransformOutcomeTests(unittest.TestCase):
    def test_no_acoustid_matches_is_explicit_no_match(self) -> None:
        result = transform_track(source_track(), acoustid(), musicbrainz())

        self.assertEqual(result.status, "no_match")
        self.assertEqual(result.reason, NO_ACOUSTID_MATCHES)
        self.assertIsNone(result.payload)

    def test_no_musicbrainz_lookup_is_unresolved(self) -> None:
        result = transform_track(
            source_track(),
            acoustid([acoustid_match()]),
            None,
        )

        self.assertEqual(result.status, "no_match")
        self.assertEqual(result.reason, NO_RESOLVED_RECORDING_MBID)

    def test_failed_recording_lookup_is_unresolved(self) -> None:
        result = transform_track(
            source_track(),
            acoustid([acoustid_match()]),
            musicbrainz([recording(error="HTTP 404")]),
        )

        self.assertEqual(result.status, "no_match")
        self.assertEqual(result.reason, NO_RESOLVED_RECORDING_MBID)

    def test_match_without_resolved_recording_is_no_usable_match(self) -> None:
        result = transform_track(
            source_track(),
            acoustid([acoustid_match(mbid="rec-1")]),
            musicbrainz([recording(mbid="rec-2")]),
        )

        self.assertEqual(result.status, "no_match")
        self.assertEqual(result.reason, NO_USABLE_ACOUSTID_MATCH)

    def test_identification_wrapper_delegates(self) -> None:
        result = transform_identification(
            IdentificationResult(
                source_track=source_track(),
                fingerprint=None,
                acoustid=acoustid([acoustid_match()]),
                musicbrainz=musicbrainz([recording()]),
                status="success",
                error=None,
            )
        )

        self.assertEqual(result.status, "ready")
        assert result.payload is not None
        self.assertEqual(result.payload.primary_mbid, "rec-1")


class TransformPayloadTests(unittest.TestCase):
    def test_primary_is_highest_acoustid_score(self) -> None:
        result = transform_track(
            source_track(),
            acoustid(
                [
                    acoustid_match(mbid="rec-low", score=0.6, acoustid_id="a-low"),
                    acoustid_match(mbid="rec-high", score=0.99, acoustid_id="a-high"),
                ]
            ),
            musicbrainz(
                [
                    recording(mbid="rec-low", title="Song One"),
                    recording(mbid="rec-high", title="Song One"),
                ]
            ),
        )

        assert result.payload is not None
        self.assertEqual(result.payload.primary_mbid, "rec-high")
        self.assertEqual(result.payload.acoustid_id, "a-high")
        self.assertEqual(result.payload.alias_mbids, ("rec-low",))

    def test_closer_duration_breaks_score_tie(self) -> None:
        result = transform_track(
            source_track(duration_seconds=200.0),
            acoustid(
                [
                    acoustid_match(mbid="rec-far", score=0.9, acoustid_id="a-far"),
                    acoustid_match(mbid="rec-near", score=0.9, acoustid_id="a-near"),
                ]
            ),
            musicbrainz(
                [
                    recording(mbid="rec-far", length_ms=260000),
                    recording(mbid="rec-near", length_ms=201000),
                ]
            ),
        )

        assert result.payload is not None
        self.assertEqual(result.payload.primary_mbid, "rec-near")

    def test_builds_artists_releases_and_normalized_fields(self) -> None:
        result = transform_track(
            source_track(),
            acoustid([acoustid_match()]),
            musicbrainz(
                [
                    recording(
                        artist_credit=[
                            {
                                "name": "Artist One",
                                "mbid": "artist-1",
                                "sort_name": "One, Artist",
                                "joinphrase": " & ",
                            },
                            {
                                "name": "Artist Two",
                                "mbid": "artist-2",
                                "sort_name": "Two, Artist",
                                "joinphrase": "",
                            },
                        ],
                        releases=[
                            {
                                "title": "Album One",
                                "date": "2020-01-02",
                                "country": "US",
                            },
                            {
                                "title": "Album One",
                                "date": "2020-01-02",
                            },
                            {"title": None, "date": "2019"},
                        ],
                    )
                ],
                artists=[
                    MusicBrainzArtistLookup(
                        mbid="artist-1",
                        raw_response={},
                        name="Artist One",
                        url_rels=(
                            {"type": "official homepage", "url": "https://one.example"},
                        ),
                    )
                ],
            ),
        )

        payload = result.payload
        assert payload is not None
        self.assertEqual(payload.title, "Song One")
        self.assertEqual(payload.artist_display, "Artist One & Artist Two")
        self.assertEqual(payload.primary_album, "Album One")
        self.assertEqual(payload.release_year, 2020)
        self.assertEqual(payload.duration_ms, 200000)
        self.assertEqual(payload.norm_title, "song one")
        self.assertEqual(payload.norm_artist, "artist one artist two")
        self.assertEqual(len(payload.releases_summary), 1)

        self.assertEqual(
            [(artist.name, artist.position, artist.join_phrase) for artist in payload.artists],
            [("Artist One", 0, " & "), ("Artist Two", 1, "")],
        )
        self.assertEqual(
            payload.artists[0].relations,
            ({"type": "official homepage", "url": "https://one.example"},),
        )
        self.assertEqual(payload.artists[1].relations, ())

    def test_variants_are_typed_and_peer_aliases(self) -> None:
        result = transform_track(
            source_track(),
            acoustid(
                [
                    acoustid_match(mbid="rec-1", score=0.95, acoustid_id="a-1"),
                    acoustid_match(
                        mbid="rec-live",
                        score=0.8,
                        acoustid_id="a-live",
                        title="Song One (Live)",
                    ),
                    acoustid_match(
                        mbid="rec-remix",
                        score=0.7,
                        acoustid_id="a-remix",
                        title="Song One (Remix)",
                    ),
                    acoustid_match(
                        mbid="rec-instrumental",
                        score=0.6,
                        acoustid_id="a-inst",
                        title="Song One (Instrumental)",
                    ),
                ]
            ),
            musicbrainz(
                [
                    recording(mbid="rec-1"),
                    recording(mbid="rec-live", title="Song One (Live)"),
                    recording(mbid="rec-remix", title="Song One (Remix)"),
                    recording(mbid="rec-instrumental", title="Song One (Instrumental)"),
                ]
            ),
        )

        payload = result.payload
        assert payload is not None
        self.assertEqual(
            payload.alias_mbids,
            ("rec-live", "rec-remix", "rec-instrumental"),
        )
        types = {variant.recording_mbid: variant.variant_type for variant in payload.variants}
        self.assertEqual(types["rec-1"], "primary")
        self.assertEqual(types["rec-live"], "live")
        self.assertEqual(types["rec-remix"], "remix")
        self.assertEqual(types["rec-instrumental"], "instrumental")

    def test_variant_keywords_use_word_boundaries(self) -> None:
        result = transform_track(
            source_track(title="Deliver"),
            acoustid(
                [
                    acoustid_match(mbid="rec-1", score=0.95, acoustid_id="a-1", title="Deliver"),
                    acoustid_match(
                        mbid="rec-edit",
                        score=0.8,
                        acoustid_id="a-edit",
                        title="Deliver (Edit)",
                    ),
                ]
            ),
            musicbrainz(
                [
                    recording(mbid="rec-1", title="Deliver"),
                    recording(mbid="rec-edit", title="Deliver (Edit)"),
                ]
            ),
        )

        payload = result.payload
        assert payload is not None
        self.assertEqual(payload.variants[1].variant_type, "other")

    def test_duplicate_variant_type(self) -> None:
        result = transform_track(
            source_track(),
            acoustid(
                [
                    acoustid_match(mbid="rec-1", score=0.95, acoustid_id="a-1"),
                    acoustid_match(mbid="rec-2", score=0.8, acoustid_id="a-2"),
                ]
            ),
            musicbrainz([recording(mbid="rec-1"), recording(mbid="rec-2")]),
        )

        payload = result.payload
        assert payload is not None
        self.assertEqual(payload.variants[1].variant_type, "duplicate")

    def test_recording_relations_are_simplified_and_deduplicated(self) -> None:
        result = transform_track(
            source_track(),
            acoustid([acoustid_match()]),
            musicbrainz(
                [
                    recording(
                        url_rels=[
                            {"type": "official homepage", "url": "https://example.com"},
                            {"type": "official homepage", "url": "https://example.com"},
                            {"type": "discogs", "url": ""},
                        ]
                    )
                ]
            ),
        )

        payload = result.payload
        assert payload is not None
        self.assertEqual(
            payload.relations,
            ({"type": "official homepage", "url": "https://example.com"},),
        )

    def test_source_fallbacks_when_metadata_is_missing(self) -> None:
        result = transform_track(
            source_track(title="Source Title", artist="Source Artist", year=1999),
            acoustid([acoustid_match(title="Source Title", artists=[])]),
            musicbrainz(
                [
                    MusicBrainzRecordingLookup(
                        mbid="rec-1",
                        raw_response={},
                        extracted={"mbid": "rec-1"},
                    )
                ]
            ),
        )

        payload = result.payload
        assert payload is not None
        self.assertEqual(payload.title, "Source Title")
        self.assertEqual(payload.artist_display, "Source Artist")
        self.assertEqual(payload.duration_ms, 200000)
        self.assertEqual(payload.release_year, 1999)


if __name__ == "__main__":
    unittest.main()
