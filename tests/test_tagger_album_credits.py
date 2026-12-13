"""A collaborative album can have many more track leads than album artists."""

from copy import deepcopy
from itertools import permutations
from unittest.mock import AsyncMock

import anyio
import pytest
from helpers.deezer import deezer_song
from helpers.tagger_ai_review import make_metadata

from salmon import cfg
from salmon.tagger import review
from salmon.tagger.ai_sources import ScrapedMetadata
from salmon.tagger.album_credits import CatalogRelease, album_credits
from salmon.tagger.metadata import _combine_scraped
from salmon.tagger.retagger import collect_album_data
from salmon.tagger.sources import deezer, qobuz, tidal
from salmon.tagger.sources.base import release_artists

LEAD = "Catskill Mountain Rescue Club"
OTHERS = [
    "The Field Tapes",
    "Kyle McEvoy",
    "wowflower",
    "Minor Leagues",
    "Habe",
    "Wayless",
    "Soren Bryce",
    "Will Hearn",
]


def scrape(monkeypatch, scraper, url, data):
    monkeypatch.setattr(scraper, "fetch_data", AsyncMock(return_value=data))
    return anyio.run(scraper.scrape_release, url)


@pytest.mark.parametrize("enabled", [False, True])
def test_upstate_savior_complex(monkeypatch, enabled):
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", enabled)
    title = "Upstate Savior Complex"
    songs = [
        deezer_song(
            i, title=f"Song {i}", contributors={"main_artist": [LEAD, co], "featuring": [OTHERS[i % len(OTHERS)]]}
        )
        for i, co in enumerate(OTHERS, 1)
    ]
    album = scrape(
        monkeypatch,
        deezer.Scraper(),
        "https://www.deezer.com/album/548485972",
        {
            "title": title,
            "record_type": "album",
            "contributors": [{"name": LEAD, "role": "Main"}],
            "release_date": "2024-03-01",
            "label": "Sonder House",
            "upc": "193436373265",
            "cover_xl": None,
            "genres": {"data": []},
            "tracklist": songs,
        },
    )
    assert album["rls_type"] == "Album"
    qurl = "https://www.qobuz.com/album/-/wg5l0xj3qmlva"
    q = scrape(
        monkeypatch,
        qobuz.Scraper(),
        qurl,
        {
            "title": title,
            "artist": {"name": LEAD},
            "release_type": "album",
            "genres_list": [],
            "tracks": {
                "items": [
                    {"track_number": i, "title": f"Song {i}", "performers": f"{LEAD}, MainArtist - {co}, MainArtist"}
                    for i, co in enumerate(OTHERS, 1)
                ]
            },
        },
    )
    t = scrape(
        monkeypatch,
        tidal.Scraper(),
        "https://listen.tidal.com/album/345699013",
        {
            "title": title,
            "artists": [{"name": LEAD}],
            "type": "ALBUM",
            "releaseDate": "2024-03-01",
            "cover": None,
            "copyright": "Sonder House",
            "upc": "193436373265",
            "tracklist": [
                {
                    "trackNumber": i,
                    "volumeNumber": 1,
                    "id": i,
                    "title": f"Song {i}",
                    "version": None,
                    "audioQuality": "LOSSLESS",
                    "explicit": False,
                    "isrc": None,
                    "artists": [{"name": LEAD}, {"name": co}],
                }
                for i, co in enumerate(OTHERS, 1)
            ],
        },
    )
    files = make_metadata()
    files["rls_type"] = None
    files["tracks"] = deepcopy(album["tracks"])
    for track in files["tracks"]["1"].values():
        track["artists"] = [(name, "main") for name, _ in track["artists"]]
    result = _combine_scraped(["Qobuz", "Tidal", "Deezer"], [q, t, album], files, qurl)
    assert result["rls_type"] == "Album"
    assert result["artists"] == [(LEAD, "main"), *((name, "guest") for name in OTHERS)]
    assert collect_album_data(result)["albumartist"] == LEAD
    assert "album_mains" not in result
    if enabled:
        assert isinstance(result, ScrapedMetadata)
        assert [r["album_mains"] for r in result.store_records] == [[LEAD]] * 3
    for i, co in enumerate(OTHERS, 1):
        assert set(result["tracks"]["1"][str(i)]["artists"]) == {
            (LEAD, "main"),
            (co, "main"),
            (OTHERS[i % len(OTHERS)], "guest"),
        }
    before = deepcopy(result["artists"])
    monkeypatch.setattr(
        review.interaction, "edit", AsyncMock(side_effect=lambda text, **kw: text.replace("Song 1", "Springstreet"))
    )
    anyio.run(review._edit_tracks, result)
    assert result["artists"] == before
    monkeypatch.setattr(
        review.interaction, "edit", AsyncMock(side_effect=lambda text, **kw: text.replace("Habe", "HABE"))
    )
    anyio.run(review._edit_tracks, result)
    assert collect_album_data(result)["albumartist"] == LEAD
    assert ("HABE", "guest") in result["artists"]
    assert ("HABE", "main") in result["tracks"]["1"]["5"]["artists"]


@pytest.mark.parametrize("bylines", [[], [("Various Artists",)], [("Lead", "Co")], [("Lead",), ("Co",)], [("Other",)]])
def test_ambiguous_or_missing_album_credit_keeps_all_roles(bylines):
    credits = [("Lead", "main"), ("Co", "main"), ("Co", "guest")]
    tracks = {"1": {"1": {"artists": credits[:2]}, "2": {"artists": credits[::2]}}}
    assert album_credits(credits, tracks, bylines)[0] == credits


@pytest.mark.parametrize("names", list(permutations(OTHERS[:4], 3)))
def test_rotating_co_leads_keep_their_track_and_other_roles(names):
    tracks = {
        "1": {
            str(i): {"artists": [("Lead", "main"), (name, "main"), (name, "producer")]} for i, name in enumerate(names)
        }
    }
    original = deepcopy(tracks)
    artists = [credit for track in tracks["1"].values() for credit in track["artists"]]
    result, _ = album_credits(artists, tracks, [("Lead",)])
    assert tracks == original
    assert result == [("Lead", "main"), *((n, role) for n in names for role in ("guest", "producer"))]


@pytest.mark.parametrize(("release_type", "genres"), [("Compilation", []), ("DJ Mix", []), ("Album", ["Classical"])])
def test_specialized_releases_keep_their_credits(release_type, genres):
    credits = [("Lead", "main"), ("Co", "main"), ("Co", "guest")]
    data = CatalogRelease(
        {
            "artists": credits,
            "rls_type": release_type,
            "genres": genres,
            "tracks": {"1": {"1": {"artists": credits[:2]}, "2": {"artists": credits[::2]}}},
        },
        None,
        ("Lead",),
    )
    assert release_artists(data, [data]) == credits


@pytest.mark.parametrize("byline", [("Lead",), ("Various Artists",)])
def test_no_shared_main_still_looks_like_a_compilation(byline):
    tracks = {str(i): {"title": f"Track {i}", "artists": [(name, "main")]} for i, name in enumerate(OTHERS)}
    data = CatalogRelease(
        {
            "title": "Collection",
            "artists": [(name, "main") for name in OTHERS],
            "rls_type": "Album",
            "tracks": {"1": tracks},
        },
        None,
        byline,
    )
    assert deezer.Scraper().determine_rls_type(data) == ("Collection", "Compilation")
