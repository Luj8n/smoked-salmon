from copy import deepcopy

import anyio

from salmon.tagger.combine import combine_tracks
from salmon.tagger.sources.apple_music import Scraper


def test_apple_track_keys_match_track_numbers_and_do_not_duplicate_during_merge():
    parsed = anyio.run(
        Scraper().parse_tracks,
        {
            "tracks": [
                {
                    "type": "songs",
                    "attributes": {"name": "Song", "artistName": "Artist", "trackNumber": 1, "discNumber": 1},
                }
            ]
        },
    )
    source_track = deepcopy(next(iter(parsed["1"].values())))

    combined = combine_tracks(parsed, {"1": {"1": source_track}}, False)

    assert list(combined["1"]) == ["1"]
    assert len(combined["1"]) == 1


def _song(number, names):
    return {
        "type": "songs",
        "attributes": {
            "name": f"Song {number} (feat. Guest)",
            "artistName": ", ".join(names[:-1]) + " & " + names[-1],
            "trackNumber": number,
        },
        "relationships": {"artists": {"data": [{"attributes": {"name": n}} for n in names]}},
    }


def test_apple_catalog_uses_artist_entities_for_collaborative_album(monkeypatch):
    lead = "Catskill Mountain Rescue Club"
    others = [
        "The Field Tapes",
        "wowflower",
        "Kyle McEvoy",
        "Minor Leagues",
        "Molly McPhaul",
        "Barely Trev",
        "Will Hearn",
        "Wayless",
        "Habe",
        "Soren Bryce",
    ]
    tracks = [_song(i, [lead, other]) for i, other in enumerate(others, 1)]

    async def get_json(self, url, params, headers):
        if url.endswith("/tracks"):
            assert params["include[songs]"] == "artists"
            return {"data": tracks[3:]}
        assert params["include[songs]"] == "artists"
        return {
            "data": [
                {
                    "attributes": {
                        "name": "Upstate Savior Complex",
                        "artistName": lead,
                        "trackCount": len(tracks),
                        "releaseDate": "2024-03-01",
                        "isCompilation": False,
                    },
                    "relationships": {"tracks": {"data": tracks[:3], "next": "page2"}},
                }
            ]
        }

    monkeypatch.setattr(Scraper, "_token", "fake")
    monkeypatch.setattr(Scraper, "get_json", get_json)
    album = anyio.run(Scraper().scrape_release, "https://music.apple.com/us/album/-/1731234989")
    assert album["rls_type"] == "Album"
    assert [name for name, role in album["artists"] if role == "main"] == [lead]
    for i, other in enumerate(others, 1):
        assert album["tracks"]["1"][str(i)]["artists"] == [(lead, "main"), (other, "main"), ("Guest", "guest")]


def test_artist_relationships_must_account_for_the_display_byline():
    band = "Earth, Wind & Fire"
    complete = _song(1, [band, "Another Artist"])
    partial = _song(2, [band, "Another Artist"])
    partial["relationships"]["artists"]["data"].pop()
    tracks = anyio.run(Scraper().parse_tracks, {"tracks": [complete, partial]})
    assert tracks["1"]["1"]["artists"] == [(band, "main"), ("Another Artist", "main"), ("Guest", "guest")]
    assert tracks["1"]["2"]["artists"] == [(f"{band} & Another Artist", "main"), ("Guest", "guest")]


def test_japanese_store_genres_do_not_duplicate_the_english_genre_or_add_music():
    album = {"genreNames": ["エレクトロニック", "ミュージック", "Electronic", "J-Pop"]}
    assert Scraper().parse_genres({"album": album}) == ["Electronic", "J-Pop"]
    assert Scraper().parse_genres({"album": {"genreNames": ["エレクトロニック"]}}) == ["Electronic"]
