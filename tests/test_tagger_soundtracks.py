"""Film scores should survive a multi-store pick all the way to the files."""

from copy import deepcopy
from itertools import permutations
from unittest.mock import AsyncMock

import anyio
import pytest
from helpers.deezer import deezer_song
from helpers.tagger_ai_review import make_metadata, make_review
from helpers.tagger_multi_value_tags import _flac_album, _metadata, _retag
from mutagen.flac import FLAC

from salmon import cfg
from salmon.tagger import metadata_validator_base
from salmon.tagger.ai_review import _apply_ai_review_guardrails, _review_summary
from salmon.tagger.ai_sources import ScrapedMetadata
from salmon.tagger.metadata import _combine_scraped
from salmon.tagger.retagger import collect_album_data
from salmon.tagger.sources import apple_music, deezer, qobuz
from salmon.tagger.sources.base import determine_label_type, standardize_genres

ARTIST = "Grant Steller"
TITLE = "Every Living Breathing Moment"
DK = "3624970 Records DK"
URL = "https://www.qobuz.com/album/-/hmkuklp91mxpc"
APPLE = "https://music.apple.com/us/album/-/1812884239"


def _scrape(monkeypatch, source, url, data):
    scraper = source.Scraper()
    monkeypatch.setattr(scraper, "fetch_data", AsyncMock(return_value=data))
    return anyio.run(scraper.scrape_release, url)


def _score(monkeypatch):
    songs = [f"Movement {i}" for i in range(1, 10)]
    q = _scrape(
        monkeypatch,
        qobuz,
        URL,
        {
            "title": TITLE,
            "artist": {"name": ARTIST},
            "label": {"name": DK},
            "release_type": "album",
            "genres_list": ["Film"],
            "release_date_original": "2025-05-05",
            "tracks_count": 9,
            "tracks": {
                "items": [
                    {
                        "track_number": i,
                        "title": t,
                        "composer": {"name": ARTIST},
                        "performers": f"David Hernandez, Guitar (acoustic) - {ARTIST}, Composer, MainArtist",
                    }
                    for i, t in enumerate(songs, 1)
                ]
            },
        },
    )
    d = _scrape(
        monkeypatch,
        deezer,
        "https://www.deezer.com/album/752556851",
        {
            "title": TITLE,
            "record_type": "album",
            "release_date": "2025-05-06",
            "cover_xl": None,
            "label": DK,
            "upc": "199332025758",
            "genres": {"data": [{"name": "Films/Games"}, {"name": "Film Scores"}]},
            "tracklist": [
                deezer_song(i, title=t, contributors={"main_artist": [ARTIST], "composer": [ARTIST]})
                for i, t in enumerate(songs, 1)
            ],
        },
    )
    a = _scrape(
        monkeypatch,
        apple_music,
        APPLE,
        {
            "album": {
                "name": TITLE,
                "artistName": ARTIST,
                "releaseDate": "2025-05-06",
                "trackCount": 9,
                "recordLabel": DK,
                "genreNames": ["Soundtrack", "Music", "Latin"],
            },
            "tracks": [
                {"attributes": {"trackNumber": i, "name": t, "artistName": ARTIST, "composerName": ARTIST}}
                for i, t in enumerate(songs, 1)
            ],
        },
    )
    return q, d, a


@pytest.mark.parametrize("ai", [False, True])
def test_score_from_selected_stores_is_uploadable_before_review(monkeypatch, ai, tmp_path):
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", ai)
    monkeypatch.setattr(cfg.upload.formatting, "preserve_full_release_date", True)
    monkeypatch.setattr(cfg.metadata.qobuz, "no_genres_from_qobuz", True)
    q, d, a = _score(monkeypatch)
    files: dict = dict(
        make_metadata(), label=DK, genres=["Soundtracks"], year=2025, group_year=2025, tracks=deepcopy(q["tracks"])
    )
    for track in files["tracks"]["1"].values():
        track["artists"] = [(ARTIST, "main")]
    result = _combine_scraped(["Qobuz", "Deezer", "Apple Music"], [q, d, a], files, URL)
    assert result["label"] == "Self-Released"
    assert result["rls_type"] == "Soundtrack"
    assert set(result["genres"]) == {"Soundtracks", "Film Scores"}
    assert result["artists"] == [(ARTIST, "main"), (ARTIST, "composer")]
    assert collect_album_data(result)["date"] == 2025
    metadata_validator_base(result)
    for release in (q, d, a, result):
        for track in release["tracks"]["1"].values():
            assert track["artists"] == [(ARTIST, "main"), (ARTIST, "composer")]
    path = _flac_album(tmp_path)
    _retag(tmp_path, _metadata(result["tracks"]["1"]["1"]))
    assert FLAC(path)["composer"] == [ARTIST]


@pytest.mark.parametrize("value", ["3624970 Records DK", "  1234 records  DK2  ", "001 RECORDS DK"])
def test_numbered_distrokid_labels_are_placeholders(value):
    assert determine_label_type(value, []) == "Self-Released"


def test_placeholder_never_overrides_an_explicit_imprint():
    files = dict(make_metadata(), label=DK, catno=None)
    label = dict(make_metadata(), label="True Imprint", catno=None)
    store = dict(make_metadata(), label=DK, catno=None)
    result = _combine_scraped(["Qobuz", "Deezer"], [store, label], files, URL)
    assert result["label"] == "True Imprint"
    assert determine_label_type("123 Records DK Publishing", []) == "123 Records DK Publishing"


def test_ai_cannot_reintroduce_the_placeholder_or_claim_an_unrecorded_apple_visit(monkeypatch):
    metadata = dict(make_metadata(), label="Self-Released")
    review = make_review(label=DK)
    review["summary"] = "The public Apple Music page displays Soundtrack."
    review["citations"] = [
        {"url": APPLE, "title": "Apple Music", "supports": ["genres: Soundtrack"]},
        {"url": URL, "title": "Qobuz", "supports": ["label: " + DK]},
    ]
    review["_opened_page_urls"] = [URL]
    fetch = AsyncMock(return_value=True)
    monkeypatch.setattr("salmon.tagger.ai_review._url_explicitly_names_label", fetch)
    guarded, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    assert guarded["metadata"]["label"] == "Self-Released"
    fetch.assert_not_awaited()
    assert "public Apple Music page" not in _review_summary(guarded, ["rls_type: Album -> Soundtrack"], warnings)


def test_combined_category_is_not_two_genres_and_real_genres_remain():
    for order in permutations(["Films / Games", "Film Scores", "Soundtracks"]):
        assert set(standardize_genres(order)) == {"Soundtracks", "Film Scores"}
    assert standardize_genres(["Games", "Latin", "Pop/Rock"]) == ["Games", "Latin", "Pop", "Rock"]


def test_a_soundtrack_single_stays_a_single(monkeypatch):
    data = {
        "album": {
            "name": "Theme - Single",
            "artistName": ARTIST,
            "trackCount": 1,
            "releaseDate": "2025-05-06",
            "genreNames": ["Soundtrack", "Latin"],
        },
        "tracks": [{"attributes": {"name": "Theme", "trackNumber": 1, "artistName": ARTIST}}],
    }
    item = _scrape(monkeypatch, apple_music, APPLE, data)
    assert item["rls_type"] == "Single"
    assert "Latin" in item["genres"]
    assert item["artists"] == [(ARTIST, "main")]


def test_soundtrack_composers_stay_on_their_own_tracks_and_dialogue_writing_is_not_composition():
    tracks = anyio.run(
        qobuz.Scraper().parse_tracks,
        {
            "artist": {"name": "Lead"},
            "genres_list": ["Film"],
            "tracks": {
                "items": [
                    {"track_number": 1, "title": "Overture", "performers": "Lead, MainArtist - Someone, Composer"},
                    {"track_number": 2, "title": "Spoken", "performers": "Lead, MainArtist - Writer, ComposerLyricist"},
                    {"track_number": 3, "title": "Finale", "composer": {"name": "Other"}},
                ]
            },
        },
    )["1"]
    assert tracks["1"]["artists"] == [("Lead", "main"), ("Someone", "composer")]
    assert tracks["2"]["artists"] == [("Lead", "main")]
    assert tracks["3"]["artists"] == [("Lead", "main"), ("Other", "composer")]


def test_apple_styles_from_other_sources_survive_and_the_store_record_retains_its_classification(monkeypatch):
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", True)
    monkeypatch.setattr(cfg.upload.search, "blacklisted_genres", ["Soundtrack"])
    q, d, a = _score(monkeypatch)
    assert a["genres"] == ["Latin"]
    files: dict = dict(make_metadata(), genres=["Latin"], tracks=deepcopy(q["tracks"]))
    result = _combine_scraped(["Apple Music", "Deezer", "Qobuz"], [a, d, q], files, APPLE)
    assert "Latin" in result["genres"]
    assert isinstance(result, ScrapedMetadata)
    assert result.store_records[0]["primary_genre"] == "Soundtrack"


def test_existing_soundtrack_composer_tag_survives_without_removing_a_matching_main():
    from types import SimpleNamespace

    from salmon.tagger.pre_data import construct_track_artists

    track = SimpleNamespace(artist=ARTIST, genre=["Soundtracks"], composer=ARTIST)
    assert construct_track_artists(track) == [(ARTIST, "main"), (ARTIST, "composer")]


def test_review_summary_keeps_verified_and_lookup_sentences():
    metadata = ScrapedMetadata(make_metadata(), [{"store": "Apple Music", "url": APPLE, "title": TITLE}])
    review = make_review()
    review["summary"] = (
        "Salmon's Apple Music lookup lists Latin. The public Apple Music page displays Soundtrack. "
        "Qobuz credits the composer."
    )
    review["citations"] = [{"url": APPLE, "title": "Apple Music", "supports": ["genres: Soundtrack"]}]
    checked, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    summary = _review_summary(checked, [], warnings)
    assert "public Apple Music page" not in summary
    assert "lookup lists Latin" in summary and "Qobuz credits the composer" in summary
    review["_opened_page_urls"] = [APPLE]
    checked, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    assert _review_summary(checked, [], warnings) == review["summary"]
