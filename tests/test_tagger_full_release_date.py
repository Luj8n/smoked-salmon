"""Full, unambiguous original release dates for audio tags only."""

from copy import deepcopy
from datetime import date

import pytest
from helpers.tagger_ai_review import make_metadata
from helpers.tagger_multi_value_tags import _flac_album, _metadata, _mp3_album, _retag, _trackmeta
from mutagen.flac import FLAC
from mutagen.mp3 import MP3

from salmon import cfg
from salmon.search.beatport import Searcher
from salmon.tagger.metadata import _combine_scraped
from salmon.tagger.retagger import collect_album_data

QOBUZ = "https://www.qobuz.com/album/-/tp13jsdh64rwb"


def _enable(monkeypatch):
    monkeypatch.setattr(cfg.upload.formatting, "preserve_full_release_date", True)


def test_date_default_preserves_upstream_year_only():
    metadata = dict(make_metadata(), date="2004-01-23")
    assert collect_album_data(metadata)["date"] == "2004"


@pytest.mark.parametrize("kind", ["flac", "mp3"])
def test_full_date_written_to_file_and_shown_in_preview(tmp_path, monkeypatch, kind):
    _enable(monkeypatch)
    path = _flac_album(tmp_path, DATE="2020-04-24") if kind == "flac" else _mp3_album(tmp_path)
    metadata = _metadata(_trackmeta([("NEIL FRANCES", "main")]))
    metadata.update(date="2020-04-24", year=2020)
    album, _ = _retag(tmp_path, metadata)
    assert album["date"] == "2020-04-24"
    if kind == "flac":
        assert FLAC(path)["date"] == ["2020-04-24"]
    else:
        assert str(MP3(path)["TDRC"]) == "2020-04-24"


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        "2004",
        "2004-01",
        "2004-02-30",
        "2004-00-00",
        "2004-1-2",
        "20040101",
        "2004-W10-1",
        "2004-01-01T00:00:00",
        "2003-01-02",
        2004,
    ],
)
def test_unreliable_date_falls_back_to_year(monkeypatch, value):
    _enable(monkeypatch)
    assert collect_album_data(dict(make_metadata(), date=value))["date"] == "2004"


@pytest.mark.parametrize("day", ["1997-08-03", "2024-01-02"])
def test_reissue_never_replaces_original_year_with_a_day(monkeypatch, day):
    _enable(monkeypatch)
    metadata = dict(make_metadata(), group_year=1997, year="2024", date=day)
    assert collect_album_data(metadata)["date"] == 1997


@pytest.mark.parametrize("ai", [True, False])
@pytest.mark.parametrize(
    ("other_date", "source", "expected"),
    [
        ("2020-04-24", QOBUZ, "2020-04-24"),
        ("2020-04-25", QOBUZ, "2020"),
        ("2020-05", QOBUZ, "2020"),
        ("2022-01-10", QOBUZ, "2020"),
        ("2022-01-10", None, "2020"),
    ],
)
def test_date_consensus_is_independent_of_ai_and_does_not_change_release_fields(
    monkeypatch, ai, other_date, source, expected
):
    _enable(monkeypatch)
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", ai)
    files = dict(make_metadata(), year="2020", group_year="2020")
    selected = dict(deepcopy(files), date="2020-04-24", url=QOBUZ)
    other = dict(
        deepcopy(files),
        date=other_date,
        year=other_date[:4],
        group_year=other_date[:4],
        url="https://beatport.com/release/tell-me/3626912",
    )
    picked = _combine_scraped(["Beatport", "Qobuz"], [other, selected], files, source)
    original = deepcopy(picked)
    assert str(collect_album_data(deepcopy(picked))["date"]) == expected
    assert picked == original
    assert picked["date"] == "2020-04-24"
    assert str(picked["group_year"]) == str(picked["year"]) == "2020"
    picked["year"] = "2024"
    assert str(collect_album_data(picked)["date"]) == "2020"


def test_full_calendar_dates_round_trip_without_changing_years(monkeypatch):
    _enable(monkeypatch)
    metadata = make_metadata()
    for year in (1999, 2000, 2020, 2024):
        for month in range(1, 13):
            day = date(year, month, 1).isoformat()
            metadata.update(group_year=str(year), year=year, date=day)
            assert collect_album_data(metadata)["date"] == day


@pytest.mark.parametrize("ai", [False, True])
def test_tell_me_corroborated_web_source_date_outweighs_later_beatport_listing(monkeypatch, ai):
    _enable(monkeypatch)
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", ai)
    files = dict(make_metadata(), year=2020, group_year=2020)
    records = [
        dict(deepcopy(files), date="2020-04-24", url=QOBUZ),
        dict(deepcopy(files), date="2020-04-24", url="https://music.apple.com/us/album/-/1603954669"),
        dict(
            deepcopy(files),
            date="2022-01-10",
            year=2022,
            group_year=2022,
            url="https://beatport.com/release/tell-me/3626912",
        ),
    ]
    picked = _combine_scraped(["Qobuz", "Apple Music", "Beatport"], records, files, QOBUZ)
    assert collect_album_data(picked)["date"] == "2020-04-24"


@pytest.mark.parametrize(
    ("starred", "expected"),
    [
        (Searcher.format_url(3626912), "2020-04-24"),
        (Searcher.format_url(3626913), "2020"),
        ("https://www.deezer.com/track/3626912", "2020"),
    ],
)
def test_starred_beatport_search_result_matches_by_release_id(monkeypatch, starred, expected):
    _enable(monkeypatch)
    files = dict(make_metadata(), year=2020, group_year=2020)
    records = [
        dict(deepcopy(files), date="2020-04-24", url=Searcher.format_url(3626912, "Tell Me")),
        dict(deepcopy(files), date="2020-04-24", url="https://www.deezer.com/album/3626912"),
        dict(deepcopy(files), date="2022-01-10", year=2022, group_year=2022, url=QOBUZ),
    ]
    picked = _combine_scraped(["Beatport", "Deezer", "Qobuz"], records, files, starred)
    assert str(collect_album_data(picked)["date"]) == expected
