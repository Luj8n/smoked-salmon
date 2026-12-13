"""When iTunes has no album, try the Apple Music catalog for the same query."""

from functools import partial
from unittest.mock import AsyncMock

import anyio
import pytest

from salmon import cfg
from salmon.errors import ScrapeError
from salmon.search import run_metasearch
from salmon.search.apple_music import Searcher

TITLE = "Upstate Savior Complex"
ARTIST = "Catskill Mountain Rescue Club"
ALBUM = {
    "id": "1731234989",
    "attributes": {
        "artistName": ARTIST,
        "name": TITLE,
        "trackCount": 10,
        "releaseDate": "2024-03-01",
        "recordLabel": "Sonder House",
        "contentRating": "explicit",
    },
}


def _search(monkeypatch, get_json, token):
    monkeypatch.setattr(cfg.metadata.apple_music, "storefronts", ["us:en-US", "us:es-MX", "jp:ja"])
    monkeypatch.setattr(Searcher, "get_json", get_json)
    monkeypatch.setattr(Searcher, "_get_token", token)
    return anyio.run(
        partial(run_metasearch, [TITLE.lower()], limit=3, sources={"Apple Music": None}, track_count=10, filter=False)
    )["Apple Music"]


def test_catalog_recovers_album_once_per_empty_storefront_across_languages(monkeypatch):
    token = AsyncMock(return_value="test-token")
    calls = []

    async def get_json(self, url, params, headers=None):
        calls.append((url, params, headers))
        if url == self.search_url:
            return {"results": []}
        wrong_length = {"id": "123", "attributes": {**ALBUM["attributes"], "trackCount": 2}}
        return {"results": {"albums": {"data": [ALBUM, wrong_length]}}}

    results = _search(monkeypatch, get_json, token)
    assert list(results) == [("us", "en-US", 1731234989), ("us", "es-MX", 1731234989), ("jp", "ja", 1731234989)]
    ident, label = results[("us", "en-US", 1731234989)]
    assert (ident.artist, ident.album, ident.track_count, ident.year) == (ARTIST, TITLE, 10, 2024)
    assert "[E]" in label and "Sonder House" in label
    assert Searcher.format_url(next(iter(results))) == "https://music.apple.com/us/album/-/1731234989"
    token.assert_awaited_once()
    assert len(calls) == 4
    assert all(headers is None for _, _, headers in calls[:2])
    assert {url for url, _, _ in calls[2:]} == {f"{Searcher.url}/v1/catalog/{sf}/search" for sf in ("us", "jp")}
    for _, params, headers in calls[2:]:
        assert headers["Authorization"] == "Bearer test-token"
        assert params == {"term": TITLE.lower(), "types": "albums", "limit": 3}


def test_any_itunes_hits_skip_catalog_bootstrap(monkeypatch):
    token = AsyncMock()

    async def get_json(self, url, params):
        if params["country"] == "jp":
            return {"results": []}
        return {"results": [{"collectionName": TITLE, "collectionId": 1731234989, "artistName": ARTIST}]}

    assert len(_search(monkeypatch, get_json, token)) == 2
    token.assert_not_awaited()


@pytest.mark.parametrize("failure", ["token", "region", "empty"])
def test_empty_and_failed_catalog_searches_are_bounded_and_distinguishable(monkeypatch, capsys, failure):
    token = (
        AsyncMock(side_effect=ScrapeError("no catalog token")) if failure == "token" else AsyncMock(return_value="test")
    )
    catalog = []

    async def get_json(self, url, params, headers=None):
        if url == self.search_url:
            return {"results": []}
        catalog.append(url)
        if failure == "region":
            if "/jp/" in url:
                raise ScrapeError("region offline")
            return {"results": {"albums": {"data": [ALBUM]}}}
        return {"results": {}}

    found = _search(monkeypatch, get_json, token)
    assert len(catalog) == (0 if failure == "token" else 2)
    assert len(found) == (2 if failure == "region" else 0)
    out = capsys.readouterr().out
    assert ("region offline" in out) == (failure == "region")
    assert ("no catalog token" in out) == (failure == "token")
