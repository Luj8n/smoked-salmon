"""salmon requests, with loopback Gazelle and store fixtures."""

from functools import partial

import anyio
import pytest
from aiohttp import web
from asyncclick.testing import CliRunner
from helpers.trackers_account import FakeTracker

from salmon import cfg, trackers
from salmon.errors import ScrapeError
from salmon.request_search import Request, _candidate, confidence, requests
from salmon.search import deezer, qobuz, request_catalog, tidal
from salmon.search.base import StreamingRelease
from salmon.sources.deezer import DeezerBase

ROW = {
    "requestId": "123",
    "categoryName": "Music",
    "artists": [[{"name": "Björk"}]],
    "title": "Post",
    "year": 1995,
    "mediaList": ["CD", "WEB"],
    "formatList": ["FLAC"],
    "bitrateList": ["Lossless"],
    "isFilled": False,
    "torrentId": 0,
    "bounty": 2**30,
    "description": "private text",
}


class Pages(FakeTracker):
    def __init__(self, pages):
        super().__init__()
        self.pages = pages
        self.sent = []

    async def handle(self, request: web.Request) -> web.Response:
        self.sent.append((request.method, dict(request.query)))
        if request.query["action"] == "index":
            payload = {"authkey": "a", "passkey": "p"}
        else:
            page = int(request.query["page"])
            payload = {"currentPage": page, "pages": len(self.pages), "results": self.pages[page - 1]}
        return web.json_response({"status": "success", "response": payload})


def _run(monkeypatch, args, **sites: Pages):
    async def run():
        urls = {code: await server.start() for code, server in sites.items()}

        def client(code):
            site = trackers.tracker_classes[code]()
            site.base_url = urls[code]
            return site

        monkeypatch.setattr(trackers, "get_class", lambda code: partial(client, code))
        try:
            return await CliRunner().invoke(requests, args, catch_exceptions=False)
        finally:
            for server in sites.values():
                await server.runner.cleanup()

    return anyio.run(run)


@pytest.fixture
def stores(monkeypatch, tmp_path):
    monkeypatch.setattr(request_catalog, "user_cache_path", lambda name: tmp_path)
    monkeypatch.setattr(cfg.metadata.qobuz, "app_id", "test-app")
    monkeypatch.setattr(cfg.metadata.qobuz, "user_auth_token", "test-token")
    monkeypatch.setattr(cfg.metadata.tidal, "client_id", "test-id")
    monkeypatch.setattr(cfg.metadata.tidal, "client_secret", "test-secret")
    monkeypatch.setattr(tidal, "COUNTRIES", ["NL"])
    calls = []

    async def qobuz_json(self, url, params, headers):
        calls.append(("Qobuz", params["query"]))
        album = {"artist": {"name": "Bjork"}, "title": "Post", "tracks_count": 11, "release_date_original": "1995"}
        return {
            "albums": {
                "items": [
                    dict(album, id="unavailable", streamable=False),
                    dict(album, id="other", release_date_original="2024"),
                    dict(album, id="match", streamable=True),
                ]
            }
        }

    async def tidal_json(self, url, params):
        calls.append(("Tidal", params["filter[query]"]))
        return {
            "data": [{"relationships": {"albums": {"data": [{"id": "1"}, {"id": "2"}]}}}],
            "included": [
                {"id": "3", "type": "artists", "attributes": {"name": "Björk"}},
                *[
                    {
                        "type": "albums",
                        "id": rid,
                        "relationships": {"artists": {"data": [{"id": "3"}]}},
                        "attributes": {
                            "title": "Post",
                            "numberOfItems": count,
                            "explicit": False,
                            "availability": available,
                        },
                    }
                    for rid, count, available in [("1", 10, []), ("2", 11, ["STREAM"])]
                ],
            ],
        }

    async def deezer_json(self, url, params=None):
        if url == "/search/album":
            assert params is not None
            calls.append(("Deezer", params["q"]))
            return {"data": [{"id": 13, "artist": {"name": "Bjork"}, "title": "Post", "nb_tracks": 11}]}
        calls.append(("detail", url))
        return {
            "id": 13,
            "available": True,
            "release_date": "1995-06-13",
            "tracks": {"data": [{"readable": True}] * 11},
        }

    monkeypatch.setattr(qobuz.Searcher, "get_json", qobuz_json)
    monkeypatch.setattr(tidal.Searcher, "get_json", tidal_json)
    monkeypatch.setattr(DeezerBase, "get_json", deezer_json)
    return calls


def test_red_zero_fill_date_is_open_unless_a_fill_is_recorded():
    row = dict(ROW, timeFilled="0000-00-00 00:00:00")
    assert _candidate("RED", "url", row, 0) is not None
    assert _candidate("RED", "url", dict(row, isFilled=True), 0) is None
    assert _candidate("RED", "url", dict(row, torrentId=42), 0) is None


def test_open_requests_search_only_the_selected_pages_and_share_store_lookups(monkeypatch, stores, tmp_path):
    red = Pages([[ROW, dict(ROW, requestId=12, bounty=2**30 - 1)], [ROW], [ROW]])
    ops = Pages([[dict(ROW, totalBounty="2147483648", mediaList="Any")]])
    result = _run(monkeypatch, ["-t", "red,OPS", "-t", "RED", "--min-bounty", "1GB", "--pages", "2"], RED=red, OPS=ops)
    assert result.exit_code == 0, result.output
    assert red.sent == [
        ("GET", {"action": "index"}),
        ("GET", {"action": "requests", "page": "1"}),
        ("GET", {"action": "requests", "page": "2"}),
    ]
    assert ops.sent == red.sent[:2]
    assert result.output.index("OPS | 2 GiB") < result.output.index("RED | 1 GiB")
    assert result.output.count("requests.php?action=view&id=123") == 2
    assert "2 of 2 open WEB requests matched" in result.output
    assert "www.qobuz.com/album/-/match" in result.output
    assert "[NL] | https://listen.tidal.com/album/2" in result.output
    assert "www.deezer.com/album/13" in result.output
    assert "catalog only" not in result.output
    assert sorted(stores) == sorted(
        [(name, "Björk Post") for name in request_catalog.STORES] + [("detail", "/album/13")]
    )
    cache = (tmp_path / "request-catalog.json").read_text()
    assert all(
        secret not in cache for secret in ("requests.php", "private text", "test-token", "test-secret", "bounty")
    )

    stores.clear()
    fresh = Pages([[dict(ROW, isFilled=True), dict(ROW, requestId=42)]])
    result = _run(monkeypatch, ["-t", "RED"], RED=fresh)
    assert result.exit_code == 0 and not stores
    assert "id=42" in result.output and "id=123" not in result.output


@pytest.mark.parametrize(
    "change",
    [
        {"isFilled": True},
        {"isFilled": "1"},
        {"torrentId": "123"},
        {"timeFilled": "yesterday"},
        {"fillerId": 1},
        {"mediaList": ["CD", "Vinyl"]},
        {"categoryName": "Audiobook"},
        {"artists": [[]]},
        {"title": " "},
    ],
)
def test_skip_closed_ineligible_or_malformed_rows(change):
    assert _candidate("RED", "url", ROW | change, 0) is None


@pytest.mark.parametrize(
    ("artist", "title", "year", "rank"),
    [
        ("The Bjork", "Post", 1995, 3),
        ("Björk", "Post", None, 2),
        ("Bjork", "Post", 2024, 1),
        ("Bjork", "Post (Deluxe)", 1995, 0),
        ("Someone Else", "Post", 1995, 0),
    ],
)
def test_match_strength(artist, title, year, rank):
    request = Request("RED", "url", ("Björk",), "Post", 1995, 1, "FLAC")
    assert confidence(request, StreamingRelease(artist, title, year, 11, "WEB"))[0] == rank


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["-t", "DIC"],
        ["-t", "RED,missing"],
        ["-t", "RED", "--pages", "11"],
        ["-t", "OPS", "--min-bounty", "-2GB"],
        ["-t", "RED", "--store", "Tidal"],
    ],
)
def test_invalid_options_fail_before_any_tracker(monkeypatch, args):
    monkeypatch.setattr(cfg.metadata.tidal, "client_id", None)
    assert _run(monkeypatch, args).exit_code == 2


def test_deezer_unreadable_track_excludes_album(monkeypatch, stores, tmp_path):
    async def detail(self, url):
        return {"id": 13, "available": True, "tracks": {"data": [{"readable": False}]}}

    monkeypatch.setattr(deezer.Searcher, "get_json", DeezerBase.get_json)
    monkeypatch.setattr(DeezerBase, "get_json", detail)
    site = Pages([[], [ROW], [], [ROW]])
    result = _run(
        monkeypatch, ["-t", "OPS", "--start-page", "2", "--pages", "3", "--store", "deezer", "--no-cache"], OPS=site
    )
    assert result.exit_code == 0
    assert "0 of 1" in result.output
    assert stores == [("Deezer", "Björk Post")]
    assert [query["page"] for _, query in site.sent[1:]] == ["2", "3"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "error", "message": "failed", "albums": {"items": []}},
        {"error": "failed"},
        {},
        {"albums": {"items": {}}},
        {"albums": {"items": [{}]}},
    ],
)
def test_qobuz_failures_are_not_cached_as_empty_searches(monkeypatch, stores, tmp_path, bad):
    answers = iter([bad, {"albums": {"items": []}}])

    async def get_json(*args, **kwargs):
        stores.append("Qobuz")
        return next(answers)

    monkeypatch.setattr(qobuz.Searcher, "get_json", get_json)
    args = ["-t", "RED", "--store", "Qobuz"]
    result = _run(monkeypatch, args, RED=Pages([[ROW]]))
    assert result.exit_code == 1 and "Incomplete search" in result.output
    assert not list(tmp_path.iterdir())
    for _ in range(2):
        assert _run(monkeypatch, args, RED=Pages([[ROW]])).exit_code == 0
    assert stores == ["Qobuz", "Qobuz"]


def test_failed_store_stops_and_successful_answers_are_cached(monkeypatch, stores):
    async def failure(*args, **kwargs):
        stores.append(("Qobuz", "error"))
        raise ScrapeError("refused")

    monkeypatch.setattr(qobuz.Searcher, "get_json", failure)
    args = ["-t", "RED", "--store", "Qobuz", "--store", "Tidal"]
    result = _run(monkeypatch, args, RED=Pages([[ROW, dict(ROW, requestId=7, title="Other")]]))
    assert result.exit_code == 1
    assert "Incomplete search" in result.output and "listen.tidal.com" in result.output
    assert stores.count(("Qobuz", "error")) == 1
    stores.clear()
    _run(monkeypatch, args, RED=Pages([[ROW]]))
    assert stores == [("Qobuz", "error")]


def test_tidal_later_region_can_stream_and_a_partial_answer_is_not_persisted(monkeypatch, stores, tmp_path):
    monkeypatch.setattr(tidal, "COUNTRIES", ["GB", "NL", "DE"])

    async def region(self, query, cc, limit):
        stores.append(cc)
        if cc == "DE":
            raise ScrapeError("refused")
        ident = StreamingRelease("Björk", "Post", 1995, 11, "WEB", streamable=cc == "NL")
        return [(cc, "11", (ident, f"[{cc}] same album"))]

    monkeypatch.setattr(tidal.Searcher, "_search_releases_country", region)
    result = _run(
        monkeypatch, ["-t", "RED", "--store", "Tidal"], RED=Pages([[ROW, dict(ROW, requestId=7, title="Other")]])
    )
    assert "Tidal [DE]" in result.output and result.exit_code == 1
    assert "[NL] | https://listen.tidal.com/album/11" in result.output
    assert stores.count("DE") == 1 and stores.count("NL") == 2
    assert not list(tmp_path.iterdir())


def test_cache_expires_and_never_writes_to_a_library(monkeypatch, tmp_path, stores):
    with request_catalog.catalog_cache(True) as cache:
        cache["old"] = request_catalog.Entry(1, [])
    with request_catalog.catalog_cache(True) as cache:
        assert not cache
    path = tmp_path / "request-catalog.json"
    previous = path.read_bytes()
    monkeypatch.setattr(cfg.directory, "library_dirs", [str(tmp_path)])
    with request_catalog.catalog_cache(True) as cache:
        cache["new"] = request_catalog.Entry(2, [])
    assert path.read_bytes() == previous


def test_multiple_performers_can_match_a_compilation_byline():
    item = Request("RED", "url", ("Eidolon", "Flux", "iO", "Nerve Agent"), "Aphelion One (Slow Beats)", 1996, 1, "FLAC")
    assert item.query == "Aphelion One (Slow Beats)"
    album = StreamingRelease("Various Artists - Clan Analogue", "Aphelion One: Slow Beats", 1996, 14, "WEB")
    assert confidence(item, album) == (1, "check compilation")
    assert confidence(Request("RED", "url", ("Flux",), item.title, 1996, 1, "FLAC"), album)[0] == 0
