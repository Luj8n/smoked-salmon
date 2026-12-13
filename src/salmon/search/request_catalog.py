"""Store lookups for salmon requests. Never cache tracker rows or their fill status."""

import asyncio
import hashlib
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import asyncclick as click
import msgspec
from platformdirs import user_cache_path

from salmon import cfg, search
from salmon.common import handle_scrape_errors
from salmon.common.strings import numeric_id
from salmon.config import APPNAME
from salmon.errors import ScrapeError
from salmon.search.base import StreamingRelease
from salmon.sources.deezer import DeezerBase
from salmon.sources.musicbrainz import RateLimiter
from salmon.sources.qobuz import QobuzBase
from salmon.sources.tidal import credentials_configured

STORES = ("Qobuz", "Tidal", "Deezer")
LIMIT = 5
DAY = 24 * 60 * 60


def enabled_stores(selected: tuple[str, ...]) -> list[str]:
    """Resolve the stores before contacting a tracker, including the inactive Tidal that answers with an empty dict."""
    inactive = {}
    if not QobuzBase.configured():
        inactive["Qobuz"] = "set [metadata.qobuz] app_id and user_auth_token"
    if not credentials_configured() or not search.tidal.COUNTRIES:
        inactive["Tidal"] = "set [metadata.tidal] client_id, client_secret and at least one region"
    for store in cfg.upload.search.skipped_sources:
        inactive[store] = "listed in upload.search.skipped_sources"

    active = []
    for store in dict.fromkeys(selected or STORES):
        if store in inactive:
            if selected:
                raise click.UsageError(f"{store} is inactive ({inactive[store]}).")
            click.echo(f"Skipping {store} ({inactive[store]}).", err=True)
        else:
            active.append(store)
    if not active:
        raise click.UsageError("Enable at least one of Qobuz, Tidal or Deezer.")
    return active


class Album(msgspec.Struct, frozen=True):
    ident: StreamingRelease
    url: str
    region: str = ""


class Entry(msgspec.Struct, frozen=True):
    checked: int
    albums: list[Album]


def _read(path: Path) -> dict[str, Entry]:
    try:
        entries = msgspec.json.decode(path.read_bytes(), type=dict[str, Entry])
    except FileNotFoundError:
        return {}
    except (OSError, msgspec.DecodeError) as error:
        click.echo(f"Ignoring unreadable catalog cache ({error}).", err=True)
        return {}
    now = time.time()
    return {key: entry for key, entry in entries.items() if 0 <= now - entry.checked < DAY}


@contextmanager
def catalog_cache(persist: bool) -> Iterator[dict[str, Entry]]:
    """One bounded, atomically replaced file. Even without it two trackers can share a lookup."""
    path = user_cache_path(APPNAME) / "request-catalog.json"
    if persist and cfg.directory.protects(str(path)):
        click.echo("Catalog cache is in a protected library. Using memory only.", err=True)
        persist = False
    entries = _read(path) if persist else {}
    before = len(entries)
    yield entries
    if persist and len(entries) > before:
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=path.parent) as folder:
                temp = Path(folder) / path.name
                temp.write_bytes(msgspec.json.encode(dict(list(entries.items())[-2048:])))
                temp.replace(path)
        except OSError as error:
            click.echo(f"Could not save catalog cache ({error}).", err=True)


async def _deezer_album(album: Album) -> Album:
    """Deezer only reports availability on the album, not in search. Never follow track pagination."""
    rid = DeezerBase.parse_release_id(album.url)
    data = await DeezerBase().get_json(f"/album/{rid}")
    if str(data.get("id")) != rid or "error" in data:
        raise ScrapeError("Deezer did not return the requested album.")
    tracks = (data.get("tracks") or {}).get("data") or []
    count = numeric_id(data.get("nb_tracks")) or album.ident.track_count
    available = None
    if data.get("available") is False or any(t.get("readable") is False for t in tracks):
        available = False
    elif tracks and len(tracks) == count and all(t.get("readable") is True for t in tracks):
        available = True
    year = numeric_id((data.get("release_date") or "")[:4])
    ident = msgspec.structs.replace(album.ident, year=year, track_count=count, streamable=available)
    return Album(ident, album.url)


class Catalog:
    def __init__(self, stores: list[str], cache: dict[str, Entry]) -> None:
        self.stores = stores
        self.cache = cache
        self.failed: set[str] = set()
        self.failed_regions: set[str] = set()
        self.pace = RateLimiter(0.5)
        self.hits = 0

    def _failed(self, store: str) -> None:
        self.failed.add(store)
        click.echo(f"{store} failed. Skipping further calls to it this run.", err=True)

    async def check_deezer(self, album: Album) -> Album | None:
        key = album.url
        if key in self.cache and self.cache[key].albums:
            self.hits += 1
            return self.cache[key].albums[0]
        if "Deezer" in self.failed:
            return None
        async with self.pace.turn():
            checked = await handle_scrape_errors(_deezer_album(album))
        if checked is None:
            self._failed("Deezer")
        else:
            self.cache[key] = Entry(int(time.time()), [checked])
        return checked

    async def _search(self, store: str, query: str) -> list[Album]:
        # One query per store. Tidal must filter before it merges the regional answers.
        searcher = search.SEARCHSOURCES[store].Searcher()
        if isinstance(searcher, search.tidal.Searcher):
            _, releases = await searcher.search_releases(
                query, LIMIT, streamable_only=True, failed_regions=self.failed_regions
            )
        else:
            _, releases = await searcher.search_releases(query, LIMIT)
        if releases is None:
            raise ScrapeError(f"{store} is inactive.")
        return [
            Album(ident, searcher.format_url(rid, ident.album), rid[0] if isinstance(rid, tuple) else "")
            for rid, (ident, _) in releases.items()
        ]

    async def lookup(self, query: str) -> dict[str, list[Album]]:
        """Search the missing stores together, one album at a time. Never persist a partial regional answer."""
        keys = {
            store: hashlib.sha256(msgspec.json.encode((store, query, LIMIT, search.tidal.COUNTRIES))).hexdigest()
            for store in self.stores
        }
        found = {store: self.cache[key].albums for store, key in keys.items() if key in self.cache}
        self.hits += len(found)
        missing = [store for store in self.stores if store not in found and store not in self.failed]
        if missing:
            async with self.pace.turn():
                answers = await asyncio.gather(*(handle_scrape_errors(self._search(store, query)) for store in missing))
            for store, albums in zip(missing, answers, strict=True):
                if albums is None:
                    self._failed(store)
                    continue
                found[store] = albums
                if store != "Tidal" or not self.failed_regions:
                    self.cache[keys[store]] = Entry(int(time.time()), albums)
        return {store: found[store] for store in self.stores if store in found}
