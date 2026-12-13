"""Find catalog candidates for open music requests that accept WEB releases."""

import html
import re
from typing import Any

import asyncclick as click
import humanfriendly
import msgspec

from salmon import trackers
from salmon.common import commandgroup
from salmon.common.strings import (
    clean_name,
    comparable,
    has_visible_chars,
    names_no_artist,
    numeric_id,
    same_artist_key,
    split_type_marker,
)
from salmon.errors import RequestError
from salmon.search.base import StreamingRelease
from salmon.search.request_catalog import STORES, Album, Catalog, catalog_cache, enabled_stores


class Request(msgspec.Struct, frozen=True):
    code: str
    url: str
    artists: tuple[str, ...]
    title: str
    year: int | None
    bounty: int
    requirements: str

    @property
    def various(self) -> bool:
        """Use the same title-only search as the upload flow for a long list of main artists."""
        return len(self.artists) > 3 or any(names_no_artist(name) for name in self.artists)

    @property
    def query(self) -> str:
        title = split_type_marker(self.title, bare=False).title
        return title if self.various else f"{self.artists[0]} {title}"


def _text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = html.unescape(value)
    return clean_name(text) if has_visible_chars(text) else ""


def _choices(value: object) -> list[str]:
    parts = re.split(r"[,|/]", value) if isinstance(value, str) else value
    return [name for item in parts if (name := _text(item))] if isinstance(parts, list) else []


def _candidate(code: str, url: str, row: dict[str, Any], minimum: int) -> Request | None:
    """Only search open WEB requests. Do not send descriptions, tracker links or user details to stores."""
    if row.get("categoryName") != "Music" or row.get("isFilled") not in (False, 0, "0", "false", None):
        return None
    # RED uses a zero date for open requests. OPS sends null.
    if row.get("timeFilled") not in (None, "", "0000-00-00 00:00:00"):
        return None
    if numeric_id(row.get("torrentId")) or numeric_id(row.get("fillerId")):
        return None
    media = _choices(row.get("mediaList"))
    if not any(item.casefold() in {"web", "any", "all"} for item in media):
        return None
    bounty = numeric_id(row.get("totalBounty")) or numeric_id(row.get("bounty")) or 0
    title = _text(row.get("title"))
    if bounty < minimum or not title:
        return None
    groups = row.get("artists")
    if not isinstance(groups, list) or not groups or not isinstance(groups[0], list):
        return None
    artists = tuple(name for a in groups[0] if isinstance(a, dict) and (name := _text(a.get("name"))))
    if not artists:
        return None
    requirements = " / ".join(" or ".join(_choices(row.get(k))) or "?" for k in ("formatList", "bitrateList"))
    return Request(code, url, artists, title, numeric_id(row.get("year")) or None, bounty, requirements)


async def _fetch(code: str, start: int, pages: int, minimum: int) -> list[Request]:
    found: dict[int, Request] = {}
    site = trackers.get_class(code)()
    try:
        for page in range(start, start + pages):
            # Omit show_filled: OPS enables it whenever the parameter is present, even with the value "false".
            answer = await site.api_call("requests", {"page": page})
            rows = answer.get("results")
            if not isinstance(rows, list):
                raise RequestError(f"{code} returned no request list for page {page}.")
            if not rows or numeric_id(answer.get("currentPage", page)) != page:
                break
            for row in rows:
                if isinstance(row, dict) and (rid := numeric_id(row.get("requestId"))):
                    if item := _candidate(code, site.request_url(rid), row, minimum):
                        found[rid] = item
                    else:
                        found.pop(rid, None)
            if page >= (numeric_id(answer.get("pages")) or page):
                break
    finally:
        await site.close()
    return list(found.values())


def _title_key(title: str) -> str:
    text = split_type_marker(title, bare=False).title
    return comparable(text) or text.strip()


def confidence(request: Request, release: StreamingRelease) -> tuple[int, str]:
    """Rank by independent title, artist and year agreement. A catalog match still needs an edition check."""
    if release.streamable is False:
        return 0, "unavailable"
    if _title_key(request.title) != _title_key(release.album):
        return 0, "different title"
    artist = same_artist_key(release.artist)
    if request.various and names_no_artist(release.artist):
        return 1, "check compilation"
    if artist != same_artist_key(" ".join(request.artists)):
        if artist in {same_artist_key(a) for a in request.artists}:
            return 1, "check credits"
        return 0, "different artist"
    year = numeric_id(release.year)
    if not year or not request.year:
        return 2, "artist + title"
    if year != request.year:
        return 1, "check year"
    return 3, "artist + title + year"


async def _best(request: Request, store: str, albums: list[Album], catalog: Catalog) -> str | None:
    ranked = [(confidence(request, album.ident), album) for album in albums]
    if not ranked:
        return None
    (rank, reason), album = max(ranked, key=lambda pair: pair[0][0])
    if not rank:
        return None
    if store == "Deezer":
        checked = await catalog.check_deezer(album)
        if checked is None or checked.ident.streamable is False:
            return None
        album = checked
        _, reason = confidence(request, album.ident)
    ident = album.ident
    if ident.streamable is None:
        reason += " (catalog only)"
    year = f" ({ident.year})" if ident.year else ""
    count = f", {ident.track_count} tracks" if ident.track_count else ""
    region = f" [{album.region}]" if album.region else ""
    return f"{reason} | {_text(ident.artist)} – {_text(ident.album)}{year}{count}{region} | {album.url}"


async def _report(items: list[Request], catalog: Catalog) -> None:
    matches = 0
    for index, item in enumerate(sorted(items, key=lambda r: r.bounty, reverse=True), start=1):
        if index % 10 == 0:
            click.echo(f"Checking request {index} of {len(items)}…", err=True)
        results = await catalog.lookup(item.query)
        links = [
            f"  {store:<7} {link}"
            for store, albums in results.items()
            if (link := await _best(item, store, albums, catalog))
        ]
        if links:
            matches += 1
            bounty = humanfriendly.format_size(item.bounty, binary=True)
            year = f" ({item.year})" if item.year else ""
            click.secho(f"\n{item.code} | {bounty} | {', '.join(item.artists)} – {item.title}{year}", bold=True)
            click.echo(f"  {item.url} | {item.requirements}")
            click.echo("\n".join(links))
    click.echo(f"\n{matches} of {len(items)} open WEB requests matched. {catalog.hits} store lookups reused.")


def _minimum(value: str) -> int:
    if not re.fullmatch(r"\d+(?:\.\d+)?\s*(?:[kmgt]i?b|b)?", value.strip(), re.I):
        raise click.BadParameter("Use a bounty such as 500MB or 1.5GiB.")
    try:
        return humanfriendly.parse_size(value.strip(), binary=True)
    except (humanfriendly.InvalidSize, OverflowError):
        raise click.BadParameter("Use a bounty such as 500MB or 1.5GiB.") from None


@commandgroup.command()
@click.option("-t", "--tracker", "sites", multiple=True, required=True, help="RED or OPS. Repeat or use RED,OPS.")
@click.option("--pages", type=click.IntRange(1, 10), default=1, show_default=True, help="Page limit per tracker.")
@click.option("--start-page", type=click.IntRange(min=1), default=1, show_default=True)
@click.option(
    "--min-bounty",
    type=_minimum,
    metavar="SIZE",
    default="0",
    help="Minimum bounty in bytes or binary units, e.g. 1GB.",
)
@click.option(
    "--store",
    "stores",
    type=click.Choice(STORES, case_sensitive=False),
    multiple=True,
    help="Only search this store. Repeat to select several. Defaults to all enabled stores above.",
)
@click.option("--no-cache", is_flag=True, help="Neither read nor save the 24-hour store cache.")
async def requests(
    sites: tuple[str, ...], pages: int, start_page: int, min_bounty: int, stores: tuple[str, ...], no_cache: bool
) -> None:
    """Match unfilled WEB requests to store catalogs, highest bounties first.

    Read only. Check the edition, regional availability and current request status before uploading.
    """
    try:
        codes = trackers.tracker_codes(sites)
    except trackers.UnknownTrackerError as error:
        raise click.BadParameter(str(error), param_hint="--tracker") from None
    if not codes or set(codes) - {"RED", "OPS"}:
        raise click.BadParameter("Choose RED or OPS.", param_hint="--tracker")
    active = enabled_stores(stores)
    items = []
    for code in codes:
        items.extend(await _fetch(code, start_page, pages, min_bounty))
    click.echo(f"Checking {len(items)} open WEB requests against {', '.join(active)}. Verify editions before filling.")
    with catalog_cache(not no_cache) as cache:
        catalog = Catalog(active, cache)
        await _report(items, catalog)
    failed = sorted(catalog.failed) + [f"Tidal [{cc}]" for cc in sorted(catalog.failed_regions)]
    if failed:
        raise click.ClickException(f"Incomplete search. Failed stores or regions: {', '.join(failed)}.")
