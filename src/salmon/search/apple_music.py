import re
from itertools import zip_longest

import anyio

from salmon import cfg
from salmon.common import parse_copyright
from salmon.errors import ScrapeError
from salmon.search.base import IdentData, SearchMixin, say_part_failed
from salmon.sources import AppleMusicBase


class Searcher(AppleMusicBase, SearchMixin):
    async def search_releases(self, searchstr, limit):
        # Group langs by storefront — search once per storefront
        sf_langs = _get_storefronts_and_langs()
        per_sf: dict[str, list] = {}

        async def _search_one(sf: str) -> None:
            try:
                resp = await self.get_json(
                    self.search_url,
                    params={
                        "media": "music",
                        "entity": "album",
                        "limit": min(limit, 25),
                        "term": searchstr,
                        "country": sf,
                    },
                )
            except Exception as e:
                say_part_failed(f"Apple Music: storefront {sf}", e)
                return

            per_sf[sf] = [self._result(sf, rls["collectionId"], rls) for rls in resp.get("results", [])]

        async with anyio.create_task_group() as tg:
            for sf in sf_langs:
                tg.start_soon(_search_one, sf)

        if not per_sf:
            raise ScrapeError("Apple Music: every storefront failed.")

        # iTunes can omit an album that Apple Music lists. Skip failed storefronts and avoid
        # bootstrapping the catalog at all when the original search found releases.
        if not any(per_sf.values()):
            await self._catalog_fallback(per_sf, searchstr, limit)

        # Interleave by rank across storefronts, then expand each result to all
        # configured langs for that storefront
        releases: dict = {}
        sf_order = list(sf_langs.keys())
        for rank in zip_longest(*[per_sf.get(sf, []) for sf in sf_order]):
            for entry in rank:
                if entry is None:
                    continue
                sf, collection_id, base_result = entry
                ident, _ = base_result
                for lang in sf_langs[sf]:
                    _, (explicit, clean, edition) = base_result
                    releases[(sf, lang, collection_id)] = (
                        ident,
                        self.format_result(
                            ident.artist,
                            ident.album,
                            edition,
                            track_count=ident.track_count,
                            country_code=f"{sf}:{lang}",
                            explicit=explicit,
                            clean=clean,
                        ),
                    )

        return "Apple Music", releases

    def _result(self, sf, collection_id, fields):
        """One iTunes collection or Apple Music album, in the same form for ranking and selection."""
        title = fields.get("collectionName") or fields.get("name", "")
        year_match = re.search(r"(\d{4})", (fields.get("releaseDate") or "")[:10])
        year = int(year_match[1]) if year_match else None
        label = fields.get("recordLabel") or parse_copyright(fields.get("copyright"))
        rating = fields.get("collectionExplicitness") or fields.get("contentRating")
        ident = IdentData(fields.get("artistName", ""), title, year, fields.get("trackCount"), "WEB")
        return (
            sf,
            collection_id,
            (ident, (rating == "explicit", rating in {"clean", "cleaned"}, self.edition(year, label))),
        )

    async def _catalog_fallback(self, per_sf: dict[str, list], term: str, limit: int) -> None:
        """One catalog search per answering storefront, sharing the header bootstrap across languages."""
        try:
            headers = await self._catalog_headers()
        except ScrapeError as exc:
            say_part_failed("Apple Music: catalog search", exc)
            return

        async def search(sf: str) -> None:
            try:
                response = await self.get_json(
                    f"{self.url}/v1/catalog/{sf}/search",
                    params={"term": term, "types": "albums", "limit": min(limit, 25)},
                    headers=headers,
                )
                albums = response["results"].get("albums", {}).get("data", [])
                per_sf[sf] = [self._result(sf, int(item["id"]), item["attributes"]) for item in albums]
            except (ScrapeError, KeyError, TypeError, ValueError, AttributeError) as exc:
                reason = exc if isinstance(exc, ScrapeError) else "invalid album data"
                say_part_failed(f"Apple Music: catalog {sf}", reason)

        async with anyio.create_task_group() as group:
            for sf in per_sf:
                group.start_soon(search, sf)


def _get_storefronts_and_langs() -> dict[str, list[str]]:
    """Return ordered dict of storefront -> [lang, ...] from config.

    Preserves the order storefronts first appear, and the order of langs
    within each storefront.
    """
    result: dict[str, list[str]] = {}
    for entry in cfg.metadata.apple_music.storefronts:
        if ":" in entry:
            sf, lang = entry.split(":", 1)
        else:
            sf, lang = entry, "en-US"
        sf, lang = sf.strip(), lang.strip()
        if sf not in result:
            result[sf] = []
        if lang not in result[sf]:
            result[sf].append(lang)
    return result or {"us": ["en-US"]}
