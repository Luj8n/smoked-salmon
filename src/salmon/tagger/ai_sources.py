"""Album-level evidence from the store releases the user selected for this metadata pick."""

import json
import re
from copy import deepcopy
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from salmon.sources import AppleMusicBase, QobuzBase
from salmon.tagger.album_credits import CatalogRelease
from salmon.tagger.sources import without_tracking
from salmon.tagger.sources.qobuz import PUBLIC_PAGE


class ScrapedMetadata(dict[str, Any]):
    """Combined metadata with its separate store records available to review.

    The records live outside the dictionary keys so neither tags nor serialized release metadata include them.
    """

    def __init__(self, metadata: dict[str, Any], store_records: list[dict[str, Any]]) -> None:
        super().__init__(metadata)
        self.store_records = store_records


def store_record(store: str, release: dict[str, Any]) -> dict[str, Any]:
    """Snapshot the store parser's album fields before merging them with file tags or another edition."""
    fields = (
        "url",
        "title",
        "artists",
        "label",
        "catno",
        "upc",
        "date",
        "group_year",
        "year",
        "edition_title",
        "rls_type",
        "genres",
    )
    record = {
        "store": store,
        **{key: deepcopy(release[key]) for key in fields if release.get(key) is not None},
        "track_count": sum(len(disc) for disc in release["tracks"].values()),
    }
    if isinstance(release, CatalogRelease) and release.album_mains:
        record["album_mains"] = list(release.album_mains)
    if isinstance(release, CatalogRelease) and isinstance(release.catalog_url, str):
        page = without_tracking(release.catalog_url)
        identity = catalog_identity(record.get("url"))
        if identity and _full_listing(page) and catalog_identity(page) == identity:
            record["catalog_url"] = page
    return record


def normalize_evidence_url(url: str | None) -> str | None:
    if not isinstance(url, str):
        return None

    trimmed = url.strip()
    if not trimmed:
        return None

    try:
        parts = urlsplit(trimmed)
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        return None

    path = parts.path or ""
    if path != "/":
        path = path.rstrip("/")
    # A query can identify the release. Drop only marketing parameters and keep the original encoding.
    query = "&".join(
        part for part in parts.query.split("&") if not re.match(r"^utm(?:_[^=]*)?(?:=|$)", part, re.IGNORECASE)
    )
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def catalog_identity(url: str | None) -> tuple[str, str] | None:
    """Store and exact album ID, across player links, short links and regional listings."""
    if not url:
        return None
    if match := QobuzBase.regex.match(url):
        return "qobuz.com", match[1]
    if match := AppleMusicBase.regex.match(url):
        album_id = match[3].rstrip("/")
        if album_id.isascii() and album_id.isdecimal():
            return "music.apple.com", album_id
    return None


def _full_listing(url: str) -> bool:
    """A public store page with a title slug, never an API endpoint, player or redirect placeholder."""
    return bool(
        re.fullmatch(
            r"https://(?:www\.qobuz\.com/(?:[a-z]{2}-[a-z]{2}/)?|music\.apple\.com/[a-z]{2}/)"
            r"album/(?!-/)[\w%.-]+/[A-Za-z0-9]+/?",
            url,
        )
    )


def catalog_guidance(metadata: dict[str, Any], source_url: str) -> list[str]:
    """Help the browser find this album even when the short link fails or redirects by country."""
    identity = catalog_identity(source_url)
    if not identity:
        return ["Open that exact page first before doing any search."]
    domain, album_id = identity
    records = metadata.store_records if isinstance(metadata, ScrapedMetadata) else []
    record = next((r for r in records if catalog_identity(r.get("url")) == identity), {})
    release = record or metadata
    source = without_tracking(source_url)
    page = source if _full_listing(source) else record.get("catalog_url")
    artist = next((name for name, role in release.get("artists", []) if role == "main"), "")
    query = " ".join(f"site:{domain} {artist} {release.get('title') or ''}".split())
    lines = [f"Open this public album page first: {page}"] if page else []
    lines.append(
        ("If unavailable, search" if page else "Skip the redirect or player link and search")
        + f" for {json.dumps(query, ensure_ascii=False)}. Open a result with the exact album ID {album_id}."
    )
    if domain == "qobuz.com" and not page:
        lines.append("Last resort, Qobuz public catalog page: " + PUBLIC_PAGE.format(album_id=album_id))
    return lines
