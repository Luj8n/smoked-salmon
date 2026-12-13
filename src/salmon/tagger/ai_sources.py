"""Album and track evidence from the store releases the user selected for this metadata pick."""

import json
import re
from copy import deepcopy
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from salmon.common.redaction import redact_secrets
from salmon.common.strings import is_distrokid_placeholder
from salmon.sources import AppleMusicBase, QobuzBase
from salmon.tagger.album_credits import CatalogRelease
from salmon.tagger.sources import METASOURCES, without_tracking
from salmon.tagger.sources.qobuz import PUBLIC_PAGE

# Split the track evidence budget across stores so a large box set cannot crowd out later sources.
TRACK_CREDIT_CHARS = 48_000


class ScrapedMetadata(dict[str, Any]):
    """Combined metadata with its separate store records available to review.

    The records live outside the dictionary keys so neither tags nor serialized release metadata include them.
    """

    def __init__(
        self, metadata: dict[str, Any], store_records: list[dict[str, Any]], source_url: str | None = None
    ) -> None:
        super().__init__(metadata)
        self.store_records = store_records
        self.source_url = source_url


def _track_rows(store, tracks, budget):
    """Read only store-side credit fields, before the merge mutates tracks or removes assumption markers."""
    parser = METASOURCES.get(store)
    states_roles = parser is not None and parser.Scraper.states_credits
    for disc, items in tracks.items():
        for number, track in items.items():
            row: dict[str, Any] = {"position": f"{disc}.{number}", "title": track.get("title")}
            if track.get("isrc"):
                row["isrc"] = track["isrc"]
            guesses = track.get("assumed_artists", ())
            for name, role in track.get("artists", []):
                basis = "stated" if states_roles and (name, role) not in guesses else "inferred"
                row.setdefault(basis, {}).setdefault(role, []).append(name)
            budget -= len(json.dumps(row, ensure_ascii=False)) + 2
            if budget < 0:
                return
            yield row


def store_records(picks: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Snapshot each selected store separately, including a bounded read-only track list."""
    records = []
    for store, release in picks:
        record = store_record(store, release)
        rows = list(_track_rows(store, release["tracks"], TRACK_CREDIT_CHARS // len(picks)))
        record["track_credits"] = rows
        if omitted := record["track_count"] - len(rows):
            record["omitted_track_count"] = omitted
        records.append(record)
    return records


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
    if isinstance(release, CatalogRelease):
        if release.album_mains:
            record["album_mains"] = list(release.album_mains)
        if release.primary_genre:
            record["primary_genre"] = release.primary_genre
        if is_distrokid_placeholder(release.reported_label):
            record["distributor_placeholder"] = release.reported_label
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


def diagnostic_url(url: str) -> str:
    """Display a normalized page action without leaking search text or credentials in its query."""
    parts = urlsplit(url)
    query = parts.query
    if query and not re.fullmatch(r"(?:i|id|track_id|album_id)=[0-9]+", query):
        query = "[redacted]"
    return redact_secrets(parts._replace(query=query).geturl())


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
