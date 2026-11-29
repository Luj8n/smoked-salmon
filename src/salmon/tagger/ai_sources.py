"""Album-level evidence from the store releases the user selected for this metadata pick."""

from copy import deepcopy
from typing import Any

from salmon.sources.qobuz import QobuzBase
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
    return {
        "store": store,
        **{key: deepcopy(release[key]) for key in fields if release.get(key) is not None},
        "track_count": sum(len(disc) for disc in release["tracks"].values()),
    }


def qobuz_public_page(url: str) -> str | None:
    """Public catalog page for the same album ID as the selected player or store link."""
    match = QobuzBase.regex.match(url)
    if match:
        page = PUBLIC_PAGE.format(album_id=match[1])
        if page != url:
            return page
    return None
