"""Choose DATE for audio files without changing the release or tracker metadata."""

from datetime import date

from salmon.tagger.ai_sources import ScrapedMetadata, normalize_evidence_url
from salmon.tagger.metadata import _album_identity


def _full_date(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return value if parsed.isoformat() == value else None


def _confirmed_source_date(metadata: ScrapedMetadata, day: str) -> bool:
    """A starred source and an independent store can distinguish another year's listing from this edition."""
    source = normalize_evidence_url(metadata.source_url)
    if not source:
        return False
    identity = _album_identity(source)
    agreeing = [record for record in metadata.store_records if record.get("date") == day]
    return len({r["store"] for r in agreeing}) >= 2 and any(
        url == source or (identity is not None and _album_identity(url) == identity)
        for record in agreeing
        if (url := normalize_evidence_url(record.get("url")))
    )


def tag_date(metadata):
    """Use a complete, unambiguous date only when both final years describe the original release."""
    year = metadata["group_year"]
    if str(year) != str(metadata.get("year")):
        return year
    dates = [metadata.get("date")]
    if isinstance(metadata, ScrapedMetadata):
        dates.extend(record.get("date") for record in metadata.store_records)
    days = {day for value in dates if (day := _full_date(value)) and day[:4] == str(year)}
    if len(days) != 1:
        return year
    day = days.pop()
    for other in dates:
        if not isinstance(other, str) or not other or day.startswith(other):
            continue
        if other[:4] != str(year) and isinstance(metadata, ScrapedMetadata) and _confirmed_source_date(metadata, day):
            continue
        if _full_date(other) or len(other) in (4, 7):
            return year
    return day
