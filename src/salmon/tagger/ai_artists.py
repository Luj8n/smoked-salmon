"""Artist credit spellings in the AI review, including case differences between selected stores."""

from collections import defaultdict
from typing import Any

from salmon.constants import ARTIST_IMPORTANCES
from salmon.tagger.ai_sources import ScrapedMetadata


def artist_entries(values: Any) -> list[dict[str, str]]:
    if not values:
        return []

    deduped: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for value in values:
        if isinstance(value, dict):
            name = value.get("name")
            role = value.get("role")
        elif isinstance(value, (list, tuple)) and len(value) >= 2:
            name, role = value[0], value[1]
        else:
            continue

        if not isinstance(name, str) or not isinstance(role, str):
            continue
        normalized_name = name.strip()
        normalized_role = role.strip().lower()
        if not normalized_name or normalized_role not in ARTIST_IMPORTANCES:
            continue

        signature = (normalized_name, normalized_role)
        if signature in seen:
            continue
        seen.add(signature)
        deduped.append({"name": normalized_name, "role": normalized_role})

    return deduped


def _spellings(credits):
    by_name = defaultdict(set)
    for entry in artist_entries(credits):
        name = entry["name"]
        by_name[name.casefold()].add(name)
    return by_name


def _store_credits(metadata):
    if isinstance(metadata, ScrapedMetadata):
        for record in metadata.store_records:
            yield record["store"], record.get("artists", [])


def artist_case_conflicts(metadata, tag_baseline):
    """Different spellings by source for names already credited on the release."""
    current = _spellings(metadata.get("artists"))
    sources = [("Current metadata", metadata.get("artists")), ("File tags", tag_baseline.get("artists"))]
    observed = defaultdict(dict)
    for source, credits in [*sources, *_store_credits(metadata)]:
        for entry in artist_entries(credits):
            name = entry["name"]
            key = name.casefold()
            if key in current:
                bylines = observed[key].setdefault(name, [])
                if source not in bylines:
                    bylines.append(source)
    return [variants for variants in observed.values() if len(variants) > 1]


def case_changes(before, after):
    """Unambiguous changes in case of the same credited name. Alias and role edits are separate."""
    old, new = _spellings(before), _spellings(after)
    return {
        key: (next(iter(names)), next(iter(new[key])))
        for key, names in old.items()
        if len(names) == 1 and key in new and len(new[key]) == 1 and names != new[key]
    }


def guard_artist_case(metadata, review, opened_artist_citations):
    proposed = review.get("metadata")
    if not isinstance(proposed, dict):
        return []
    changes = case_changes(metadata.get("artists"), proposed.get("artists"))
    if not changes:
        return []

    # Only the artist credit is evidence here. A label, title or copyright can have its own typography.
    supported = {entry["name"] for _, credits in _store_credits(metadata) for entry in artist_entries(credits)}
    for citation in opened_artist_citations:
        for claim in citation["supports"]:
            if isinstance(claim, str):
                field, _, name = claim.partition(":")
                if field.strip().lower() == "artists":
                    supported.add(name.strip())

    rejected = {new: old for old, new in changes.values() if new not in supported}
    if not rejected:
        return []
    entries = artist_entries(proposed["artists"])
    for entry in entries:
        entry["name"] = rejected.get(entry["name"], entry["name"])
    proposed["artists"] = entries
    return [
        f"Kept artist spelling {old!r}: no selected store credit or opened artist citation spells it {new!r}."
        for new, old in rejected.items()
    ]
