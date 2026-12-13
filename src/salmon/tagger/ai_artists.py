"""Artist credit spellings in the AI review, including case differences between selected stores."""

from collections import defaultdict
from typing import Any

from salmon.common.strings import names_no_artist, same_artist_key
from salmon.constants import ARTIST_IMPORTANCES
from salmon.tagger.ai_sources import ScrapedMetadata
from salmon.tagger.recording_credits import duplicate_on_track, recording_matches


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


def _artist_evidence(metadata, citations):
    """Spellings may come from any artist credit. A track's main alone cannot prove an album role."""
    spellings = {entry["name"] for _, credits in _store_credits(metadata) for entry in artist_entries(credits)}
    roles = set()
    if isinstance(metadata, ScrapedMetadata):
        current = _spellings(metadata.get("artists"))
        for record in metadata.store_records:
            for name in record.get("album_mains", []):
                if names_no_artist(name):
                    continue
                spellings.add(name)
                # Apple's artistName is one display string even for a collaboration. It can
                # confirm a known artist's role, but cannot establish a new artist on its own.
                if record["store"] != "Apple Music" or name.casefold() in current:
                    roles.add((name, "main"))
    for citation in citations:
        for claim in citation["supports"]:
            if not isinstance(claim, str):
                continue
            field, _, value = claim.partition(":")
            if field.strip().lower() != "artists":
                continue
            name, _, suffix = value.strip().rpartition(" [")
            role = suffix.removesuffix("]").lower()
            if name and suffix.endswith("]") and (role in ARTIST_IMPORTANCES or role == "remove"):
                roles.add((name, role))
                if role != "remove":
                    spellings.add(name)
            else:
                spellings.add(value.strip())
    return spellings, roles


def _by_artist(entries):
    groups = defaultdict(list)
    for entry in entries:
        groups[entry["name"].casefold()].append(entry)
    return groups


def _supported_roles(before, after, evidence):
    """A main/guest replacement is one change. Losing an unrelated credit needs explicit removal evidence."""
    old = {entry["role"] for entry in before}
    new = {entry["role"] for entry in after}
    if {"main", "guest"} <= new and not {"main", "guest"} <= old:
        return False
    if not new:
        return all((entry["name"], "remove") in evidence for entry in before)
    name = after[0]["name"]
    needed = new - old
    if old - new:
        if old - new <= {"main", "guest"} and new & {"main", "guest"}:
            needed |= new & {"main", "guest"}
        elif (name, "remove") not in evidence:
            return False
    return all((name, role) in evidence for role in needed)


def _align_spellings(current, entries, spellings):
    warnings = []
    for key, (old, new) in case_changes(current, entries).items():
        if new not in spellings:
            warnings.append(
                f"Kept artist spelling {old!r}: no selected store credit or opened artist citation spells it {new!r}."
            )
        # Normalize both copies to the accepted spelling before comparing their roles.
        for entry in [*current, *entries]:
            if entry["name"].casefold() == key:
                entry["name"] = new if new in spellings else old
    return warnings


def _recorded_performers(records):
    for record in records:
        for row in record.get("track_credits", []):
            credits = [
                (name, role)
                for basis in ("stated", "inferred")
                for role, names in row.get(basis, {}).items()
                for name in names
            ]
            yield record["store"], row.get("isrc"), credits


def duplicate_removals(metadata, proposed):
    """Only allow removing a duplicate when the retained artist covers every affected track."""
    if not isinstance(metadata, ScrapedMetadata):
        return set()
    after = artist_entries(proposed)
    remaining = {e["name"].casefold() for e in after}
    mains = {e["name"].casefold() for e in after if e["role"] == "main"}
    before = _by_artist(artist_entries(metadata.get("artists")))
    removed = {key for key, entries in before.items() if {e["role"] for e in entries} <= {"main", "guest"}} - remaining
    if not removed:
        return set()
    matches = recording_matches(_recorded_performers(metadata.store_records))
    confirmed, blocked = set(), set()
    for disc in metadata.get("tracks", {}).values():
        for track in disc.values():
            affected = {name.casefold() for name, _ in track["artists"]} & removed
            if (match := duplicate_on_track(track, matches)) and match[1].casefold() in mains:
                confirmed.add(match[0].casefold())
                affected.discard(match[0].casefold())
            blocked.update(affected)
    return (confirmed & removed) - blocked


def guard_artist_changes(metadata, review, citations):
    proposed = review.get("metadata")
    if not isinstance(proposed, dict) or "artists" not in proposed:
        return []
    current = artist_entries(metadata.get("artists"))
    entries = artist_entries(proposed["artists"])
    spellings, roles = _artist_evidence(metadata, citations)
    warnings = _align_spellings(current, entries, spellings)
    duplicates = duplicate_removals(metadata, entries)
    roles.update((e["name"], "remove") for e in current if e["name"].casefold() in duplicates)
    # Compare roles after applying only verified spelling changes. A loose match can flag a possible
    # alias, but cannot authorize a rename, especially across a different artist's catalog.
    before, after = _by_artist(current), _by_artist(entries)
    known = {same_artist_key(entry["name"]): entry["name"] for entry in current}
    rejected = set()
    for key in dict.fromkeys([*before, *after]):
        old_entries, new_entries = before.get(key, []), after.get(key, [])
        name = (new_entries or old_entries)[0]["name"]
        alias = known.get(same_artist_key(name))
        if not old_entries and names_no_artist(name):
            warnings.append(f"Skipped compilation byline {name!r}. Keep individual track artists.")
        elif not old_entries and alias:
            rejected.add(alias.casefold())
            warnings.append(f"Skipped possible alias {name!r} of {alias!r}. Verify the credit manually.")
        elif len({e["name"] for e in new_entries + old_entries}) > 1:
            warnings.append(f"Skipped conflicting spellings for {name!r}.")
        elif _supported_roles(old_entries, new_entries, roles):
            known[same_artist_key(name)] = name
            continue
        else:
            warnings.append(f"Skipped credit change for {name!r}: missing evidence for this artist and role.")
        rejected.add(key)

    if rejected:
        # Keep the original positions when restoring credits. Appending them could change the lead.
        entries = [e for e in entries if e["name"].casefold() not in rejected]
        for position, entry in enumerate(current):
            if entry["name"].casefold() in rejected:
                entries.insert(position, entry)
    if any(e["role"] == "main" for e in current) and not any(e["role"] == "main" for e in entries):
        warnings.append("Kept existing credits because the proposed release has no main artist.")
        entries = current
    proposed["artists"] = entries
    return warnings


def artist_diff(before, after):
    """Show affected names and roles. Only a change in spelling also reaches the tracks."""

    def display(group):
        return ", ".join(f"{e['name']} [{e['role']}]" for e in group)

    old, new = artist_entries(before), artist_entries(after)
    previous, proposed = _by_artist(old), _by_artist(new)
    lines = []
    for key in dict.fromkeys([*previous, *proposed]):
        first, last = previous.get(key, []), proposed.get(key, [])
        if first == last:
            continue

        if not first:
            lines.append(f"artists: + {display(last)}")
        elif not last:
            lines.append(f"artists: - {display(first)}")
        else:
            note = " (spelling applies to matching track credits)" if case_changes(first, last) else ""
            lines.append(f"artists: {display(first)} -> {display(last)}{note}")
    common = previous.keys() & proposed.keys()
    if [key for key in previous if key in common] != [key for key in proposed if key in common] or (
        not lines and old != new
    ):
        lines.append("artists: new order " + ", ".join(e["name"] for e in new))
    return lines
