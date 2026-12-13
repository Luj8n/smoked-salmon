"""Reconcile plain file ARTIST tags with store roles after resolving names and aliases."""

from collections.abc import Collection, Sequence

import msgspec

from salmon.common.credits import Claim, Credit, Role, Source
from salmon.tagger.sources import METASOURCES


def prefer_store_roles(claims: Sequence[Claim], kept: Collection[Credit]) -> list[Claim]:
    """The first store stating a role for a file artist can identify them as guest, remixer, composer or conductor.

    Keep additional credits, explicit guests, unlisted artists and artists remixing their own work.
    A guess from a store that distinguishes guesses from credits cannot displace the file's main.
    """
    roles: dict[str, set[Role]] = {}
    first: dict[str, Source] = {}
    # Tidal infers guest from the album byline. Never let that hide a stated track co-lead.
    for claim in sorted(claims, key=lambda credit: credit.assumed):
        if claim.source == "files" or claim.role not in {"main", "guest", "composer", "conductor", "remixer"}:
            continue
        if claim.assumed and METASOURCES[claim.source].Scraper.states_credits:
            continue
        if first.setdefault(claim.name, claim.source) == claim.source:
            roles.setdefault(claim.name, set()).add(claim.role)

    mains = {name for name, role in kept if role == "main"}
    plain = {c.name for c in claims if c.source == "files" and c.role == "main"}
    plain -= {c.name for c in claims if c.source == "files" and c.role == "guest"}
    corrected = {name for name in plain if name in roles and "main" not in roles[name]}
    if not mains - corrected:
        corrected.clear()

    result = []
    for claim in claims:
        if claim.role is None or (claim.name, claim.role) not in kept:
            continue
        if claim.name in corrected and claim.role == "main":
            # Keep the file claim for reporting a dispute when the preferred store states a guest.
            if (
                claim.source != "files"
                or (claim.name, "guest") not in kept
                or "guest" not in roles[claim.name]
                or not METASOURCES[first[claim.name]].Scraper.states_credits
            ):
                continue
            claim = msgspec.structs.replace(claim, assumed=True)
        result.append(claim)
    return result
