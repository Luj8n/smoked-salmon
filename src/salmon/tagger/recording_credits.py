"""Resolve duplicate performer spellings on one recording, without creating release-wide artist aliases."""

import re
from collections import defaultdict

from salmon.common.strings import comparable, names_no_artist
from salmon.tagger.pairing import norm_isrc


def _variant(written, preferred):
    """Only a displaced article or a doubled letter in an otherwise identical multi-word name."""
    if (
        preferred.casefold().startswith("the ")
        and written.casefold().endswith(" the")
        and comparable(preferred[4:]) == comparable(written[:-4])
    ):
        return "trailing article"
    short, long = sorted((comparable(written), comparable(preferred)), key=len)
    if (
        len(short) >= 8
        and len(long) == len(short) + 1
        and len(written.split()) == len(preferred.split()) > 1
        and any(long[:i] + long[i + 1 :] == short for i in range(1, len(long)) if long[i] == long[i - 1])
    ):
        return "doubled letter"
    return None


def _recording_match(by_store):
    """Two independent stores must agree on one lead. Two regions of one store get one vote."""
    names = {name for credits in by_store.values() for name, _ in credits}
    if len(names) != 2:
        return None
    votes = {name: sum(credits == {(name, "main")} for credits in by_store.values()) for name in names}
    other, preferred = sorted(names, key=votes.__getitem__)
    if votes[preferred] < 2 or votes[other] >= 2:
        return None
    reason = _variant(other, preferred)
    if not reason:
        return None
    # A store crediting both names may be listing two different people. Only the inverted article is
    # also seen beside the ordinary spelling in a single store's performer metadata.
    if reason != "trailing article" and any(len(credits) > 1 for credits in by_store.values()):
        return None
    return other, preferred, reason


def recording_matches(rows):
    """Index store credits by recording before the merge mutates them. Ignore missing and malformed codes."""
    recordings = defaultdict(lambda: defaultdict(set))
    for store, isrc, artists in rows:
        code = norm_isrc(isrc) if isinstance(isrc, str) else ""
        if not re.fullmatch(r"[A-Z]{2}[A-Z0-9]{3}[0-9]{7}", code):
            continue
        for name, role in artists:
            if role in {"main", "guest"} and not names_no_artist(name):
                recordings[code][store].add((name.strip(), role))
    return {code: match for code, stores in recordings.items() if (match := _recording_match(stores))}


def store_matches(picks):
    return recording_matches(
        (store, track.get("isrc"), track["artists"])
        for store, release in picks
        for disc in release["tracks"].values()
        for track in disc.values()
    )


def duplicate_on_track(track, matches):
    """Both spellings must occur here and the supported main must survive. Never reassign another role."""
    isrc = track.get("isrc")
    match = matches.get(norm_isrc(isrc)) if matches and isinstance(isrc, str) else None
    if not match:
        return None
    other, preferred, reason = match
    credits = track["artists"]
    roles = {role for name, role in credits if name == other}
    if (preferred, "main") in credits and roles and roles <= {"main", "guest"}:
        return other, preferred, reason
    return None
