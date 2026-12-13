"""Keep a store's album byline separate from the performers of each track."""

from typing import Any

from salmon.common.strings import names_no_artist, same_artist_key


class CatalogRelease(dict[str, Any]):
    """Store evidence that must stay outside the keys used for tags and uploads."""

    def __init__(
        self,
        release: dict[str, Any],
        catalog_url: str | None,
        album_mains: tuple[str, ...] = (),
        *,
        primary_genre: str | None = None,
    ):
        super().__init__(release)
        self.catalog_url = catalog_url
        self.album_mains = album_mains
        self.primary_genre = primary_genre
        self.reported_label = release.get("label")


def album_credits(artists, tracks, bylines):
    """Decide the release credits without changing a track. A rotating co-lead is a guest on the album."""
    if sum(role == "main" for _, role in artists) <= 1:
        return artists, "no additional track leads"
    if any(len(line) != 1 or names_no_artist(line[0]) for line in bylines):
        return artists, "joint or various artists byline"
    leads = {same_artist_key(line[0]) for line in bylines}
    if len(leads) != 1:
        return artists, "no unambiguous solo album byline"
    lead = leads.pop()
    mains = [{same_artist_key(n) for n, r in t["artists"] if r == "main"} for d in tracks.values() for t in d.values()]
    if not mains or set.intersection(*mains) != {lead}:
        return artists, "album byline differs from the shared track mains"
    names = {name for name, role in artists if role == "main" and same_artist_key(name) == lead}
    if len(names) != 1:
        return artists, "ambiguous spelling of the lead"
    artist = names.pop()
    credits = [(artist, "main")]
    for name, role in artists:
        if role in {"main", "guest"}:
            if name == artist:
                continue
            role = "guest"
        credits.append((name, role))
    return list(dict.fromkeys(credits)), "sole album artist is the only main on every track"
