"""Film and soundtrack categories used to interpret store credits."""

from salmon.common.strings import comparable
from salmon.tagger.album_credits import CatalogRelease

_SCORE_GENRES = {"soundtrack", "soundtracks", "filmscore", "filmscores", "originalsoundtrack"}


def soundtrack_genre(genres) -> bool:
    """A specific score genre, as opposed to a parent category such as Films/Games."""
    if isinstance(genres, str):
        return comparable(genres) in _SCORE_GENRES
    return any(comparable(g) in _SCORE_GENRES for g in genres)


def merged_store_genres(source, release, film_score):
    """Keep the primary Apple category on a confirmed film score. Other stores and files supply styles independently."""
    genres = release["genres"]
    if (
        source == "Apple Music"
        and film_score
        and isinstance(release, CatalogRelease)
        and release["rls_type"] == "Soundtrack"
        and soundtrack_genre([release.primary_genre])
    ):
        return [g for g in genres if soundtrack_genre(g)]
    return genres
