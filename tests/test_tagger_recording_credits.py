"""Compilation credits from different digital stores, joined only on the same recording."""

from copy import deepcopy

import pytest
from helpers.tagger_metadata_corrections import _scraped

from salmon import cfg
from salmon.tagger.ai_artists import guard_artist_changes
from salmon.tagger.ai_review import apply_ai_metadata_result, build_ai_review_diff
from salmon.tagger.ai_sources import ScrapedMetadata, store_records
from salmon.tagger.metadata import _combine_scraped

SHANNON = ("Shannon O'Neill", "main")
TYPO = ("Shannon O'Neil", "main")
FAMILY = ("The Family", "main")
INVERTED = ("Family The", "guest")


def _release(first=SHANNON, *, extra=(), code: str | None = "AUEP00500214"):
    data = _scraped([first, *extra], [FAMILY])
    data["rls_type"] = "Compilation"
    data["tracks"]["1"]["1"]["isrc"] = code
    data["tracks"]["1"]["2"]["isrc"] = "AUEP00500219"
    return data


def _picks():
    qobuz = _release()
    qobuz["tracks"]["1"]["2"]["artists"].append(INVERTED)
    return [("Qobuz", qobuz), ("Apple Music", _release()), ("Beatport", _release(TYPO))]


@pytest.mark.parametrize("ai", [False, True])
def test_aphelion_credit_fixes_reach_the_tracks_before_review(monkeypatch, ai):
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", ai)
    stores, picks = zip(*_picks(), strict=True)
    metadata = _combine_scraped(list(stores), list(picks), _release(), None)
    assert metadata["artists"] == [SHANNON, FAMILY]
    assert [t["artists"] for t in metadata["tracks"]["1"].values()] == [[SHANNON], [FAMILY]]


@pytest.mark.parametrize(
    "change", ["different recording", "no isrc", "same store", "co-credit", "tie", "different name"]
)
def test_spelling_alone_never_drops_an_artist(change):
    picks = _picks()
    other = TYPO
    if change == "different recording":
        picks[2] = ("Beatport", _release(TYPO, code="AUEP00500215"))
    elif change == "no isrc":
        picks[1] = ("Apple Music", _release(code=None))
    elif change == "same store":
        picks[1] = ("Qobuz", _release())
    elif change == "co-credit":
        picks.append(("Deezer", _release(extra=[TYPO])))
    elif change == "tie":
        picks.append(("Deezer", _release(TYPO)))
    else:
        other = ("Shannon O'Neal", "main")
        picks[2] = ("Beatport", _release(other))
    stores, releases = zip(*picks, strict=True)
    metadata = _combine_scraped(list(stores), list(releases), _release(), None)
    assert metadata["tracks"]["1"]["1"]["artists"] == [SHANNON, other]


def test_ai_removes_only_verified_duplicates_from_both_release_and_track():
    metadata = ScrapedMetadata(_release(extra=[TYPO]), store_records(_picks()))
    metadata["artists"] = [SHANNON, TYPO, FAMILY, INVERTED]
    metadata["tracks"]["1"]["2"]["artists"].append(INVERTED)
    original = deepcopy(metadata)
    review = {"metadata": {"artists": [SHANNON, FAMILY]}}
    assert not guard_artist_changes(metadata, review, [])
    assert "track" in " ".join(build_ai_review_diff(metadata, review))
    result = apply_ai_metadata_result(metadata, review)
    assert result["artists"] == [SHANNON, FAMILY]
    assert [t["artists"] for t in result["tracks"]["1"].values()] == [[SHANNON], [FAMILY]]
    assert original == metadata


def test_ai_cannot_drop_a_credit_also_used_on_another_recording():
    metadata = ScrapedMetadata(_release(extra=[TYPO]), store_records(_picks()))
    metadata["artists"] = [SHANNON, TYPO, FAMILY]
    metadata["tracks"]["1"]["2"]["artists"].append(TYPO)
    review = {"metadata": {"artists": [SHANNON, FAMILY]}}
    assert guard_artist_changes(metadata, review, [])
    assert apply_ai_metadata_result(metadata, review)["artists"] == metadata["artists"]
