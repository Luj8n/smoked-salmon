from copy import deepcopy
from unittest.mock import AsyncMock

import anyio
import pytest
from helpers.tagger_ai_review import make_metadata, make_review

from salmon import cfg
from salmon.tagger import ai_review
from salmon.tagger.ai_artists import artist_case_conflicts
from salmon.tagger.ai_review import (
    _apply_ai_review_guardrails,
    _format_prompt,
    apply_ai_metadata_result,
    build_ai_review_diff,
)
from salmon.tagger.ai_sources import ScrapedMetadata
from salmon.tagger.retagger import collect_album_data, create_artists_list


def release(spelling, *stores):
    metadata = make_metadata()
    metadata["artists"] = [(spelling, "main")]
    for track in metadata["tracks"]["1"].values():
        track["artists"] = [(spelling, "main")]
    records = [{"store": store, "artists": [(name, "main")]} for store, name in stores]
    return ScrapedMetadata(metadata, records)


def review_spelling(metadata, spelling, *, claim=None, opened=False):
    review = make_review(artists=[{"name": spelling, "role": "main"}])
    url = "https://artist.example/releases/this-release"
    if claim:
        review["citations"] = [{"title": "Artist release", "url": url, "supports": [claim]}]
    review["_opened_page_urls"] = [url] if opened else []
    guarded, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    return apply_ai_metadata_result(metadata, guarded), warnings


def test_conflicting_bylines_reach_the_reviewer_without_choosing_a_winner():
    metadata = release("Quillmoth", ("Qobuz", "Quillmoth"), ("Apple Music", "QUILLMOTH"))
    baseline = {"artists": [{"name": "Quillmoth", "role": "main"}]}
    assert artist_case_conflicts(metadata, baseline) == [
        {
            "Quillmoth": ["Current metadata", "File tags", "Qobuz"],
            "QUILLMOTH": ["Apple Music"],
        }
    ]
    prompt = _format_prompt(metadata, baseline, None, None, web_available=False)
    assert "Conflicting artist bylines" in prompt and '"QUILLMOTH": ["Apple Music"]' in prompt
    unchanged, warnings = review_spelling(metadata, "Quillmoth")
    assert unchanged["artists"] == metadata["artists"] and not warnings


@pytest.mark.parametrize(
    ("old", "new"), [("Quillmoth", "QUILLMOTH"), ("FERNLOOM", "fernloom"), ("Moss-Dial", "mOsS-dIaL")]
)
def test_supported_casing_reaches_album_and_track_tags(old, new):
    metadata = release(old, ("Selected store", new))
    metadata["tracks"]["1"]["2"]["artists"] = [("Another Artist", "main"), (old, "remixer")]
    metadata["tracks"]["1"]["2"]["credited_remixers"] = [old]
    original = deepcopy(metadata)
    review = make_review(artists=[{"name": new, "role": "main"}])
    assert any("applies to matching track credits" in line for line in build_ai_review_diff(metadata, review))
    result, warnings = review_spelling(metadata, new)
    assert not warnings and metadata == original
    assert collect_album_data(result)["albumartist"] == new
    assert create_artists_list(result["tracks"]["1"]["1"]["artists"]) == [new]
    assert result["tracks"]["1"]["2"]["artists"] == [("Another Artist", "main"), (new, "remixer")]
    assert result["tracks"]["1"]["2"]["credited_remixers"] == [new]


@pytest.mark.parametrize(
    ("claim", "opened", "allowed"),
    [
        ("artists: QUILLMOTH", True, True),
        ("artists: QUILLMOTH", False, False),
        ("label: QUILLMOTH", True, False),
        ("artists: Quillmoth", True, False),
        ("artists: Another Artist", True, False),
    ],
)
def test_web_evidence_must_credit_the_specific_artist_spelling(claim, opened, allowed):
    metadata = release("Quillmoth", ("Qobuz", "Quillmoth"))
    metadata.store_records[0]["label"] = "QUILLMOTH"
    result, warnings = review_spelling(metadata, "QUILLMOTH", claim=claim, opened=opened)
    expected = [("QUILLMOTH" if allowed else "Quillmoth", "main")]
    assert result["artists"] == result["tracks"]["1"]["1"]["artists"] == expected
    assert bool(warnings) is not allowed


def test_review_shows_competing_store_spellings_even_when_model_keeps_artist(monkeypatch, capsys):
    metadata = release("Quillmoth", ("Qobuz", "Quillmoth"), ("Apple Music", "QUILLMOTH"))
    review = make_review(artists=[{"name": "Quillmoth", "role": "main"}])
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", True)
    monkeypatch.setattr(ai_review, "_request_ai_review", AsyncMock(return_value=(review, None)))

    async def run():
        return await ai_review.review_metadata_with_ai(
            metadata, metadata, None, lambda _: None, AsyncMock(), skip_initial_review=True, apply_suggestions=True
        )

    result = anyio.run(run)
    assert (
        "Artist spellings: Quillmoth (Current metadata, File tags, Qobuz) / QUILLMOTH (Apple Music)"
        in capsys.readouterr().out
    )
    assert result["artists"] == result["tracks"]["1"]["1"]["artists"] == [("Quillmoth", "main")]


def test_alias_rejection_keeps_original_position_and_verified_case_change():
    metadata = ScrapedMetadata(
        make_metadata(), [{"store": "Deezer", "artists": [("wowflower", "guest"), ("Minor Leagues", "main")]}]
    )
    metadata["artists"] = [
        ("Lead", "main"),
        ("Wowflower", "guest"),
        ("Minor leagues", "guest"),
        ("Kyle McEvoy", "guest"),
    ]
    metadata["tracks"]["1"]["1"]["artists"] = [("Wowflower", "main"), ("Minor leagues", "main")]
    review = make_review(
        artists=[
            {"name": name, "role": role}
            for name, role in [
                ("Lead", "main"),
                ("wowflower", "guest"),
                ("The Minor Leagues", "guest"),
                ("Kyle McEvoy", "guest"),
            ]
        ]
    )
    review["citations"] = [{"url": "https://example.com/release", "supports": ["artists: The Minor Leagues [guest]"]}]
    review["_opened_page_urls"] = ["https://example.com/release"]
    guarded, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    updated = apply_ai_metadata_result(metadata, guarded)
    assert updated["artists"] == [
        ("Lead", "main"),
        ("wowflower", "guest"),
        ("Minor leagues", "guest"),
        ("Kyle McEvoy", "guest"),
    ]
    assert updated["tracks"]["1"]["1"]["artists"] == [("wowflower", "main"), ("Minor leagues", "main")]
    assert any("possible alias" in message for message in warnings)
    assert build_ai_review_diff(metadata, guarded) == [
        "artists: Wowflower [guest] -> wowflower [guest] (spelling applies to matching track credits)"
    ]


@pytest.mark.parametrize(
    "opened,claim,allowed",
    [
        (False, "artists: New [guest]", False),
        (True, "artists", False),
        (True, "artists: New [main]", False),
        (True, "artists: New [guest]", True),
    ],
)
def test_addition_requires_exact_role_and_cannot_promote_another_guest(opened, claim, allowed):
    metadata = make_metadata()
    metadata["artists"].append(("Guest", "guest"))
    review = make_review(
        artists=[
            {"name": "Example Artist", "role": "main"},
            {"name": "Guest", "role": "main"},
            {"name": "New", "role": "guest"},
        ]
    )
    url = "https://example.com/release"
    review["citations"] = [{"url": url, "supports": [claim]}]
    review["_opened_page_urls"] = [url] if opened else []
    guarded, _ = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    assert apply_ai_metadata_result(metadata, guarded)["artists"] == metadata["artists"] + (
        [("New", "guest")] if allowed else []
    )


def test_track_main_is_not_evidence_for_album_promotion():
    metadata = ScrapedMetadata(
        make_metadata(), [{"store": "Deezer", "artists": [("Guest", "main")], "album_mains": ["Example Artist"]}]
    )
    metadata["artists"].append(("Guest", "guest"))
    review = make_review(artists=[{"name": "Example Artist", "role": "main"}, {"name": "Guest", "role": "main"}])
    guarded, _ = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    assert apply_ai_metadata_result(metadata, guarded)["artists"] == metadata["artists"]
    metadata.store_records[0]["album_mains"].append("Guest")
    guarded, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    assert not warnings
    assert build_ai_review_diff(metadata, guarded) == ["artists: Guest [guest] -> Guest [main]"]


def test_apple_display_byline_cannot_add_a_joint_artist_over_individual_credits():
    from salmon.tagger.sources.apple_music import Scraper

    byline = Scraper().parse_album_mains({"album": {"artistName": "Alice & Bob"}})
    metadata = ScrapedMetadata(make_metadata(), [{"store": "Apple Music", "album_mains": byline}])
    metadata["artists"] = [("Alice", "main"), ("Bob", "main")]
    review = make_review(artists=[{"name": "Alice & Bob", "role": "main"}])
    guarded, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    assert warnings
    assert apply_ai_metadata_result(metadata, guarded)["artists"] == metadata["artists"]


def test_diff_shows_only_changed_roles_and_preserves_order_only_edits():
    metadata = make_metadata()
    metadata["artists"] = [("Lead", "main"), ("Co", "main"), ("Co", "guest")]
    review = make_review(artists=[{"name": "Lead", "role": "main"}, {"name": "Co", "role": "guest"}])
    assert build_ai_review_diff(metadata, review) == ["artists: Co [main], Co [guest] -> Co [guest]"]
    metadata["artists"] = [("Co", "guest"), ("Lead", "main")]
    assert build_ai_review_diff(metadata, review) == ["artists: new order Lead, Co"]


def test_new_main_and_guest_duplicate_is_blocked_even_with_both_claims():
    metadata = make_metadata()
    review = make_review(artists=[{"name": "Example Artist", "role": role} for role in ("main", "guest")])
    url = "https://example.com/release"
    review["citations"] = [
        {"url": url, "supports": ["artists: Example Artist [main]", "artists: Example Artist [guest]"]}
    ]
    review["_opened_page_urls"] = [url]
    guarded, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, None)
    assert warnings and build_ai_review_diff(metadata, guarded) == []
