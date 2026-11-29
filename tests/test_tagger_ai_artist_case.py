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
