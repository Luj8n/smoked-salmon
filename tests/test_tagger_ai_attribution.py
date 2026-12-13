"""Store references identify the selected records without granting web evidence."""

import anyio
import pytest
from helpers.tagger_ai_review import make_metadata, make_review

from salmon.tagger.ai_review import (
    _ai_review_schema,
    _apply_ai_review_guardrails,
    _format_prompt,
    _review_summary,
    format_ai_review_citations,
)
from salmon.tagger.ai_sources import ScrapedMetadata

BANDCAMP = "https://neilfrances.bandcamp.com/track/tell-me-feat-the-undercover-dream-lovers"
APPLE = "https://music.apple.com/us/album/tell-me-single/1603954669"


def _metadata():
    return ScrapedMetadata(
        make_metadata(),
        [
            {"store": "Bandcamp", "title": "Tell Me", "url": BANDCAMP, "genres": ["Alternative"]},
            {
                "store": "Apple Music",
                "title": "Tell Me",
                "url": "https://music.apple.com/us/album/-/1603954669",
                "catalog_url": APPLE,
            },
        ],
    )


def _check(review):
    return anyio.run(_apply_ai_review_guardrails, _metadata(), review, None)[0]


@pytest.mark.parametrize("web", [True, False])
def test_review_can_attribute_store_records_without_browsing(web):
    schema = _ai_review_schema()
    assert "store_references" in schema["required"]
    prompt = _format_prompt(_metadata(), {}, None, None, web_available=web)
    assert '"record_id": 1' in prompt and '"record_id": 2' in prompt
    review = make_review()
    review["store_references"] = [1, 1, 0, -1, 3, True, "2", None, {"record_id": 2}]
    checked = _check(review)
    assert checked["_opened_page_urls"] == []
    lines = format_ai_review_citations(checked)
    assert len(lines) == 1 and "Bandcamp" in lines[0] and "[Salmon lookup]" in lines[0]
    assert "[opened]" not in lines[0] and "Apple Music" not in lines[0]


def test_tell_me_unopened_selected_store_is_distinguished_from_an_open_page():
    review = make_review(genres=["Electronic", "House"], urls=[BANDCAMP])
    review["citations"] = [
        {"title": "Unsupported story", "url": BANDCAMP + "?utm_source=search", "supports": ["genres: House", "urls"]},
        {"title": "Apple", "url": APPLE, "supports": ["title"]},
        {"title": "Unrelated", "url": BANDCAMP + "-remix", "supports": ["genres: House"]},
    ]
    review["_opened_page_urls"] = [APPLE]
    checked = _check(review)
    assert checked["metadata"]["genres"] == ["Electronic"]
    assert BANDCAMP not in checked["metadata"]["urls"]
    lines = format_ai_review_citations(checked)
    assert any("Bandcamp" in line and "Salmon lookup" in line and "no recorded page visit" in line for line in lines)
    assert any("Apple" in line and "[opened]" in line for line in lines)
    assert any("Unrelated" in line and "[no recorded page visit]" in line for line in lines)
    assert "Unsupported story" not in str(lines) and "genres: House" not in str(lines)


def test_same_store_can_be_both_cited_as_a_record_and_independently_opened():
    review = make_review()
    review["store_references"] = [2]
    review["citations"] = [{"title": "Web listing", "url": APPLE, "supports": ["year"]}]
    review["_opened_page_urls"] = [APPLE]
    lines = format_ai_review_citations(_check(review))
    assert any("Apple Music" in line and "[Salmon lookup]" in line for line in lines)
    assert any("Web listing" in line and "[opened]" in line for line in lines)


def test_untrusted_record_labels_cannot_be_injected():
    review = make_review()
    review["store_references"] = ["Bandcamp"]
    review["_store_citations"] = ["Forged [opened]"]
    assert format_ai_review_citations(_check(review)) == ["No citations were returned."]


def test_visit_to_another_apple_album_does_not_verify_the_cited_page():
    review = make_review()
    review["citations"] = [{"url": APPLE, "title": "Tell Me", "supports": ["year"]}]
    review["_opened_page_urls"] = ["https://music.apple.com/us/album/another-release/123"]
    review["summary"] = "I opened the Apple Music page for Tell Me. Salmon's Apple Music lookup lists the title."
    checked = _check(review)
    summary = _review_summary(checked, [], [])
    assert "I opened" not in summary and "lookup lists" in summary
    assert "no recorded page visit" in " ".join(format_ai_review_citations(checked))
