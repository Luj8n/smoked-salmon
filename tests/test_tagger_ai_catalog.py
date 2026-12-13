"""Find the selected release's public listing without changing the links that go into the upload."""

import json

import anyio
import pytest
from helpers.tagger_ai_review import make_metadata, make_review

from salmon import cfg
from salmon.tagger.ai_review import _apply_ai_review_guardrails, _format_prompt, format_ai_review_citations
from salmon.tagger.metadata import _combine_scraped
from salmon.tagger.sources import apple_music, qobuz

QOBUZ = "https://www.qobuz.com/album/-/jsa9b2h0t4no6"
SWEDEN = "https://www.qobuz.com/se-en/album/all-my-love-okaywill/jsa9b2h0t4no6"
APPLE = "https://music.apple.com/us/album/-/1859717728"
US = "https://music.apple.com/us/album/all-my-love-single/1859717728"


def _pick(monkeypatch, short, public):
    monkeypatch.setattr(cfg.upload.ai_review, "enabled", True)
    if short == QOBUZ:
        store, scraper = "Qobuz", qobuz.Scraper()
        data = {
            "url": public,
            "title": "All My Love",
            "artist": {"name": "okaywill"},
            "label": {"name": " Acrophase Records "},
            "genres_list": [],
            "tracks": {"items": [{"title": "All My Love"}]},
        }
    else:
        store, scraper = "Apple Music", apple_music.Scraper()
        data = {
            "album": {
                "url": public,
                "name": "All My Love - Single",
                "releaseDate": "2022-02-03",
                "recordLabel": " Acrophase Records ",
            },
            "tracks": [
                {
                    "type": "songs",
                    "attributes": {"name": "All My Love", "artistName": "okaywill", "trackNumber": 1, "discNumber": 1},
                }
            ],
        }

    async def fetch(*args, **kwargs):
        return data

    monkeypatch.setattr(scraper, "fetch_data", fetch)
    release = anyio.run(scraper.scrape_release, short)
    assert release["label"] == "Acrophase Records"
    assert release["url"] == short
    assert "private-token" not in json.dumps(release)
    base = make_metadata()
    base["label"] = None
    return _combine_scraped([store], [release], base, short)


@pytest.mark.parametrize(("short", "public"), [(QOBUZ, SWEDEN), (APPLE, US)])
def test_review_can_open_store_link_without_adding_it_to_the_upload(monkeypatch, short, public):
    picked = _pick(monkeypatch, short, public + "?private-token=secret#fragment")
    prompt = _format_prompt(picked, {}, short, None, web_available=True)
    assert short in prompt and public in prompt
    assert "private-token" not in prompt and "#fragment" not in prompt
    assert "Open that exact page first" not in prompt
    assert public not in json.dumps(picked)
    assert public not in _format_prompt(picked, {}, short, None, web_available=False)


@pytest.mark.parametrize("bad", [SWEDEN + "1", SWEDEN.replace("qobuz.com", "qobuz.com.example"), US, "https://["])
def test_review_discards_unrelated_or_invalid_catalog_links(monkeypatch, bad):
    picked = _pick(monkeypatch, QOBUZ, bad)
    assert bad not in _format_prompt(picked, {}, QOBUZ, None, web_available=True)


def test_review_uses_the_store_byline_and_title_to_find_a_regional_page(monkeypatch):
    picked = _pick(monkeypatch, QOBUZ, None)
    picked["title"] = "Edited title"
    prompt = _format_prompt(picked, {}, QOBUZ, None, web_available=True)
    assert "site:qobuz.com okaywill All My Love" in prompt
    assert "jsa9b2h0t4no6" in prompt
    assert "Open that exact page first" not in prompt


def test_apple_catalog_link_is_a_duplicate_but_not_proof_of_a_visit():
    metadata = {**make_metadata(), "urls": [APPLE]}
    review = make_review(urls=[APPLE, US])
    review["citations"] = [{"url": US, "title": "All My Love", "supports": ["title"]}]
    review["_opened_page_urls"] = [APPLE]
    checked, warnings = anyio.run(_apply_ai_review_guardrails, metadata, review, APPLE)
    assert checked["metadata"]["urls"] == [APPLE]
    assert not warnings
    assert "[no recorded page visit]" in format_ai_review_citations(checked)[0]
