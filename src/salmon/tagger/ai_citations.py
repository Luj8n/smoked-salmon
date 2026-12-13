"""Attribute selected store records separately from provider-recorded browser actions."""

import re
from typing import Any

from salmon.tagger.ai_sources import ScrapedMetadata, diagnostic_url, normalize_evidence_url
from salmon.tagger.sources import matching_source


def _citations(review):
    citations = review.get("citations")
    if isinstance(citations, list):
        yield from (citation for citation in citations if isinstance(citation, dict))


def attribute_store_references(metadata, review, opened: set[str]) -> None:
    """Resolve references against this pick only. Store records never count as visits or supply web claims."""
    records = metadata.store_records if isinstance(metadata, ScrapedMetadata) else []
    ids = review.get("store_references")
    references = {i for i in ids if type(i) is int} if isinstance(ids, list) else set()
    unopened = {
        url
        for citation in _citations(review)
        if (url := normalize_evidence_url(citation.get("url"))) and url not in opened
    }
    unverified_stores = {name for url in unopened if (name := matching_source(url))}
    matched: set[str] = set()
    lines = []
    for index, record in enumerate(records, 1):
        # A model may repeat a supplied URL as a web citation. Report the actual record instead of
        # presenting its unsupported claims, and keep the absence of a browser visit visible.
        urls = {url for key in ("url", "catalog_url") if (url := normalize_evidence_url(record.get(key)))}
        overlap = urls & unopened
        if index not in references and not overlap:
            continue
        matched.update(overlap)
        if overlap and not (urls & opened):
            unverified_stores.add(record["store"])
        status = "Salmon lookup available, no recorded page visit" if overlap else "Salmon lookup"
        title = f" — {record['title']}" if record.get("title") else ""
        url = min(overlap) if overlap else normalize_evidence_url(record.get("url"))
        link = f": {diagnostic_url(url)}" if url else ""
        lines.append(f"- {record['store']}{title} [{status}]{link}")
    review["_store_citations"] = lines
    review["_store_matches"] = sorted(matched)
    # A visit to another album on the same store cannot verify an unopened citation.
    review["_unverified_stores"] = sorted(unverified_stores)


def attributed_summary(review):
    """Omit unsupported statements about store pages while preserving the rest of the model's rationale."""
    summary = review.get("summary")
    if not isinstance(summary, str):
        return ""
    stores = review.get("_unverified_stores", [])
    if not stores:
        return summary.strip()
    sentences = re.split(r"(?<=[.!?])\s+", summary.strip())
    kept = [
        sentence
        for sentence in sentences
        if not (
            re.search(r"\b(?:page|website|site|opened|visited|browsed)\b", sentence, re.I)
            and any(store.casefold() in sentence.casefold() for store in stores)
        )
    ]
    if len(kept) != len(sentences):
        kept.append("Omitted a page claim without a recorded visit. See the citations below.")
    return " ".join(kept)


def format_ai_review_citations(review: dict[str, Any]) -> list[str]:
    opened_page_urls = {
        normalized_url for url in review.get("_opened_page_urls", []) if (normalized_url := normalize_evidence_url(url))
    }
    lines = list(review.get("_store_citations", []))
    store_matches = set(review.get("_store_matches", []))
    unmatched = bool(store_matches)
    uncited = opened_page_urls.copy()
    for citation in _citations(review):
        title = citation.get("title", "Untitled source")
        url = citation.get("url", "")
        if (normalized := normalize_evidence_url(url)) in opened_page_urls:
            uncited.discard(normalized)
            supports = citation.get("supports")
            claims = ", ".join(s for s in supports if isinstance(s, str)) if isinstance(supports, list) else ""
            support_text = f" ({claims})" if claims else ""
            lines.append(f"- {title}{support_text} [opened]: {url}")
        elif normalized not in store_matches:
            unmatched = True
            lines.append(f"- {title} [no recorded page visit]: {url}")
    if unmatched and review.get("_web_activity"):
        lines.insert(0, review["_web_activity"])
        if uncited:
            lines.append("Recorded page URLs without a matching citation:")
            lines.extend(f"- {diagnostic_url(url)}" for url in sorted(uncited))
    return lines or ["No citations were returned."]
