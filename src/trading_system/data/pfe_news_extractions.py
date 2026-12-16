"""Offline news extraction helpers; no network, sentiment inference or backdating."""
from __future__ import annotations

import pandas as pd

from .pfe_news import validate_news_rows


def validate_articles(articles, links):
    """Parse mixed ISO precision on a validation copy, preserving stored evidence."""
    typed = articles.copy()
    for name in ("received_at", "available_at", "published_at"):
        typed[name] = pd.to_datetime(typed[name], utc=True, format="mixed")
    validate_news_rows(typed, links)
    if not articles.published_date.between("2025-10-14", "2026-10-13").all():
        raise ValueError("Publication outside frozen pilot")
    return typed


def extraction_record(document, item, original_title):
    """Fill only PFE's explicit nulls; validate exact source attribution in PFE."""
    from pfe.extraction.schemas import ENVELOPES, extraction_schema
    from pfe.extraction.validation import validate_fact

    properties = extraction_schema(item["task"])["properties"][ENVELOPES[item["task"]]]["items"]["properties"]
    if set(item["fields"]) - set(properties):
        raise ValueError("Unknown extraction field")
    if ("quote" in item) == ("quote_from" in item):
        raise ValueError("Exactly one evidence locator required")
    if "quote_from" in item and item["quote_from"] != "original_title":
        raise ValueError("Unknown evidence locator")
    quote = item.get("quote", original_title)
    if not isinstance(quote, str) or not quote.strip() or len(quote.split()) > 25:
        raise ValueError("Evidence must be a nonempty short original excerpt")
    record = dict.fromkeys(properties)
    record.update(item["fields"], evidence_quote=quote, source_document_id=document.source_document_id)
    if item["task"] == "D":
        # A date alone is never converted to a midnight or market-open timestamp.
        record["first_known_publication_time"] = document.published_at
    validate_fact(item["task"], record, document)
    return record


def monthly_coverage(articles, ticker_links, instruments):
    """Observed curated counts, not zero-news labels or completeness masks."""
    traded = instruments.loc[instruments.hourly_available, ["ticker", "issuer_id"]].drop_duplicates()
    months = pd.DataFrame({"publication_month": pd.period_range("2025-10", "2026-10", freq="M").astype(str)})
    coverage = traded.merge(months, how="cross").rename(columns={"issuer_id": "entity_id"})
    observed = articles[["article_id", "published_date"]].merge(ticker_links[["article_id", "ticker"]], on="article_id")
    observed["publication_month"] = observed.published_date.str[:7]
    counts = observed.groupby(["ticker", "publication_month"]).article_id.nunique().rename("observed_articles")
    coverage = coverage.merge(counts, on=["ticker", "publication_month"], how="left")
    coverage["observed_articles"] = coverage.observed_articles.fillna(0).astype(int)
    coverage["coverage_status"] = "unknown"
    coverage["full_year_news_coverage"] = False
    coverage["zero_means"] = "no selected article in this corpus; NOT proven absence of news"
    return coverage
