from pathlib import Path
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()) / "src"))
from trading_system.data.news_research_ingestion import fetchable_url, collection_plan


@pytest.mark.parametrize("url", ["http://example.com/news", "https://localhost/news", "https://127.0.0.1/news",
    "https://example.com/news?token=secret", "https://name:secret@example.com/news", "https://example.com/annual.pdf",
    "https://internal.local/news", "https://example.com/a.zip"])
def test_unsafe_or_unqualified_download_is_not_selected(url):
    assert not fetchable_url(url)


def test_balance_sources_without_duplicate_share_class_or_return_selection():
    instruments = pd.DataFrame([dict(ticker=t, issuer_id=i, hourly_available=True) for t, i in
        [("GOOG", "issuer:alphabet"), ("GOOGL", "issuer:alphabet"), ("AAPL", "issuer:AAPL")]])
    rows = [dict(candidate_id=str(i), tickers=[t], urls=[url], publication_day_candidate=day,
        reported_event_type="earnings", reported_event_status=status) for i, (t, url, day, status) in enumerate([
            ("GOOG", "https://investor.alpha.com/results-one", "2025-11-01", "confirmed"),
            ("GOOGL", "https://investor.alpha.com/results-one", "2025-11-01", "confirmed"),
            ("GOOG", "https://investor.alpha.com/results-two", "2026-01-01", "confirmed"),
            ("AAPL", "https://investor.apple.com/results-one", "2025-11-01", "confirmed"),
            ("AAPL", "https://investor.apple.com/results-rumor", "2026-01-01", "rumor"),
            ("AAPL", "https://investor.apple.com/results-outside", "2026-10-15", "confirmed")])]
    plan = collection_plan(pd.DataFrame(rows), instruments)
    assert len(plan) == 3
    assert len({r["url"] for r in plan}) == 3
    assert plan[1]["tickers"] == ["GOOG", "GOOGL"]
    assert all("rumor" not in r["url"] and "outside" not in r["url"] for r in plan)
