from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()) / "src"))
from trading_system.data.news_research_extension import remaining_plan


def inputs():
    sources = pd.DataFrame([
        dict(url=url, tickers=[ticker], candidate_ids=[claim], claimed_publication_days=["2026-01-01"])
        for url, ticker, claim in [("https://a.com/old", "A", "old"),
                                  ("https://a.com/earnings", "A", "ea"),
                                  ("https://a.com/acquisition", "A", "ac"),
                                  ("https://b.com/earnings", "B", "eb"),
                                  ("https://a.com/filing.pdf", "A", "pdf"),
                                  ("https://a.com/news?key=secret", "A", "query")]])
    candidates = pd.DataFrame([dict(candidate_id=c, reported_event_type=t) for c, t in
                               [("old", "earnings"), ("ea", "earnings"), ("ac", "acquisition"),
                                ("eb", "earnings"), ("pdf", "other"), ("query", "other")]])
    instruments = pd.DataFrame(dict(ticker=["A", "B"], issuer_id=["issuer:A", "issuer:B"], hourly_available=[True, True]))
    coverage = pd.DataFrame(dict(ticker=["A", "B"], observed_articles=[0, 10]))
    return sources, candidates, instruments, coverage, [dict(url="https://a.com/old")]


def test_only_unattempted_safe_sources_are_planned_in_coverage_rounds():
    plan, excluded = remaining_plan(*inputs())
    assert [r["url"] for r in plan] == ["https://a.com/acquisition", "https://b.com/earnings", "https://a.com/earnings"]
    assert len({r["url"] for r in plan}) == 3
    assert len(excluded) == 2
    assert plan[0]["issuer_ids"] == ["issuer:A"]
    assert not any("feature_eligible" in r for r in plan)


def test_selection_is_stable_under_input_row_order():
    sources, candidates, instruments, coverage, prior = inputs()
    expected, _ = remaining_plan(sources, candidates, instruments, coverage, prior)
    actual, _ = remaining_plan(sources.iloc[::-1], candidates.iloc[::-1], instruments.iloc[::-1], coverage, prior)
    assert expected == actual


def test_unknown_issuer_is_not_invented():
    sources, candidates, instruments, coverage, prior = inputs()
    instruments = instruments.iloc[:1]
    plan, excluded = remaining_plan(sources, candidates, instruments, coverage, prior)
    assert all(r["issuer_ids"] == ["issuer:A"] for r in plan)
    assert any("routing" in r["reason"] for r in excluded)
