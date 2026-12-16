from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()) / "src"))
from trading_system.data.pfe_news_admission import publication_metadata


def body(stamp, extra=""):
    return ('<meta property="article:published_time" content="' + stamp + '"><h1>Original release</h1>' + extra).encode()


def test_visible_publication_clock_conflict_reduces_precision():
    raw = body("2025-12-17T16:03:16-05:00")
    meta = publication_metadata(raw, "December 17, 2025 at 4:01 PM EST Original release", "https://issuer.com/news")
    assert meta["published_date"] == "2025-12-17" and meta["published_at"] is None
    assert meta["publication_precision"] == "day"
    assert meta["qualification_notes"]


def test_two_metadata_clocks_do_not_become_an_arbitrary_exact_time():
    raw = body("2025-12-17T16:03:16-05:00", '<meta name="date" content="2025-12-17T21:01:00Z">')
    meta = publication_metadata(raw, "Original release", "https://issuer.com/news")
    assert meta["published_at"] is None and meta["published_date"] == "2025-12-17"


def test_conflicting_days_are_not_silently_resolved():
    raw = body("2025-12-17", '<meta name="date" content="2025-12-18">')
    with pytest.raises(ValueError, match="Conflicting publication dates"):
        publication_metadata(raw, "Original release", "https://issuer.com/news")


def test_unqualified_publication_is_not_inferred_from_ai_claim():
    with pytest.raises(ValueError, match="requires primary-source review"):
        publication_metadata(b"<h1>Original release</h1>", "Original release", "https://issuer.com/news")


def test_admission_checks_primary_date_window():
    with pytest.raises(ValueError, match="outside frozen year"):
        publication_metadata(body("2026-10-15"), "Original release", "https://issuer.com/news")
