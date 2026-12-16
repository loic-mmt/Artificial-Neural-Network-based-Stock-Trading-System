import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()) / "src"))
from trading_system.data.news_review_headers import reviewed_numeric_day


def test_explicit_source_format_preserves_day_without_inventing_a_clock():
    review = dict(publication_format="%m/%d/%Y", publication_quote="06/02/2026", published_date="2026-06-02")
    assert reviewed_numeric_day(review, "Press release 06/02/2026 Title") == "2026-06-02"


@pytest.mark.parametrize("change", ["unspecified_format", "wrong_day", "missing_quote", "multiple_dates", "invalid_day", "outside_year"])
def test_bad_or_ambiguous_numeric_evidence_is_refused(change):
    review = dict(publication_format="%m/%d/%Y", publication_quote="06/02/2026", published_date="2026-06-02")
    text = "Press release 06/02/2026 Title"
    if change == "unspecified_format": del review["publication_format"]
    elif change == "wrong_day": review["published_date"] = "2026-02-06"
    elif change == "missing_quote": text = "No date here"
    elif change == "multiple_dates": text = review["publication_quote"] = "06/02/2026 and 06/03/2026"
    elif change == "invalid_day": text = review["publication_quote"] = "02/30/2026"
    else:
        text = review["publication_quote"] = "01/01/2024"; review["published_date"] = "2024-01-01"
    with pytest.raises(ValueError): reviewed_numeric_day(review, text)
