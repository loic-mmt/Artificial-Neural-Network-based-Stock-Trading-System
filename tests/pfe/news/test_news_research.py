"""AI report triage must preserve evidence, company routes and uncertainty."""
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()) / "src"))
from trading_system.data.news_research import (
    FIELDS, table_cells, source_urls, publication_candidate, parse_research, deduplicate, summary,
)


def table(*rows):
    return "\n".join(["| " + " | ".join(FIELDS) + " |", "|" + "---|" * len(FIELDS), *rows])


def event(source="[S01](https://example.com/news?utm_source=chatgpt.com)", magnitude="2", quote='"Company invests $2 billion"'):
    cells = ["other", "Company", "null", "Industry", "Product", "announced_plan", magnitude,
        "USD billion", "Hypothesis, not verified text", "2026-01-21T12:00:00Z", quote, source]
    return "| " + " | ".join(cells) + " |"


def test_link_label_pipes_do_not_shift_evidence_columns():
    row = event(source="[Issuer | News Center](https://example.com/news)")
    assert len(table_cells(row)) == 12
    occurrences, quarantined, _ = parse_research("# AAPL — Financial Event Extraction\n" + table(row))
    assert len(occurrences) == 1 and not quarantined
    assert occurrences[0]["fields"]["evidence_quote"] == '"Company invests $2 billion"'


def test_only_tracking_query_arguments_are_removed():
    assert source_urls("[X](https://EXAMPLE.com/news?id=42&utm_source=ai&trk=a#part)") == ["https://example.com/news?id=42"]
    assert source_urls("[X](https://example.com/news?id=43)") != source_urls("[X](https://example.com/news?id=42)")


@pytest.mark.parametrize("stamp,expected", [
    ("2026-01-21T12:00:00Z", "claimed_zoned_clock"),
    ("**2026-01-21T07:00:00-05:00**", "claimed_zoned_clock"),
    ("2026-01-21 07:00 ET", "claimed_zoned_clock"),
    ("2026-01-21 07:00", "unqualified_clock"),
    ("2026-01-21; hour null", "day"),
    ("2026-01-21; updated 2026-01-22", "multiple_dates"),
])
def test_claimed_clock_is_never_a_verified_publication(stamp, expected):
    _, precision = publication_candidate(stamp)
    assert precision == expected


def test_repeated_rows_merge_routes_not_all_claims_in_one_document():
    text = "# AAPL — Financial Event Extraction\n" + table(event(), event())
    text += "\n# MSFT — Financial Event Extraction\n" + table(event(), event(magnitude="3", quote='"Company invests $3 billion"'))
    occurrences, quarantined, sections = parse_research(text)
    candidates = deduplicate(occurrences)
    assert len(occurrences) == 4 and len(candidates) == 2
    assert candidates[0]["tickers"] == ["AAPL", "MSFT"]
    assert candidates[0]["source_lines"] and candidates[0]["occurrences"] == 3
    assert summary(occurrences, candidates, sections, quarantined)["all_candidates_unreviewed"]


def test_source_code_is_resolved_only_within_one_response():
    text = "# AAPL — Financial Event Extraction\n" + table(event(), event(source="S01"))
    text += "\n# MSFT — Financial Event Extraction\n" + table(event(source="S01"))
    rows, _, _ = parse_research(text)
    assert rows[1]["urls"] == rows[0]["urls"]
    assert rows[1]["source_resolution"] == "unambiguous_same_section_source_code"
    assert not rows[2]["urls"]


def test_ambiguous_shorthand_source_is_not_guessed():
    text = "# AAPL — Financial Event Extraction\n" + table(event(),
        event(source="[S01](https://example.com/another)"), event(source="S01"))
    rows, _, _ = parse_research(text)
    assert not rows[-1]["urls"]
    assert rows[-1]["source_resolution"] == "missing_or_ambiguous_source"


def test_auxiliary_tables_are_not_event_parse_errors_and_pit_is_not_a_ticker():
    text = "# KMB — Financial Event Extraction\n" + table(event())
    text += "\n### PIT considerations for financial feature engineering\n| Issue | Treatment |\n|---|---|\n| Date | Keep unknown |"
    rows, errors, sections = parse_research(text)
    assert len(rows) == 1 and not errors
    assert [s["ticker"] for s in sections] == ["KMB"]


def test_embedded_event_type_is_kept_without_losing_descriptive_label():
    header = list(FIELDS); header[0] = "Event / event_type"
    text = "# MU — Financial Event Extraction\n" + table(event()).replace("| event_type |", "| Event / event_type |")
    text = text.replace("| other |", "| 1. `product_launch` — Sample device |")
    rows, errors, _ = parse_research(text)
    assert not errors and rows[0]["fields"]["event_type"] == "product_launch"
    assert "Sample device" in rows[0]["reported_event_label"]


def test_malformed_rows_are_preserved_and_no_range_midpoint_is_invented():
    text = "# AAPL — Financial Event Extraction\n" + table(event(magnitude="2–3"), "| other | incomplete |")
    rows, errors, _ = parse_research(text)
    assert rows[0]["fields"]["event_magnitude"] == "2–3"
    assert "magnitude_not_single_number" in rows[0]["flags"]
    assert errors[0]["raw"] == "| other | incomplete |"
