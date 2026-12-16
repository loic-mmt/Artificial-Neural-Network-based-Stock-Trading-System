"""Conservative financial and business interpretation of frozen original-source reviews."""
import json
from pathlib import Path


ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
RULES = json.loads((ROOT / "configs/data/archive/us_news_research_reviews_v6_corrected.json").read_bytes())
EVENTS = {prefix: rule for rule in RULES["document_reviews"] for prefix in rule["prefixes"]}


def test_selection_is_unique_and_excludes_rejected_dates_and_mirrors():
    prefixes = [prefix for rule in RULES["document_reviews"] for prefix in rule["prefixes"]]
    assert len(prefixes) == len(set(prefixes)) == 79
    assert not set(prefixes).intersection(row["prefix"] for row in RULES["excluded_reviews"])
    assert all(item["prefix"] in EVENTS for item in RULES["extra_facts"])
    assert "0f6572072a" not in EVENTS  # Same Merck/Gilead release already admitted under another URL.


def test_management_guidance_keeps_ranges_and_does_not_create_actuals_or_midpoints():
    financial = [row for row in RULES["extra_facts"] if row["task"] == "C"]
    assert len(financial) == 12
    guidance = [row for row in financial if row["fields"]["statement_type"] == "management_guidance"]
    assert len(guidance) == 4
    assert [(r["fields"]["lower_bound"], r["fields"]["upper_bound"]) for r in guidance] == [
        (1.65, 1.69), (2.73, 2.77), (3.51, 3.55), (5.34, 5.38),
    ]
    assert all("value" not in row["fields"] for row in guidance)
    assert all(row["fields"]["statement_type"] != "analyst_estimate" for row in financial)


def test_eps_revenue_and_fiscal_periods_are_not_conflated():
    statements = {row["prefix"]: row["fields"] for row in RULES["extra_facts"] if row["task"] == "C"}
    assert statements["4176a35625"]["metric"] == "EPS"
    assert statements["4176a35625"]["value"] == 1.05  # Not Core FFO of 1.50.
    assert statements["4176a35625"]["fiscal_period_end"] == "2026-03-31"
    assert statements["96f73ff08f"]["value"] == 2.90  # Not adjusted EPS of 3.03 or net income of 1.6 billion.
    assert "fiscal_period_end" not in statements["96f73ff08f"]
    assert statements["51a9df4f6c"]["value"] == 1.17  # Not adjusted EPS of 1.02.
    assert statements["f3574edf00"]["metric"] == "revenue"
    assert statements["f3574edf00"]["fiscal_period_label"] == "Q1 FY27"
    assert "fiscal_period_end" not in statements["f3574edf00"]
    assert "growth_rate_yoy" not in statements["f3574edf00"]


def test_agreement_does_not_always_mean_active_new_partnership():
    relations = [row for row in RULES["extra_facts"] if row["task"] == "A"]
    assert len(relations) == 4
    assert [row["fields"]["effective_status"] for row in relations] == ["planned", "planned", "planned", "terminated"]
    termination = relations[-1]
    assert "discontinue an existing contract" in termination["quote"]
    assert termination["fields"]["related_entity"] == "Dr. Falk Pharma GmbH"
    assert EVENTS["b0bc9d1c1f"]["event_type"] == "other"  # Seller not mislabeled as acquirer.
    assert EVENTS["749b5b3eee"]["event_type"] == "other"  # Trial results are not regulatory approval.
    assert EVENTS["7f73d28ef8"]["event_type"] == "other"
