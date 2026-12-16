"""Source-specific safeguards for the larger archived-news review, not source verification."""
import json
from pathlib import Path


ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
RULES = json.loads((ROOT / "configs/data/archive/us_news_research_reviews_v7_qualified.json").read_bytes())
EVENTS = {prefix: rule for rule in RULES["document_reviews"] for prefix in rule["prefixes"]}


def test_selection_excludes_already_admitted_release_copies_and_ambiguous_parents():
    prefixes = [p for rule in RULES["document_reviews"] for p in rule["prefixes"]]
    assert len(prefixes) == len(set(prefixes)) == 244
    held = {row["prefix"] for row in RULES["excluded_reviews"]}
    assert not set(prefixes) & held
    assert {"4d9352a16e", "1cfb8fdc97", "b3ca282dfb", "3c323b3667"} <= held
    assert {"118f48dc03", "0c498806c3", "11a8ae02b9", "cf23300f71"} <= held
    assert all(row["prefix"] in EVENTS for row in RULES["extra_facts"])


def test_announced_leadership_and_divestitures_are_not_realized_acquisitions():
    for prefix in ("4ba533bff3", "19c260c318", "e8223551d0", "d97416dd69"):
        assert EVENTS[prefix]["event_type"] == "management_change"
        assert EVENTS[prefix]["event_status"] == "announced_plan"
    for prefix in ("720793eaae", "6ebac945a7", "4c1abd2062"):
        assert EVENTS[prefix]["event_type"] == "other"  # Sellers or abandoned pursuit.
    assert EVENTS["8778ea1314"]["event_status"] == "announced_plan"  # Filing, not approval.
    assert EVENTS["213c29d450"].get("event_status", "confirmed") == "confirmed"
    assert EVENTS["f2d359b191"].get("event_status", "confirmed") == "confirmed"


def test_relationships_keep_future_and_operating_actor_distinctions():
    relations = [row for row in RULES["extra_facts"] if row["task"] == "A"]
    assert len(relations) == 11
    assert sum(r["fields"]["effective_status"] == "existing" for r in relations) == 6
    assert sum(r["fields"]["effective_status"] == "planned" for r in relations) == 5
    telecom = [r for r in relations if r["prefix"] == "cb33422624"]
    assert len(telecom) == 3
    assert all(r["fields"]["effective_status"] == "planned" for r in telecom)
    mou = next(r for r in relations if r["prefix"] == "34a5f14e05")
    assert mou["fields"]["source_company"] == "Raytheon"
    assert mou["fields"]["certainty"] == "possible"
    assert EVENTS["34a5f14e05"]["aliases"]["Raytheon"] == "external:raytheon"
    assert EVENTS["89cb8ce9dc"]["aliases"]["Google Cloud"] == "issuer:alphabet"
    assert all(r["fields"].get("revenue_dependency_pct") is None for r in relations)


def test_reported_eps_and_revenue_are_not_adjusted_results_or_capital_issuance():
    financial = [row for row in RULES["extra_facts"] if row["task"] == "C"]
    actual = {r["prefix"]: r["fields"] for r in financial if r["fields"]["statement_type"] == "reported_actual"}
    assert len(actual) == 5
    assert actual["93fbc17767"]["value"] == 1.61
    assert actual["45d5037600"]["value"] == 1.31
    assert actual["345e2a3626"]["value"] == 1.04  # Not adjusted 2.12 or continuing-operations 1.22.
    assert "fiscal_period_end" not in actual["345e2a3626"]
    assert actual["445b7af3ad"]["value"] == 15.8
    assert actual["445b7af3ad"]["fiscal_period_end"] == "2026-04-25"
    assert actual["64e41efe8c"]["value"] == 17.3  # Not full-year 63.3 billion.
    guidance = [r["fields"] for r in financial if r["fields"]["statement_type"] == "management_guidance"]
    assert len(guidance) == 1
    assert (guidance[0]["lower_bound"], guidance[0]["upper_bound"]) == (6.15, 6.45)
    assert "value" not in guidance[0]
    assert not {"d22cbc37fb", "ff0ebd506f", "ef14a1ed46"} & {r["prefix"] for r in financial}


def test_all_explicit_quotes_are_short_and_regulatory_products_are_literal():
    for row in [*RULES["document_reviews"], *RULES["extra_facts"]]:
        if "quote" in row:
            assert 0 < len(row["quote"].split()) <= 25
        for product in row.get("fields", {}).get("affected_products", []):
            assert product in row["quote"]
    assert EVENTS["354597001f"]["alias"] == "MSD"
    assert EVENTS["354597001f"]["entity_id"] == "issuer:MRK"
    assert EVENTS["c44ab7b9c2"]["event_type"] == "regulation"


def test_batch_preserves_parent_and_reuses_the_frozen_inventory():
    config = json.loads((ROOT / "configs/data/archive/us_news_research_review_v7_qualified.json").read_bytes())
    assert config["parent_snapshot"].endswith("/snapshots/6c089169a35ca9d6")
    assert config["max_selected_documents"] == 300
    assert config["inventory_from"].endswith("research-v3/inventory")
    assert "NOT independent human validation" in RULES["reviewer"]
    assert "historical backdating" in RULES["review_notes"]
    assert config["root"].endswith("research-v7-qualified")
    assert all(isinstance(row, dict) and {"url", "retained_article_day_role"} <= row.keys()
               for row in RULES["source_qualification_notes"])
    assert all(row["historical_content_backfill_permitted"] is False
               for row in RULES["source_qualification_notes"])
