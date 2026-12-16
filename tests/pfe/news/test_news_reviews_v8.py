"""Interpretation regressions for v8; live archived-source checks run before publication."""
import json
from pathlib import Path


ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
RULES = json.loads((ROOT / "configs/data/active/us_news_research_reviews_v8_qualified.json").read_bytes())
EVENTS = {p: rule for rule in RULES["document_reviews"] for p in rule["prefixes"]}
RELATIONS = [r for r in RULES["extra_facts"] if r["task"] == "A"]


def test_selection_is_unique_and_does_not_reimport_release_mirrors():
    prefixes = [p for rule in RULES["document_reviews"] for p in rule["prefixes"]]
    assert len(prefixes) == len(set(prefixes)) == 267
    held = {r["prefix"] for r in RULES["excluded_reviews"]}
    assert len(held) == 27
    assert not held & set(prefixes)
    assert {"4f4819495f", "4103365d85", "5cb5b8046a", "9c22b00538"} <= held
    assert all(r["prefix"] in EVENTS for r in RULES["extra_facts"])


def test_clinical_results_remain_studies_not_regulatory_approvals():
    for prefix in ("c462584512", "062c1b09c0", "dfbb11c15f", "f6f92ce453",
                   "2c33c9df13", "cd0d3acd51", "875202c008", "e1b8047885"):
        assert EVENTS[prefix]["event_type"] == "other"
    assert EVENTS["2c1644fa16"]["event_type"] == "regulation"
    assert EVENTS["c462584512"]["fields"]["affected_products"] == ["WELIREG®", "LENVIMA®"]
    assert EVENTS["944c6a7577"]["event_type"] == "litigation"  # Preliminary injunction.
    assert EVENTS["920534a008"]["event_status"] == "announced_plan"  # Tender completion not merger completion.


def test_sensia_dissolution_does_not_terminate_every_slb_rockwell_relationship():
    assert EVENTS["0e74a0f41a"]["event_status"] == "announced_plan"
    assert EVENTS["9629f49cff"]["event_status"] == "confirmed"
    assert all(r["fields"]["effective_status"] != "terminated" for r in RELATIONS)
    assert not any("Rockwell" in r["fields"]["related_entity"] for r in RELATIONS)
    notes = RULES["source_qualification_notes"]
    assert any("continue partnering" in r["retained_article_day_role"] for r in notes)


def test_customer_supplier_directions_and_planned_deployments_are_preserved():
    assert len(RELATIONS) == 24
    assert sum(r["fields"]["effective_status"] == "existing" for r in RELATIONS) == 19
    assert sum(r["fields"]["effective_status"] == "planned" for r in RELATIONS) == 5
    by_source = {r["prefix"]: r["fields"] for r in RELATIONS}
    for prefix, source, related in (("3b990c8da9", "AT&T", "Corning"),
                                    ("a192b37ef0", "Microsoft", "AMD"),
                                    ("dd1bd41bad", "CVS Health", "Salesforce")):
        assert by_source[prefix]["source_company"] == source
        assert by_source[prefix]["related_entity"] == related
        assert by_source[prefix]["relation_type"] == "customer"
    assert by_source["dd1bd41bad"]["effective_status"] == "planned"
    assert by_source["fdf6f37dab"]["relation_type"] == "supplier"
    assert by_source["4172be6056"]["effective_status"] == "planned"
    assert by_source["bcc34d4707"]["effective_status"] == "planned"


def test_contract_awards_and_financing_are_not_corporate_revenue():
    financial = {r["prefix"]: r["fields"] for r in RULES["extra_facts"] if r["task"] == "C"}
    assert len(financial) == 4
    assert financial["dec3f25ece"]["value"] == 41.8
    assert financial["323d53811e"]["value"] == 47.9
    assert financial["81ed3d17a5"]["value"] == 111.2
    assert financial["81ed3d17a5"]["fiscal_period_label"] == "March quarter"
    assert financial["a4765d1bbf"]["value"] == 2.0  # Not adjusted 1.97 or continuing-operations 1.70.
    assert all(r["statement_type"] == "reported_actual" for r in financial.values())
    assert all("fiscal_period_end" not in r for r in financial.values())
    assert not {"fdf6f37dab", "6a486856fb", "b4856960ed", "ce16fa567f"} & financial.keys()
    assert EVENTS["fdf6f37dab"]["event_status"] == "confirmed"  # Actual award, not delivered work.
    assert EVENTS["6a486856fb"]["event_status"] == "confirmed"


def test_future_appointments_and_exact_excerpt_bounds():
    assert EVENTS["b56747a86b"]["event_status"] == "confirmed"
    assert EVENTS["aebc850b8e"]["event_status"] == "confirmed"
    for p in ("54ca3fc76f", "a333a7d006", "9814b1270a", "f3824ed7a8", "8b16bf2ebf"):
        assert EVENTS[p]["event_status"] == "announced_plan"
    for row in [*RULES["document_reviews"], *RULES["extra_facts"]]:
        if "quote" in row:
            assert 0 < len(row["quote"].split()) <= 25


def test_source_notes_are_structured_and_prohibit_historical_backfill():
    config = json.loads((ROOT / "configs/data/active/us_news_research_review_v8_qualified.json").read_bytes())
    assert config["parent_snapshot"].endswith("/snapshots/f2c8738e4da94b08")
    assert config["inventory_from"].endswith("research-v3/inventory")
    assert "NOT independent human validation" in RULES["reviewer"]
    assert all({"url", "retained_article_day_role"} <= row.keys()
               and row["historical_content_backfill_permitted"] is False
               for row in RULES["source_qualification_notes"])
