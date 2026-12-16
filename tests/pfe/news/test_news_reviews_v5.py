"""Frozen review decisions: updated headlines and future transactions stay distinct."""
import json
from pathlib import Path


ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
RULES = json.loads((ROOT / "configs/data/archive/us_news_research_reviews_v5.json").read_bytes())
EVENTS = {prefix: rule for rule in RULES["document_reviews"] for prefix in rule["prefixes"]}


def test_selected_documents_are_unique_bounded_and_not_explicitly_held():
    prefixes = [prefix for rule in RULES["document_reviews"] for prefix in rule["prefixes"]]
    assert len(prefixes) == len(set(prefixes)) == 98
    held = {row["prefix"] for row in RULES["excluded_reviews"]}
    assert not held.intersection(prefixes)
    assert all(item["prefix"] in EVENTS for item in RULES["extra_facts"])
    assert all(not row["historical_content_backfill_permitted"] for row in RULES["source_qualification_notes"])


def test_acquisition_announcements_are_not_replaced_by_later_completions():
    for announcement, completion in [
        ("8ddb9ff9de", "17767b4f60"),
        ("9f65ed9274", "64834c2c97"),
        ("c01368f2cf", "b0a9b98afb"),
    ]:
        assert EVENTS[announcement]["event_type"] == EVENTS[completion]["event_type"] == "acquisition"
        assert EVENTS[announcement]["event_status"] == "announced_plan"
        assert EVENTS[completion].get("event_status", "confirmed") == "confirmed"


def test_later_updates_and_unnamed_buyers_do_not_become_earlier_facts():
    assert "7ec520264f" not in EVENTS  # Feb 12 success cannot be assigned to Feb 10 publication.
    assert EVENTS["36060c7024"]["event_status"] == "announced_plan"  # Ignore July completion update.
    assert not EVENTS["cb9f322f43"].get("aliases")  # Semiconductor manufacturer is not named.
    assert not EVENTS["6d28bc3c72"].get("aliases")
    assert "bc2775251f" not in EVENTS  # Naming a BlackRock fund is not proof of a direct commercial edge.


def test_relations_keep_planned_and_existing_states_without_ownership_inference():
    relations = RULES["extra_facts"]
    assert len(relations) == 12
    assert all(row["task"] == "A" and row["fields"]["relation_type"] == "partner" for row in relations)
    assert sum(row["fields"]["effective_status"] == "existing" for row in relations) == 5
    assert sum(row["fields"]["effective_status"] == "planned" for row in relations) == 7
