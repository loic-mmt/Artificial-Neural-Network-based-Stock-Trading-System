"""Offline news import: literal evidence, missing clocks and unknown coverage."""
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import pandas as pd
import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT / "src"))
from trading_system.data.pfe_news_extractions import validate_articles, extraction_record, monthly_coverage


@pytest.fixture
def pfe_api():
    if sys.version_info < (3, 12) or not (ROOT / ".cache/PFE/src/pfe").exists():
        pytest.skip("PFE requires its isolated Python >=3.12 checkout")
    sys.path.insert(0, str(ROOT / ".cache/PFE/src"))
    from pfe import DocumentStore
    return DocumentStore


def test_mixed_iso_validation_never_rewrites_original_strings():
    article = dict(article_id="a", url="https://example.com/a", received_at="2026-10-16T12:00:00+00:00",
        available_at="2026-10-16T12:00:00+00:00", published_date="2026-01-21", published_at=None,
        publication_precision="day", coverage_status="unknown")
    frame = pd.DataFrame([article, {**article, "article_id": "b", "url": "https://example.com/b",
        "received_at": "2026-10-16T12:00:00.123456+00:00", "available_at": "2026-10-16T12:00:00.123456+00:00"}])
    before = frame.copy(deep=True)
    links = pd.DataFrame([dict(article_id="a", entity_id="issuer:A"), dict(article_id="b", entity_id="issuer:A")])
    typed = validate_articles(frame, links)
    pd.testing.assert_frame_equal(before, frame)
    assert str(typed.available_at.dtype) == "datetime64[ns, UTC]"
    with pytest.raises(ValueError, match="outside frozen"):
        validate_articles(frame.assign(published_date="2023-01-21"), links)


def test_no_publication_clock_is_fabricated_by_offline_extraction(tmp_path, pfe_api):
    doc = pfe_api(tmp_path).import_bytes(b"Apple reports results", source_id="example", logical_id="example",
        media_type="text/plain", received_at="2026-10-16T12:00:00Z")
    item = dict(task="D", quote_from="original_title", fields=dict(event_type="earnings",
        event_status="confirmed", entities_involved=["Apple"]))
    record = extraction_record(doc, item, "Apple reports results")
    assert record["first_known_publication_time"] is None
    assert record["event_magnitude"] is None
    assert record["expected_economic_mechanism"] is None
    assert record["source_document_id"] == doc.source_document_id
    with pytest.raises(ValueError, match="exact excerpt"):
        extraction_record(doc, item, "Apple earns record profit")
    with pytest.raises(ValueError, match="Unknown extraction field"):
        extraction_record(doc, {**item, "fields": {**item["fields"], "predicted_return": 1}}, "Apple reports results")


def test_offline_review_never_enters_precollection_decisions(tmp_path, pfe_api):
    from pfe import Extractor
    from pfe.data.graph import EntityRegistry, build_graph_history
    from pfe.data.events import build_event_history, events_asof
    from pfe.extraction.validation import adjudicate_fact
    doc = pfe_api(tmp_path / "documents").import_bytes(b"Apple and Chase announce an agreement",
        source_id="example", logical_id="example", media_type="text/plain", received_at="2026-10-16T10:00:00Z",
        published_at="2026-01-07T13:00:00Z")
    item = dict(task="D", quote_from="original_title", fields=dict(event_type="other",
        event_status="announced_plan", entities_involved=["Apple", "Chase"]))
    record = extraction_record(doc, item, doc.text)
    imported = Extractor(tmp_path / "extractor").import_response(doc, "D", {"events": [record]})
    assert not imported.rejected
    fact = imported.accepted[0]
    reviewed = adjudicate_fact(fact, approved=True, reviewer="assistant-not-independent",
        reviewed_at=datetime.now(timezone.utc).isoformat(), notes="Original announcement, not completed transfer", document=doc)
    registry = EntityRegistry([dict(alias=a, entity_id=e, node_type="company", available_at=doc.available_at,
        point_in_time=False) for a, e in [("Apple", "issuer:AAPL"), ("Chase", "issuer:JPM")]])
    history = build_event_history([fact, reviewed], registry)
    assert events_asof(history, "2026-10-13T23:59:59Z").events.empty
    assert len(events_asof(history, datetime.now(timezone.utc).isoformat()).events) == 1
    relation = extraction_record(doc, dict(task="A", quote_from="original_title", fields=dict(
        source_company="Apple", related_entity="Chase", relation_type="partner", certainty="confirmed",
        effective_status="planned")), doc.text)
    relation_fact = Extractor(tmp_path / "relations").import_response(doc, "A", {"relationships": [relation]}).accepted[0]
    relation_review = adjudicate_fact(relation_fact, approved=True, reviewer="assistant-not-independent",
        reviewed_at=datetime.now(timezone.utc).isoformat(), notes="Plan only", document=doc)
    graph = build_graph_history([relation_fact, relation_review], registry)
    assert len(graph.edges) == 2 and not graph.edges.active.any()


def test_zero_observed_articles_never_means_complete_no_news():
    articles = pd.DataFrame([dict(article_id="a", published_date="2026-01-21")])
    links = pd.DataFrame([dict(article_id="a", ticker="GOOG"), dict(article_id="a", ticker="GOOGL")])
    instruments = pd.DataFrame([dict(ticker=t, issuer_id=e, hourly_available=True) for t, e in
        [("GOOG", "issuer:alphabet"), ("GOOGL", "issuer:alphabet"), ("JPM", "issuer:JPM")]])
    coverage = monthly_coverage(articles, links, instruments)
    assert len(coverage) == 3 * 13
    assert coverage.observed_articles.sum() == 2
    assert coverage.loc[coverage.ticker.eq("JPM"), "observed_articles"].eq(0).all()
    assert coverage.coverage_status.eq("unknown").all()
    assert not coverage.full_year_news_coverage.any()


def test_curated_response_inventory_has_one_event_per_admitted_source():
    config = json.loads((ROOT / "configs/data/archive/us_pfe_news_extractions_v1.json").read_bytes())
    events = [item for item in config["items"] if item["task"] == "D"]
    assert len(events) == 36
    assert len({item["source_id"] for item in events}) == 36
    cards = [item for item in events if item.get("event_key")]
    assert len(cards) == 2 and cards[0]["event_key"] == cards[1]["event_key"]


def test_reviewed_alias_registry_has_valid_receipt_provenance(pfe_api):
    sys.path.insert(0, str(ROOT))
    from scripts.pfe.news.build_us_pfe_news_extractions import entity_registry
    prepared = [(dict(aliases={"Apple": "issuer:AAPL"}), {})]
    registry = entity_registry(prepared, "2026-10-16T12:00:00Z")
    assert registry.frame.available_at.eq(registry.frame.ingested_at).all()
    assert registry.frame.availability_basis.eq("receipt").all()
    assert not registry.frame.point_in_time.any()
    with pytest.raises(ValueError, match="Conflicting"):
        entity_registry(prepared + [(dict(aliases={"Apple": "issuer:WRONG"}), {})], "2026-10-16T12:00:00Z")
