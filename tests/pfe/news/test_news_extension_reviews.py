from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3, 12) or not (ROOT / ".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+", allow_module_level=True)
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / ".cache/PFE/src")]
from scripts.pfe.news.publish_us_news_extension import structured_reviews


@pytest.fixture
def evidence(tmp_path):
    from pfe import DocumentStore
    title = "Acme plans £3.9 billion investment in Widget"
    document = DocumentStore(tmp_path / "documents").import_bytes(
        title.encode(), logical_id="test", published_at="2026-01-01T15:00:00Z")
    articles = pd.DataFrame([dict(article_id="article:test", source_id="research:aaaaaaaaaa",
                                 source_document_id=document.source_document_id, title=title)])
    rule = dict(prefixes=["aaaaaaaaaa"], alias="Acme", entity_id="issuer:ACME",
                event_type="other", event_status="announced_plan",
                fields=dict(event_magnitude=3.9, magnitude_unit="billion", affected_products=["Widget"]))
    return articles, {document.source_document_id: document}, rule


def test_structured_fields_are_one_fact_not_a_second_minimal_event(evidence):
    articles, documents, rule = evidence
    prepared, aliases = structured_reviews(articles, documents, dict(document_reviews=[rule], extra_facts=[]))
    assert len(prepared) == 1
    assert prepared[0]["record"]["event_magnitude"] == 3.9
    assert prepared[0]["record"]["event_status"] == "announced_plan"
    assert prepared[0]["record"]["affected_products"] == ["Widget"]
    assert aliases == {"Acme": "issuer:ACME"}


def test_unproved_numeric_override_remains_refused(evidence):
    articles, documents, rule = evidence
    rule["fields"]["event_magnitude"] = 1000
    with pytest.raises(ValueError, match="Numeric value absent"):
        structured_reviews(articles, documents, dict(document_reviews=[rule], extra_facts=[]))


@pytest.mark.parametrize("field", ["source_document_id", "evidence_quote", "first_known_publication_time", "event_status"])
def test_structured_overrides_cannot_replace_proof_or_clocks(evidence, field):
    articles, documents, rule = evidence
    rule["fields"][field] = "invented"
    with pytest.raises(ValueError, match="Unsupported structured"):
        structured_reviews(articles, documents, dict(document_reviews=[rule], extra_facts=[]))
