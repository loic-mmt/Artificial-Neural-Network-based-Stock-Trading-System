from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
import pytest

sys.path.insert(0, str(next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file()) / "src"))
from trading_system.data.pfe_news_database import exact_excerpt
from trading_system.data.pfe_news_reader import load_news_database


def snapshot(tmp_path):
    files = []
    def save(name, rows):
        path = tmp_path / (name + ".parquet")
        pd.DataFrame(rows).to_parquet(path, index=False)
        files.append(dict(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    early = "2026-01-01T12:00:00Z"; later = "2026-01-02T12:00:00Z"
    save("articles", [dict(article_id="a", available_at=early)])
    save("facts", [dict(fact_id="f", available_at=t, review_status=s) for t, s in [(early, "unreviewed"), (later, "approved")]])
    save("events", [dict(fact_id="f", event_version_id=v, available_at=t, review_status=s, active=active) for t, s, active, v in
        [(early, "unreviewed", False, "v0"), (later, "approved", True, "v1")]])
    save("event_entity_links", [dict(event_version_id=v, entity_id="issuer:A", available_at=t) for v, t in [("v0", early), ("v1", later)]])
    save("candidates", [dict(candidate_id="c", registered_at=early, verification_status="unreviewed_ai_report", feature_eligible=False)])
    save("candidate_review", [dict(candidate_id="c", registered_at=early, available_at=later, review_status="source_qualified_claim_pending", feature_eligible=False)])
    save("candidate_sources", [dict(candidate_id="c", url="https://issuer.com/news")])
    save("graph_edges", [dict(fact_id="f", edge_id=e, available_at=later, review_status="approved", active=True) for e in ["e1", "e2"]])
    (tmp_path / "manifest.json").write_text(json.dumps(files))
    return tmp_path


def test_reader_defaults_never_mix_candidates_with_verified_facts(tmp_path):
    root = snapshot(tmp_path)
    data = load_news_database(root, decision_at="2026-01-03T00:00:00Z")
    assert "candidates" not in data
    assert len(data["facts"]) == 1 and data["facts"].review_status.eq("approved").all()
    assert len(data["event_entity_links"]) == 1
    assert data["event_entity_links"].event_version_id.iloc[0] == "v1"
    assert len(data["graph_edges"]) == 2


def test_knowledge_filter_excludes_unreviewed_and_future_source_states(tmp_path):
    root = snapshot(tmp_path)
    data = load_news_database(root, include_candidates=True, decision_at="2026-01-01T18:00:00Z")
    assert data["facts"].empty and data["events"].empty and data["event_entity_links"].empty
    assert len(data["candidates"]) == 1 and data["candidate_review"].empty
    assert not data["candidates"].feature_eligible.any()
    old = load_news_database(root, include_candidates=True, decision_at="2025-12-31T00:00:00Z")
    assert old["candidates"].empty and old["candidate_sources"].empty


def test_changed_snapshot_and_pointer_escape_are_refused(tmp_path):
    root = snapshot(tmp_path)
    (root / "facts.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed registered"):
        load_news_database(root)
    (root / "database.json").write_text(json.dumps(dict(snapshot="../escape", manifest_sha256="invalid")))
    with pytest.raises(ValueError, match="escaping"):
        load_news_database(root)


def test_excerpt_only_normalizes_whitespace_never_meaning():
    assert exact_excerpt("Apple\n  revenue was $10 billion", "Apple revenue was $10 billion") == "Apple\n  revenue was $10 billion"
    with pytest.raises(ValueError, match="absent"):
        exact_excerpt("Apple revenue was $10 billion", "Apple revenue was $11 billion")
