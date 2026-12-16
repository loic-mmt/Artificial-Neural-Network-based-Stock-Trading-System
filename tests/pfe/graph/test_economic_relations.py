import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from trading_system.classification import canonicalize_frame
from trading_system.data.economic_relations import (
    build_typed_snapshot, read_sector_features, relations_asof,
    security_pair_edges, stock_graph_snapshot, validate_relations,
)

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("sector_builder", ROOT / "scripts/pfe/graph/build_us_sector_gnn_features.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
NOW = "2026-10-15T10:00:00Z"


def fixture_graph():
    nodes = pd.DataFrame(dict(entity_id=["stock:A", "stock:B", "stock:ABSENT", "sector:technology", "material:silicon"],
        node_type=["security", "security", "security", "sector", "commodity"],
        available_at=NOW, price_available=[True, True, False, False, False]))
    rows = [builder.relation_row(a, b, kind, str(i), "https://example.com/evidence", "Evidence", NOW,
                               published_date="2025-03-08")
            for i, (a, b, kind) in enumerate([
                ("stock:A", "sector:technology", "classified_sector"),
                ("stock:B", "sector:technology", "classified_sector"),
                ("stock:ABSENT", "sector:technology", "classified_sector"),
                ("stock:A", "stock:B", "partner"),
                ("stock:A", "material:silicon", "inspects_material"),
                ("stock:B", "material:silicon", "processes_material"),
            ])]
    return validate_relations(pd.DataFrame(rows), nodes), nodes


def test_strict_clock_and_publication_proxy_next_new_york_date():
    edges, nodes = fixture_graph()
    assert relations_asof(edges, nodes, "2025-03-09T04:59:59Z").empty
    assert relations_asof(edges, nodes, "2025-03-09T04:59:59Z", policy="publication_proxy").empty
    assert len(relations_asof(edges, nodes, "2025-03-09T05:00:00Z", policy="publication_proxy")) == 6
    assert len(relations_asof(edges, nodes, NOW)) == 6
    assert build_typed_snapshot(edges, nodes, "2025-01-01T00:00:00Z").node_ids == ()
    # DST changes: next local midnight is not always +24 UTC hours.
    edges["published_date"] = "2025-03-09"
    assert len(relations_asof(edges, nodes, "2025-03-10T04:00:00Z", policy="publication_proxy")) == 6


def test_missing_dates_no_backfill_and_future_information_no_effect():
    edges, nodes = fixture_graph()
    edges["published_date"] = None
    assert relations_asof(edges, nodes, "2026-01-01T00:00:00Z", policy="publication_proxy").empty
    before = relations_asof(edges, nodes, "2026-01-01T00:00:00Z")
    edges.loc[0, "evidence_quote"] = "Future update"
    pd.testing.assert_frame_equal(before, relations_asof(edges, nodes, "2026-01-01T00:00:00Z"))


def test_typed_weights_keep_unknowns_and_announcements_separate():
    edges, nodes = fixture_graph()
    edges.loc[0, ["weight", "weight_basis"]] = [1., "ownership_fraction"]
    edges.loc[1, "state"] = "announced"
    graph = build_typed_snapshot(edges, nodes, NOW)
    assert graph.edge_index.shape == (2, 5)
    assert graph.weight_known.sum() == 1
    assert np.isnan(graph.economic_weight).sum() == 4
    assert np.all(graph.message_presence_weight == 1)
    assert len(relations_asof(edges, nodes, NOW, include_announced=True)) == 6


@pytest.mark.parametrize("field,value,match", [
    ("weight", 1.1, "fractions"),
    ("weight", .4, "denominator"),
    ("source_entity_id", "stock:MISSING", "endpoint"),
    ("available_at", "2025-01-01T00:00:00Z", "verification"),
    ("evidence_quote", "", "excerpt"),
    ("source_url", "http://unverified", "locator"),
    ("economic_to", "2025-99-99", None),
])
def test_bad_evidence_rejected(field, value, match):
    edges, nodes = fixture_graph()
    edges.loc[0, field] = value
    with pytest.raises(ValueError, match=match):
        validate_relations(edges, nodes)


def test_node_availability_cannot_be_backdated():
    edges, nodes = fixture_graph()
    nodes.loc[0, "available_at"] = "2026-10-16T00:00:00Z"
    with pytest.raises(ValueError, match="endpoint availability"):
        validate_relations(edges, nodes)


def test_projection_types_no_fake_supplier_no_absent_price():
    edges, nodes = fixture_graph()
    pairs = security_pair_edges(edges, nodes, NOW)
    assert set(pairs.relation_type) == {"same_sector", "partner", "same_shared_material"}
    assert not pairs.source_entity_id.eq("stock:ABSENT").any()
    assert not pairs.target_entity_id.eq("stock:ABSENT").any()
    assert pairs.economic_weight.isna().all()
    graph = stock_graph_snapshot(pairs, ["A", "B"], NOW, relation_type="same_sector")
    assert graph.edge_index.shape == (2, 2)
    retro = security_pair_edges(edges, nodes, NOW, policy="retrospective")
    with pytest.raises(ValueError, match="Non-PIT"):
        stock_graph_snapshot(retro, ["A", "B"], NOW, relation_type="same_sector")
    with pytest.raises(ValueError, match="future"):
        stock_graph_snapshot(pairs, ["A", "B"], "2025-01-01T00:00:00Z", relation_type="same_sector")


def test_real_curation_resolves_every_fact_without_inventing_weights():
    curation = json.loads((ROOT / "configs/data/active/us_economic_relations_v1.json").read_text(encoding="utf-8"))
    tickers = sorted({f[k] for d in curation["sources"] for f in d["facts"] for k in ("source", "target") if ":" not in f[k]})
    metadata = canonicalize_frame(pd.DataFrame(dict(ticker=tickers, sector="Technology", industry="Software", sector_bucket="technology")))
    nodes, edges, sources = builder.relation_bundle(metadata, curation, NOW, set(tickers))
    assert len(sources) == 12
    assert len(edges) == 2 * len(tickers) + sum(len(s["facts"]) for s in curation["sources"])
    assert edges.weight.notna().sum() == 1
    assert edges.loc[edges.weight.notna(), "weight"].iloc[0] == 1.
    assert build_typed_snapshot(edges, nodes, "2026-10-13T00:00:00Z").edge_index.shape[1] == 0


def test_group_features_distinct_industry_and_leave_one_out():
    metadata = canonicalize_frame(pd.DataFrame(dict(ticker=["A", "B", "C"],
        sector="Technology", industry=["Software", "Software", "Hardware"], sector_bucket="technology")))
    panel = pd.DataFrame(dict(timestamp=pd.to_datetime(["2026-01-01T15:00:00Z"] * 3), ticker=["A", "B", "C"]))
    for name in builder.CROSS:
        panel[name] = [.01, .03, .2]
    for name in ("anchor1", "anchor19", "anchor20"):
        panel[name] = pd.to_datetime(["2025-12-31T15:00:00Z"] * 3)
    sector = builder.grouped_cross(panel, metadata, "sector")
    industry = builder.grouped_cross(panel, metadata, "industry")
    assert sector["cross_section.returns.log.sector.count"].eq(3).all()
    assert industry.loc[(slice(None), "C"), "cross_section.returns.log.industry.rank_pct"].isna().all()
    peers = builder.peer_inputs(panel, metadata, "industry").set_index("ticker")
    assert peers.loc["A", "industry_peers.intrabar_return"] == pytest.approx(.03)
    assert peers.loc["B", "industry_peers.intrabar_return"] == pytest.approx(.01)
    assert np.isnan(peers.loc["C", "industry_peers.intrabar_return"])


def test_loader_default_hides_retrospective_history_and_checks_hash(tmp_path):
    path = tmp_path / "exploratory/features/A.parquet"
    path.parent.mkdir(parents=True)
    frame = pd.DataFrame(dict(timestamp=pd.to_datetime(["2025-01-01T00:00:00Z"]), ticker="A",
        structural_bar_close=pd.to_datetime(["2025-01-01T01:00:00Z"]), test_value=[1.],
        **{"classification.mask.historical_known": [0.], "classification.mask.retrospective": [1.]}))
    frame.to_parquet(path, index=False)
    receipt = dict(columns=list(frame.columns[3:]), features=dict(path="exploratory/features/A.parquet", sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (tmp_path / "recipe.json").write_text(json.dumps(dict(captured_at=NOW)))
    (tmp_path / "receipts").mkdir()
    (tmp_path / "receipts/A.json").write_text(json.dumps(receipt))
    result = read_sector_features(tmp_path, "A")
    assert result.test_value.isna().all()
    assert result["classification.mask.retrospective"].eq(0).all()
    assert read_sector_features(tmp_path, "A", policy="retrospective").test_value.eq(1).all()
    with pytest.raises(ValueError, match="ticker"):
        read_sector_features(tmp_path, "../A")
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        read_sector_features(tmp_path, "A")
