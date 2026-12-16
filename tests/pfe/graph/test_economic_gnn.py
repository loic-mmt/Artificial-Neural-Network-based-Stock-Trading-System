"""GNN network invariants: temporal safety, directed roles and documentary masks."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from trading_system.data import economic_facts as ef
from trading_system.data import economic_gnn as eg

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("economic_gnn_builder", ROOT / "scripts/pfe/graph/build_us_economic_gnn.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
NOW = "2026-10-15T19:00:00Z"


def facts_frame(rows):
    output = []
    for i, (source, predicate, target, family) in enumerate(rows):
        output.append(dict(fact_id=f"f{i}", series_id=f"f{i}", subject=source, predicate=predicate,
            object=target, scope="Documented test relationship", source_id=f"s{i}",
            evidence_summary="Reviewed evidence", report_line=None, observation_period=None,
            observation_end=None, economic_from=None, economic_to=None, state="existing",
            published_date="2025-10-10", available_at=NOW, verified_at=NOW,
            review_status="verified", point_in_time=False, topology_eligible=True,
            supersedes=None, edge_family=family, relation_status="existing", end_uncertain_from=None))
    return pd.DataFrame(output)


@pytest.fixture
def network():
    facts = facts_frame([("external:S", "supplier", "issuer:A", "supply"),
        ("external:S", "supplier", "issuer:B", "supply"),
        ("issuer:A", "partner", "issuer:C", "technology"),
        ("issuer:B", "partner", "issuer:C", "technology"),
        ("issuer:A", "partner", "nonprofit:X", "social")])
    instruments = pd.DataFrame(dict(ticker=["A", "B", "GOOG", "GOOGL"],
        issuer_id=["issuer:A", "issuer:B", "issuer:C", "issuer:C"], hourly_available=True))
    ids = sorted(set(facts.subject) | set(facts.object))
    entities = pd.DataFrame(dict(entity_id=ids, available_at=NOW))
    measures = pd.DataFrame(columns=ef.MEASURE_COLUMNS)
    return facts, instruments, entities, measures


def test_supplier_roles_projection_and_share_class_identity(network):
    facts, instruments, _, measures = network
    out = eg.features(facts, measures, instruments, "2025-10-14T12:00:00Z", policy="publication_proxy").set_index("ticker")
    assert out.loc["A", "gnn.documented.supplier_count"] == 1
    assert out.loc["A", "gnn.documented.customer_count"] == 0
    assert out.loc["A", "gnn.network.shared_supplier_peer_count"] == 1
    assert out.loc["A", "gnn.network.shared_partner_peer_count"] == 1
    assert out.loc["A", "gnn.network.degree"] == 2
    assert out.loc["A", "gnn.network.family.social.degree"] == 1
    assert out.loc["A", "gnn.network.two_hop_count"] == 1
    pd.testing.assert_series_equal(out.loc["GOOG"], out.loc["GOOGL"], check_names=False)
    projection = eg.stock_projection(facts, instruments)
    assert not projection.source.eq(projection.target).any()
    assert not projection.channel.str.contains("social").any()


def test_duplicate_support_never_increases_adjacency_or_degrees(network):
    facts, instruments, _, measures = network
    duplicate = facts.iloc[[0]].copy()
    duplicate["fact_id"], duplicate["series_id"], duplicate["source_id"] = "second", "second", "another_source"
    combined = pd.concat([facts, duplicate], ignore_index=True)
    edges = eg.economic_edges(combined)
    assert len(edges) == len(facts)
    item = edges.loc[edges.predicate.eq("supplier") & edges.target.eq("issuer:A")].iloc[0]
    assert len(json.loads(item.source_ids)) == 2
    out = eg.features(combined, measures, instruments, "2025-10-14T12:00:00Z", policy="publication_proxy").set_index("ticker")
    assert out.loc["A", "gnn.network.degree"] == 2


def test_gnn_export_requires_non_pit_opt_in_and_explicit_reverse(network):
    facts, _, entities, _ = network
    stamp = "2025-10-14T12:00:00Z"
    assert eg.graph_inputs(facts, entities, stamp).edge_index.shape == (2, 0)
    with pytest.raises(ValueError, match="allow_non_pit"):
        eg.graph_inputs(facts, entities, stamp, policy="publication_proxy")
    graph = eg.graph_inputs(facts, entities, stamp, policy="publication_proxy", allow_non_pit=True)
    reverse = eg.graph_inputs(facts, entities, stamp, policy="publication_proxy", allow_non_pit=True, add_reverse=True)
    assert graph.edge_index.shape == (2, 4)  # social excluded
    assert reverse.edge_index.shape == (2, 8)
    np.testing.assert_array_equal(reverse.edge_index[:, 4:], graph.edge_index[::-1])
    assert np.all(graph.edge_attributes[:, 0] == 1)
    assert not any("USD" in name or "weight" in name for name in graph.edge_attribute_names)


def test_end_month_censored_without_invented_termination_day(network):
    facts, *_ = network
    facts = facts.iloc[[0]].copy()
    facts["economic_to"], facts["end_uncertain_from"] = "2026-09-01", "2026-08-01"
    assert len(eg.asof(facts, "2026-07-31T12:00:00Z", policy="publication_proxy")) == 1
    assert eg.asof(facts, "2026-08-15T12:00:00Z", policy="publication_proxy").empty
    assert eg.asof(facts, "2026-10-01T12:00:00Z", policy="publication_proxy").empty


def test_announced_merger_not_active_ownership(network):
    facts, instruments, _, measures = network
    facts = facts.iloc[[0]].copy()
    facts["subject"], facts["object"], facts["predicate"], facts["state"] = "issuer:A", "issuer:B", "acquisition", "announced"
    out = eg.features(facts, measures, instruments, "2025-10-14T12:00:00Z", policy="publication_proxy").set_index("ticker")
    assert out.loc["A", "gnn.mask.observed"] == 0
    assert out.loc["A", "gnn.network.announced_fact_count"] == 1
    assert np.isnan(out.loc["A", "gnn.network.degree"])


def test_future_sources_leave_all_historical_features_unchanged(network):
    facts, instruments, _, measures = network
    stamp = "2025-10-14T12:00:00Z"
    baseline = eg.features(facts, measures, instruments, stamp, policy="publication_proxy")
    extra = facts.iloc[[0]].copy()
    extra["fact_id"], extra["series_id"], extra["published_date"] = "future", "future", "2026-02-01"
    extra["subject"], extra["object"] = "issuer:A", "issuer:B"
    out = eg.features(pd.concat([facts, extra], ignore_index=True), measures, instruments, stamp, policy="publication_proxy")
    pd.testing.assert_frame_equal(baseline, out)


def test_future_external_node_cannot_change_graph_shape_or_global_pooling(network):
    facts, _, entities, _ = network
    stamp = "2025-10-14T12:00:00Z"
    base = eg.graph_inputs(facts, entities, stamp, policy="publication_proxy", allow_non_pit=True)
    unknown = pd.DataFrame([dict(entity_id="external:future", available_at=NOW)])
    after = eg.graph_inputs(facts, pd.concat([entities, unknown], ignore_index=True), stamp,
                            policy="publication_proxy", allow_non_pit=True)
    assert after.node_ids == base.node_ids
    np.testing.assert_array_equal(after.edge_index, base.edge_index)


def test_relation_embedding_ids_stable_across_decisions_and_filters(network):
    facts, _, entities, _ = network
    first = eg.graph_inputs(facts, entities, "2025-10-14T12:00:00Z",
                            policy="publication_proxy", allow_non_pit=True, families=["supply"])
    all_types = eg.graph_inputs(facts, entities, "2025-10-14T12:00:00Z",
                                policy="publication_proxy", allow_non_pit=True)
    assert first.relation_names == all_types.relation_names == eg.RELATION_NAMES
    assert set(first.edge_type) == {eg.RELATION_NAMES.index("supply:supplier")}


def test_economic_measurements_remain_lossless_per_edge(network):
    facts, _, entities, _ = network
    measures = pd.DataFrame([ef.measurement("f0", "customer_revenue_share", "gte", .1, "fraction", "supplier revenue"),
        ef.measurement("f0", "potential_payment", "lte", 1e9, "USD", "conditional program payment")])
    graph = eg.graph_inputs(facts, entities, "2025-10-14T12:00:00Z", policy="publication_proxy", allow_non_pit=True)
    attributes = eg.edge_measurements(graph, measures, facts)
    assert len(attributes) == 2 and attributes.edge_position.nunique() == 1
    assert attributes.value.isna().all()
    assert set(attributes.unit) == {"fraction", "USD"}
    assert "observation_period" in attributes
    assert np.all(graph.edge_attributes[:, 0] == 1)


def test_unobserved_issuer_not_made_into_isolated_economic_truth(network):
    facts, instruments, _, measures = network
    instruments = pd.concat([instruments, pd.DataFrame([dict(ticker="D", issuer_id="issuer:D", hourly_available=True)])], ignore_index=True)
    out = eg.features(facts, measures, instruments, "2025-10-14T12:00:00Z", policy="publication_proxy").set_index("ticker")
    assert out.loc["D", "gnn.mask.observed"] == 0
    assert out.loc["D", "gnn.network.mask.named_network"] == 0
    assert np.isnan(out.loc["D", "gnn.network.degree"])
    assert np.isnan(out.loc["D", "gnn.network.clustering"])


def test_stage_report2_classifies_by_header_without_positional_guess(tmp_path):
    path = tmp_path / "second.md"
    path.write_text("## Identity\n| Ticker | CIK |\n|---|---|\n| AAA | 123 |\n\n## Facts\n| Ticker | Partner |\n|---|---|\n| AAA | BBB |\n", encoding="utf-8")
    result = builder.stage_report(path)
    assert len(result) == 2
    assert result.review_status.eq("candidate").all()
    assert json.loads(result.iloc[1].raw_cells_json) == {"Ticker": "AAA", "Partner": "BBB"}


def test_cached_states_match_direct_including_recency_boundaries(network):
    facts, instruments, _, measures = network
    times = pd.to_datetime(["2025-10-14T10:00:00Z", "2025-11-10T04:00:00Z", "2026-01-10T10:00:00Z"])
    grid = pd.DataFrame(dict(timestamp=times, structural_bar_close=times + pd.Timedelta("1h"), ticker="A"))
    panels, _, _ = builder.feature_panel(facts, measures, instruments, {"A": grid})
    for row in panels["A"].itertuples():
        direct = eg.features(facts, measures, instruments, row.structural_bar_close, policy="publication_proxy").set_index("ticker").loc["A"]
        actual = panels["A"].loc[panels["A"].timestamp.eq(row.timestamp), list(eg.FEATURE_COLUMNS)].iloc[0]
        np.testing.assert_allclose(actual.astype(float), direct[list(eg.FEATURE_COLUMNS)].astype(float), rtol=1e-6, equal_nan=True)


def test_expiration_nanosecond_boundary_matches_next_real_hour(network):
    facts, instruments, _, measures = network
    facts = facts.copy()
    facts["published_date"] = "2025-02-13"
    expiry = pd.Timestamp("2025-02-14T05:00:00Z") + pd.Timedelta(days=550)
    assert len(eg.asof(facts, expiry, policy="publication_proxy")) == len(facts)
    assert eg.asof(facts, expiry + pd.Timedelta("1ns"), policy="publication_proxy").empty
    times = pd.DatetimeIndex([expiry - pd.Timedelta("1h"), expiry])
    grid = pd.DataFrame(dict(timestamp=times, ticker="A", structural_bar_close=times + pd.Timedelta("1h")))
    panels, _, _ = builder.feature_panel(facts, measures, instruments, {"A": grid})
    for row in panels["A"].itertuples():
        direct = eg.features(facts, measures, instruments, row.structural_bar_close, policy="publication_proxy").set_index("ticker").loc["A"]
        actual = panels["A"].loc[panels["A"].timestamp.eq(row.timestamp), list(eg.FEATURE_COLUMNS)].iloc[0]
        np.testing.assert_allclose(actual.astype(float), direct[list(eg.FEATURE_COLUMNS)].astype(float), rtol=1e-6, equal_nan=True)


def test_registered_loader_rejects_corruption_traversal_and_requires_opt_in(tmp_path):
    root = tmp_path
    path = root / "exploratory/publication_proxy/A.parquet"
    path.parent.mkdir(parents=True)
    row = dict.fromkeys(eg.FEATURE_COLUMNS, 1.)
    frame = pd.DataFrame([dict(row, ticker="A", timestamp=pd.Timestamp("2025-11-01T10:00:00Z"), structural_bar_close=pd.Timestamp("2025-11-01T11:00:00Z"))])
    frame.to_parquet(path, index=False)
    (root / "manifest.json").write_text(json.dumps([dict(path="exploratory/publication_proxy/A.parquet", sha256=eg.file_sha256(path))]))
    (root / "recipe.json").write_text(json.dumps(dict(captured_at=NOW)))
    assert eg.read_features(root, "A")["gnn.mask.observed"].eq(0).all()
    with pytest.raises(ValueError, match="allow_non_pit"):
        eg.read_features(root, "A", policy="publication_proxy")
    assert eg.read_features(root, "A", policy="publication_proxy", allow_non_pit=True)["gnn.mask.observed"].eq(1).all()
    with pytest.raises(ValueError):
        eg.read_features(root, "../A")
    with pytest.raises(ValueError, match="escapes"):
        eg.registered_path(root, "../secret.parquet")
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        eg.read_features(root, "A")


def test_builder_end_to_end_resume_parent_clocks_and_stock_gnn_bridge(network, tmp_path, monkeypatch):
    facts, instruments, entities, measures = network
    base = tmp_path / "base"
    base.mkdir()
    entities = entities.assign(label=entities.entity_id, node_type="company", hourly_available=False,
                               identity_policy="test_proxy")
    sources = pd.DataFrame([dict(source_id=row.source_id, published_date=row.published_date,
        verified_at=NOW, url="https://example.com/" + row.source_id, evidence_quote="Test evidence",
        locator="Test section") for row in facts.itertuples()])
    frames = dict(facts=facts[list(ef.FACT_COLUMNS)], measurements=measures, entities=entities,
                  instruments=instruments, sources=sources,
                  review_queue=pd.DataFrame([dict(report_line=9, review_status="candidate")]))
    times = pd.to_datetime(["2025-11-01T10:00:00Z", "2025-11-02T10:00:00Z"])
    for ticker in instruments.ticker:
        frames[f"exploratory/publication_proxy/{ticker}"] = pd.DataFrame(dict(
            timestamp=times, ticker=ticker, structural_bar_close=times + pd.Timedelta("1h")))
    manifest = []
    for name, frame in frames.items():
        path = base / (name + ".parquet")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False)
        manifest.append(dict(path=name + ".parquet", sha256=eg.file_sha256(path)))
    (base / "manifest.json").write_text(json.dumps(manifest))
    (base / "recipe.json").write_text("{}")
    curation = dict(sources={"new": dict(url="https://example.com/new", published_date="2025-10-20",
        summary="New partner evidence", locator="Announcement")}, claims=[dict(doc="new", subject="A",
        predicate="partner", object="new_company", scope="Distinct named partner", edge_family="commercial")])
    config = tmp_path / "curation.json"
    config.write_text(json.dumps(curation))
    report = tmp_path / "research.md"
    report.write_text("| Ticker | Claim |\n|---|---|\n| A | candidate |\n")
    monkeypatch.setattr(builder, "REPORTS", (report,))
    out = tmp_path / "output"
    args = ["--base", str(base), "--curation", str(config), "--output-dir", str(out)]
    result = builder.main(args)
    assert result["feature_rows"] == 8
    assert result["hourly_tickers"] == 4
    panel = pd.read_parquet(out / "exploratory/publication_proxy/A.parquet")
    assert panel[list(eg.FEATURE_COLUMNS)].dtypes.eq(np.dtype("float32")).all()
    imported = pd.read_parquet(out / "facts.parquet")
    assert imported.loc[imported.source_id.ne("new"), "available_at"].eq(NOW).all()
    assert imported.loc[imported.source_id.eq("new"), "available_at"].eq(result["captured_at"]).all()
    stamp = "2025-11-02T12:00:00Z"
    graph = eg.read_graph(out, stamp, policy="publication_proxy", allow_non_pit=True)
    # This legacy v3 fixture intentionally carries no family annotations:
    # its five old generic relationships plus the new reviewed one are retained.
    assert graph.edge_index.shape[1] == 6
    with pytest.raises(ValueError, match="share classes"):
        eg.stock_graph_snapshot(out, ["A", "GOOG", "GOOGL"], stamp, channel="direct:technology:partner")
    old_gnn = eg.stock_graph_snapshot(out, ["A", "GOOG"], stamp, channel="direct:partnership:partner",
        policy="publication_proxy", allow_non_pit=True)
    assert old_gnn.edge_index.shape == (2, 1)
    np.testing.assert_array_equal(old_gnn.edge_weight, [1.])
    path = out / "exploratory/publication_proxy/A.parquet"
    modified = path.stat().st_mtime_ns
    assert builder.main(args + ["--resume"]) == result
    assert path.stat().st_mtime_ns == modified
    # Parent fact corruption is detected even when outputs themselves are intact.
    (base / "facts.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="changed"):
        builder.main(args + ["--resume"])
    assert not (out / ".writer.lock").exists()


def test_unknown_publication_age_is_masked_in_finite_gnn_tensors(network):
    facts, _, entities, _ = network
    facts = facts.iloc[[0]].copy()
    facts["published_date"] = None
    graph = eg.graph_inputs(facts, entities, NOW)
    assert graph.edge_index.shape[1] == 1
    assert np.isfinite(graph.edge_attributes).all()
    assert graph.edge_attributes[0, 1] == 0
    assert graph.edge_attributes[0, 2] == 0


def test_temporal_perimeter_change_not_retroactive(network):
    facts, *_ = network
    original = facts.iloc[[0]].copy()
    original["series_id"] = "perimeter"
    changed = original.copy()
    changed["fact_id"] = "perimeter_change"
    changed["published_date"] = "2026-06-29"
    changed["state"] = "terminated"
    history = pd.concat([original, changed], ignore_index=True)
    before = eg.asof(history, "2026-06-29T15:00:00Z", policy="publication_proxy")
    assert len(before) == 1
    assert eg.asof(history, "2026-06-30T04:00:00Z", policy="publication_proxy").empty


@pytest.mark.parametrize("policy", ["strict", "publication_proxy"])
def test_graph_store_checks_once_caches_structure_and_updates_age(network, tmp_path, policy):
    from trading_system.data.economic_gnn_store import EconomicGraphStore
    facts, _, entities, _ = network
    files = []
    for name, frame in (("facts", facts), ("entities", entities)):
        path = tmp_path / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files.append(dict(path=path.name, sha256=eg.file_sha256(path)))
    (tmp_path / "manifest.json").write_text(json.dumps(files))
    store = EconomicGraphStore(tmp_path, policy=policy, allow_non_pit=True)
    start = NOW if policy == "strict" else "2025-10-14T12:00:00Z"
    first = store.graph(start)
    later = pd.Timestamp(start) + pd.Timedelta("1h")
    second = store.graph(later)
    direct = eg.graph_inputs(facts, entities, later, policy=policy, allow_non_pit=True)
    assert store.state_builds == 1
    assert second.node_ids == direct.node_ids
    np.testing.assert_array_equal(second.edge_index, direct.edge_index)
    np.testing.assert_allclose(second.edge_attributes, direct.edge_attributes, rtol=1e-6)
    if len(second.edge_type):
        second.edge_index[:] = 0
        np.testing.assert_array_equal(store.graph(later).edge_index, direct.edge_index)
    # Evidence is intentionally already in memory: no file reads per query.
    (tmp_path / "facts.parquet").write_bytes(b"broken")
    assert store.graph(later).decision_at == later
    with pytest.raises(ValueError, match="changed"):
        EconomicGraphStore(tmp_path, policy=policy, allow_non_pit=True)


def test_graph_store_expiry_and_non_pit_opt_in(network, tmp_path):
    from trading_system.data.economic_gnn_store import EconomicGraphStore
    facts, _, entities, _ = network
    files = []
    for name, frame in (("facts", facts), ("entities", entities)):
        path = tmp_path / (name + ".parquet")
        frame.to_parquet(path, index=False)
        files.append(dict(path=path.name, sha256=eg.file_sha256(path)))
    (tmp_path / "manifest.json").write_text(json.dumps(files))
    with pytest.raises(ValueError, match="allow_non_pit"):
        EconomicGraphStore(tmp_path, policy="publication_proxy")
    store = EconomicGraphStore(tmp_path, policy="publication_proxy", allow_non_pit=True)
    expiry = pd.Timestamp("2025-10-11T04:00:00Z") + pd.Timedelta(days=550)
    assert store.graph(expiry).edge_index.shape[1] == 4
    assert store.graph(expiry + pd.Timedelta("1ns")).edge_index.shape[1] == 0
