import argparse
import copy
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from trading_system.data import economic_facts as ef

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("economic_fact_builder", ROOT / "scripts/pfe/graph/build_us_economic_facts.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)
NOW = "2026-10-15T17:00:00Z"


@pytest.fixture
def bundle(tmp_path):
    base = tmp_path / "base"
    (base / "gnn").mkdir(parents=True)
    (base / "receipts").mkdir()
    meta = pd.DataFrame(dict(ticker=["AAA", "BBB", "GOOG", "GOOGL"], sector_canonical="technology", hourly_available=True))
    meta.to_parquet(base / "classifications.parquet", index=False)
    pd.DataFrame(dict(entity_id=["sector:technology"], label=["Technology"])).to_parquet(base / "gnn/nodes.parquet", index=False)
    rows = []
    for t in meta.ticker:
        rows.append(dict(source_entity_id="stock:" + t, target_entity_id="sector:technology", relation_type="classified_sector",
            source_id="metadata", evidence_quote="Static metadata", state="existing", weight=np.nan, weight_basis="unknown"))
    for t in ("GOOG", "GOOGL"):
        rows.append(dict(source_entity_id="stock:" + t, target_entity_id="stock:AAA", relation_type="partner",
            source_id="old", evidence_quote="One corporate contract, two share proxies", state="existing", weight=np.nan, weight_basis="unknown"))
    pd.DataFrame(rows).to_parquet(base / "gnn/relations.parquet", index=False)
    (base / "gnn/sources.json").write_text(json.dumps([dict(id="old", url="https://example.com/old", published_date=None, excerpts=["Evidence"])]))
    (base / "recipe.json").write_text("{}")
    text = "| group | retained | missing |\n|---|---|---|\n| Technology | AAA | BBB |\n\n| ticker | identity |\n|---|---|\n| AAA | Issuer |\n\n| source | claim |\n|---|---|\n| AAA -> BBB | User report candidate |\n"
    candidates = ef.parse_research_report(text)
    line = int(candidates.loc[candidates.table_kind.eq("fact"), "report_line"].iloc[0])
    curation = dict(report_sha256=builder.digest(None), sources={"reviewed": dict(url="https://example.com/primary",
        published_date="2025-03-08", period_end="2024-12-31", quote="Primary evidence", locator="Note 1")}, claims=[
        dict(line=line, doc="reviewed", subject="AAA", predicate="supplier", object="BBB", scope="Consolidated revenue",
             quantities=[["customer_revenue_share", "gte", .1, "fraction", "AAA consolidated FY2024 revenue"]])])
    return dict(base=base, text=text, candidates=candidates, curation=curation, line=line)


def build(bundle, curation=None):
    return builder.build_bundle(bundle["base"], bundle["candidates"], curation or bundle["curation"], NOW)


@pytest.mark.parametrize("op,amount,value,estimate,lower,upper", [
    ("eq", .2, .2, None, .2, .2), ("approx", .17, None, .17, None, None),
    ("gt", .1, None, None, .1, None), ("gte", .1, None, None, .1, None),
    ("lt", .1, None, None, None, .1), ("lte", .1, None, None, None, .1),
    ("range", [.5, .6], None, None, .5, .6),
    ("qualitative", "all_in_scope", None, None, None, None),
    ("unknown", None, None, None, None, None),
])
def test_lossless_measurement_operators(op, amount, value, estimate, lower, upper):
    row = ef.measurement("f", "metric", op, amount, "fraction", "explicit scope")
    assert (row["value"], row["estimate"], row["lower_bound"], row["upper_bound"]) == (value, estimate, lower, upper)
    assert row["lower_inclusive"] == (op in ("eq", "gte", "range"))
    assert row["upper_inclusive"] == (op in ("eq", "lte", "range"))


def test_staging_preserves_raw_claims_and_never_certifies_them(bundle):
    staged = bundle["candidates"]
    assert staged.review_status.eq("candidate").all()
    assert staged.source_url.isna().all()
    assert json.loads(staged.iloc[-1].raw_cells_json)["claim"] == "User report candidate"
    assert staged.table_kind.tolist() == ["coverage", "identity", "fact"]
    with pytest.raises(ValueError, match="Malformed"):
        ef.parse_research_report("|a|b|\n|--|--|\n|a|b|c|")


def test_verified_import_retains_bounds_and_deduplicates_share_classes(bundle):
    facts, measures, entities, sources, instruments, staged = build(bundle)
    assert measures.value.isna().all() and measures.lower_bound.eq(.1).all()
    assert facts.loc[facts.predicate.eq("partner")].shape[0] == 1
    assert instruments.loc[instruments.ticker.isin(["GOOG", "GOOGL"]), "issuer_id"].nunique() == 1
    assert entities.loc[entities.entity_id.eq("stock:GOOG"), "hourly_available"].all()
    assert staged.loc[staged.table_kind.eq("fact"), "review_status"].eq("verified").all()
    assert ef.validate_bundle(facts, measures, entities, sources)


@pytest.mark.parametrize("field,value,match", [
    ("review_status", "candidate", "Candidate"), ("subject", "missing", "endpoint"),
    ("source_id", "missing", "source"), ("available_at", "2020-01-01T00:00:00Z", "verification"),
    ("published_date", "2025", "ISO date"), ("point_in_time", True, "does not certify"),
    ("economic_to", "2000-01-01", None),
])
def test_validation_rejects_false_provenance(bundle, field, value, match):
    facts, measures, entities, sources, *_ = build(bundle)
    row = facts.index[facts.source_id.eq("reviewed")][0]
    if field == "economic_to":
        facts.loc[row, "economic_from"] = "2025-01-01"
    facts.loc[row, field] = value
    with pytest.raises(ValueError, match=match):
        ef.validate_bundle(facts, measures, entities, sources)


def test_unknown_weights_and_mixed_dimensions_not_cast_to_adjacency(bundle):
    curation = copy.deepcopy(bundle["curation"])
    curation["claims"][0]["quantities"] += [["profit_share", "eq", .5, "fraction", "profits, not revenue"],
        ["funding", "eq", 40000000, "USD", "upfront payment"], ["cost_share", "range", [.5, .6], "fraction", "study costs"]]
    facts, measures, entities, *_ = build(bundle, curation)
    graph = ef.build_economic_graph(facts, entities, NOW, policy="retrospective")
    assert np.all(graph.message_presence_weight == 1)
    assert set(measures.unit) == {"fraction", "USD"}
    assert measures.loc[measures.metric.eq("cost_share"), "value"].isna().all()
    assert measures.loc[measures.metric.eq("cost_share"), "lower_bound"].eq(.5).all()
    broken = measures.copy()
    broken.loc[broken.metric.eq("customer_revenue_share"), "value"] = .1
    with pytest.raises(ValueError, match="not an exact"):
        ef.validate_bundle(facts, broken, entities, build(bundle)[3])


def test_group_economic_weight_cannot_be_broadcast(bundle):
    curation = copy.deepcopy(bundle["curation"])
    curation["claims"][0].pop("object")
    curation["claims"][0]["objects"] = ["AAA", "BBB"]
    with pytest.raises(ValueError, match="broadcast"):
        build(bundle, curation)


def test_asof_publication_strict_and_dst_boundaries(bundle):
    facts, _, entities, *_ = build(bundle)
    assert ef.facts_asof(facts, "2025-03-09T04:59:59Z", policy="publication_proxy").empty
    assert len(ef.facts_asof(facts, "2025-03-09T05:00:00Z", policy="publication_proxy")) == 1
    assert ef.facts_asof(facts, "2025-03-09T05:00:00Z").empty
    assert ef.build_economic_graph(facts, entities, "2025-03-09T05:00:00Z").edge_index.shape == (2, 0)
    facts.loc[facts.source_id.eq("reviewed"), "published_date"] = "2025-03-09"
    assert len(ef.facts_asof(facts, "2025-03-10T04:00:00Z", policy="publication_proxy")) == 1


def test_old_document_receipt_does_not_refresh_economic_evidence(bundle):
    facts, *_ = build(bundle)
    facts.loc[facts.source_id.eq("reviewed"), "published_date"] = "2020-01-01"
    selected = ef.facts_asof(facts, NOW)
    assert not selected.source_id.eq("reviewed").any()
    assert ef.facts_asof(facts, NOW, max_age_days=None).source_id.eq("reviewed").any()


def test_announcements_never_automatically_activate(bundle):
    facts, *_ = build(bundle)
    facts.loc[facts.source_id.eq("reviewed"), "state"] = "announced"
    assert ef.facts_asof(facts, "2025-03-10T12:00:00Z", policy="publication_proxy").empty
    assert len(ef.facts_asof(facts, "2025-03-10T12:00:00Z", policy="publication_proxy", include_announced=True)) == 1


def test_termination_does_not_resurrect_after_evidence_expiration(bundle):
    facts, *_ = build(bundle)
    original = facts.loc[facts.source_id.eq("reviewed")].copy()
    terminal = original.copy()
    terminal["fact_id"] = "terminal"
    terminal["state"] = "terminated"
    terminal["published_date"] = "2025-04-01"
    terminal["supersedes"] = original.fact_id.iloc[0]
    history = pd.concat([original, terminal], ignore_index=True)
    assert len(ef.facts_asof(history, "2025-03-15T00:00:00Z", policy="publication_proxy")) == 1
    assert ef.facts_asof(history, "2025-05-01T00:00:00Z", policy="publication_proxy").empty
    assert ef.facts_asof(history, "2027-01-01T00:00:00Z", policy="publication_proxy").empty


def test_features_unknown_vs_documented_and_issuer_classes_equal(bundle):
    facts, measures, _, _, instruments, _ = build(bundle)
    out = ef.issuer_features(facts, measures, instruments, "2025-03-10T12:00:00Z", policy="publication_proxy").set_index("ticker")
    assert out.loc["AAA", "gnn.customer_share.named_lower_bound"] == .1
    assert np.isnan(out.loc["AAA", "gnn.customer_share.named_exact"])
    assert out.loc["BBB", "gnn.documented.supplier_count"] == 1
    assert out.loc["GOOG", "gnn.mask.observed"] == 0
    assert np.isnan(out.loc["GOOG", "gnn.documented.supplier_count"])
    pd.testing.assert_series_equal(out.loc["GOOG"], out.loc["GOOGL"], check_names=False)


def test_customer_licensee_is_not_an_inferred_physical_supplier(bundle):
    curation = copy.deepcopy(bundle["curation"])
    curation["claims"][0]["predicate"] = "customer_licensee"
    facts, measures, _, _, instruments, _ = build(bundle, curation)
    out = ef.issuer_features(facts, measures, instruments, "2025-03-10T12:00:00Z", policy="publication_proxy").set_index("ticker")
    assert out.loc["BBB", "gnn.documented.supplier_count"] == 0
    assert out.loc["BBB", "gnn.documented.commercial_provider_count"] == 1
    assert out.loc["AAA", "gnn.documented.customer_licensee_count"] == 1


def test_future_publication_cannot_be_verified_before_its_date(bundle):
    facts, measures, entities, sources, *_ = build(bundle)
    facts.loc[facts.source_id.eq("reviewed"), "published_date"] = "2027-01-01"
    sources.loc[sources.source_id.eq("reviewed"), "published_date"] = "2027-01-01"
    with pytest.raises(ValueError, match="publication date"):
        ef.validate_bundle(facts, measures, entities, sources)


def test_newer_anonymous_fiscal_period_wins_without_guessing_identity(bundle):
    curation = copy.deepcopy(bundle["curation"])
    claim = curation["claims"][0]
    claim.update(predicate="concentration", object="anonymous:AAA_2023_A", observed="2023-12-31", topology=False,
                 quantities=[["customer_revenue_share", "eq", .3, "fraction", "FY2023 revenue"]])
    new = copy.deepcopy(claim)
    new.update(object="anonymous:AAA_2024_A", observed="2024-12-31", scope="Newer observed fiscal period",
               quantities=[["customer_revenue_share", "approx", .2, "fraction", "FY2024 revenue"]])
    curation["claims"].append(new)
    facts, measures, _, _, instruments, _ = build(bundle, curation)
    row = ef.issuer_features(facts, measures, instruments, "2025-03-10T12:00:00Z", policy="publication_proxy").set_index("ticker").loc["AAA"]
    assert np.isnan(row["gnn.customer_share.anonymous_exact"])
    assert row["gnn.customer_share.anonymous_approx"] == .2


def test_feature_change_point_broadcast_matches_direct_asof_and_future_invariance(bundle):
    facts, measures, _, _, instruments, _ = build(bundle)
    times = pd.Series(pd.to_datetime(["2025-10-14T10:00:00Z", "2025-10-14T11:00:00Z"]))
    panels, _ = builder.feature_panel(facts, measures, instruments, {"AAA": times})
    for row in panels["AAA"].itertuples():
        direct = ef.issuer_features(facts, measures, instruments, row.structural_bar_close, policy="publication_proxy").set_index("ticker").loc["AAA"]
        actual = panels["AAA"].loc[panels["AAA"].timestamp.eq(row.timestamp), list(ef.FEATURE_COLUMNS)].iloc[0]
        np.testing.assert_allclose(actual.astype(float), direct[list(ef.FEATURE_COLUMNS)].astype(float), equal_nan=True)
    future = facts.loc[facts.source_id.eq("reviewed")].copy()
    future["fact_id"] = "future"
    future["series_id"] = "future"
    future["published_date"] = "2026-06-01"
    future["scope"] = "Future event"
    after, _ = builder.feature_panel(pd.concat([facts, future], ignore_index=True), measures, instruments, {"AAA": times})
    pd.testing.assert_frame_equal(panels["AAA"], after["AAA"])


def test_end_to_end_manifest_resume_and_protected_loader(bundle, tmp_path, monkeypatch):
    base = bundle["base"]
    monkeypatch.setattr(builder, "BASE", base)
    times = pd.Series(pd.to_datetime(["2025-10-14T10:00:00Z", "2025-10-15T10:00:00Z"]))
    for ticker in ("AAA", "BBB", "GOOG", "GOOGL"):
        frame = pd.DataFrame(dict(timestamp=times, ticker=ticker, structural_bar_close=times + pd.Timedelta("1h")))
        path = base / "features" / (ticker + ".parquet")
        path.parent.mkdir(exist_ok=True)
        frame.to_parquet(path, index=False)
        (base / "receipts" / (ticker + ".json")).write_text(json.dumps(dict(features=dict(path="features/" + path.name, sha256=builder.sha256(path)))))
    report = tmp_path / "research.md"
    report.write_text(bundle["text"], encoding="utf-8")
    curation = copy.deepcopy(bundle["curation"])
    curation["report_sha256"] = builder.sha256(report)
    config = tmp_path / "curation.json"
    config.write_text(json.dumps(curation))
    output = tmp_path / "output"
    args = ["--report", str(report), "--curation", str(config), "--output-dir", str(output)]
    result = builder.main(args)
    assert result["feature_rows"] == 8
    strict = ef.read_economic_features(output, "AAA")
    assert strict["gnn.mask.observed"].eq(0).all()
    assert strict["gnn.documented.customer_count"].isna().all()
    proxy = ef.read_economic_features(output, "AAA", policy="publication_proxy")
    assert proxy["gnn.customer_share.named_lower_bound"].eq(.1).all()
    path = output / "exploratory/publication_proxy/AAA.parquet"
    before = path.stat().st_mtime_ns
    assert builder.main(args + ["--resume"]) == result
    assert path.stat().st_mtime_ns == before
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        builder.main(args + ["--resume"])
    with pytest.raises(ValueError, match="checksum"):
        ef.read_economic_features(output, "AAA")
    assert not (output / ".writer.lock").exists()
    with pytest.raises(ValueError, match="ticker"):
        ef.read_economic_features(output, "../AAA")
