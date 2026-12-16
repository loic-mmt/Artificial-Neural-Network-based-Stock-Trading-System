"""Continued ticker research must improve evidence, not erase uncertainty."""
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
import scripts.pfe.graph.build_us_economic_gnn as builder
from scripts.pfe.graph.audit_us_economic_gnn import compare_panels, retained_records

DELTA = json.loads((ROOT / "configs/data/archive/us_economic_gnn_v3.json").read_text(encoding="utf-8"))


@pytest.fixture
def continuation(tmp_path):
    now = "2026-10-15T19:00:00Z"
    row = dict.fromkeys(ef.FACT_COLUMNS)
    row.update(fact_id="old", series_id="old", subject="issuer:A", predicate="supplier",
        object="issuer:B", scope="Commercial lessor, not physical supply", source_id="old_source",
        evidence_summary="Existing evidence", state="existing", published_date="2025-10-01",
        available_at=now, verified_at=now, review_status="verified", point_in_time=False,
        topology_eligible=True, economic_to="2026-09-01", edge_family="commercial",
        end_uncertain_from="2026-08-01", relation_status="terminating",
        origin_report="original_review.md", support_kind="independent_primary_source_review")
    facts = pd.DataFrame([row])
    frames = dict(facts=facts, measurements=pd.DataFrame(columns=ef.MEASURE_COLUMNS),
        entities=pd.DataFrame(dict(entity_id=["issuer:A", "issuer:B"], label=["A", "B"],
            node_type="issuer", available_at=now, hourly_available=True, identity_policy="explicit_proxy")),
        sources=pd.DataFrame([dict(source_id="old_source", url="https://example.com/old",
            published_date="2025-10-01", verified_at=now, evidence_quote="Original review", locator="p1")]),
        instruments=pd.DataFrame(dict(ticker=["A", "B"], issuer_id=["issuer:A", "issuer:B"], hourly_available=True)))
    records = []
    for name, frame in frames.items():
        path = tmp_path / (name + ".parquet")
        frame.to_parquet(path, index=False)
        records.append(dict(path=path.name, sha256=eg.file_sha256(path)))
    (tmp_path / "manifest.json").write_text(json.dumps(records), encoding="utf-8")
    delta = dict(sources={"new_source": dict(url="https://example.com/new", published_date="2026-06-01",
        summary="New dated evidence", locator="p2")}, claims=[dict(doc="new_source", subject="A",
        predicate="partner", object="new_partner", edge_family="technology", scope="New operating collaboration")])
    return tmp_path, frames, delta


def test_continuation_preserves_clocks_families_endings_and_source_metadata(continuation):
    base, parent, delta = continuation
    new_now = "2026-10-16T00:00:00Z"
    facts, measures, entities, sources, instruments = builder.extend_bundle(base, delta, new_now)
    retained_records(parent["facts"], facts, "fact_id")
    retained_records(parent["sources"], sources, "source_id")
    retained_records(parent["entities"], entities, "entity_id")
    assert facts.loc[facts.source_id.eq("new_source"), "available_at"].eq(new_now).all()
    old = facts.loc[facts.fact_id.eq("old")].iloc[0]
    assert old.edge_family == "commercial"
    assert old.end_uncertain_from == "2026-08-01"
    assert eg.asof(facts, "2026-08-15T00:00:00Z", policy="publication_proxy").fact_id.tolist() != ["old"]
    assert "old" not in set(eg.asof(facts, "2026-08-15T00:00:00Z", policy="publication_proxy").fact_id)


def test_audit_detects_mutated_legacy_provenance(continuation):
    _, parent, _ = continuation
    changed = parent["facts"].copy()
    changed.loc[0, "available_at"] = "2025-10-01T00:00:00Z"
    with pytest.raises(AssertionError):
        retained_records(parent["facts"], changed, "fact_id")


def panels():
    left = pd.DataFrame({column: np.array([np.nan, np.nan], dtype="float32") for column in eg.FEATURE_COLUMNS})
    for column in eg.FEATURE_COLUMNS:
        if ".mask." in column:
            left[column] = np.float32(0)
    left["timestamp"] = pd.date_range("2025-11-01", periods=2, freq="h", tz="UTC")
    left["structural_bar_close"] = left.timestamp + pd.Timedelta("1h")
    left["ticker"] = "A"
    right = left.copy()
    right.loc[1, ["gnn.mask.observed", "gnn.network.mask.named_network"]] = 1.
    right.loc[1, "gnn.network.degree"] = 1.
    return left, right


def test_missingness_audit_counts_real_fills_not_mask_values():
    left, right = panels()
    fields, report = compare_panels(left, right)
    assert int(fields.nan_to_value.sum()) == 1
    assert report["gained_observed_bars"] == 1
    assert report["gained_named_network_bars"] == 1
    assert report["lost_observed_bars"] == 0
    assert right["gnn.customer_share.named_exact"].isna().all()


@pytest.mark.parametrize("change", ["keys", "infinite", "nonbinary"])
def test_missingness_audit_refuses_unsafe_inputs(change):
    left, right = panels()
    if change == "keys":
        right.loc[0, "ticker"] = "B"
    elif change == "infinite":
        right.loc[0, "gnn.network.degree"] = np.inf
    else:
        right.loc[0, "gnn.mask.observed"] = 0.5
    with pytest.raises((ValueError, AssertionError)):
        compare_panels(left, right)


def test_curated_delta_is_separate_dated_and_dimensionally_scoped():
    old = json.loads((ROOT / "configs/data/archive/us_economic_gnn_v2.json").read_text(encoding="utf-8"))
    assert not (set(old["sources"]) & set(DELTA["sources"]))
    assert set(c["doc"] for c in DELTA["claims"]) == set(DELTA["sources"])
    for doc in DELTA["sources"].values():
        assert doc["url"].startswith("https://")
        assert ef._date(doc["published_date"]) <= "2026-10-16"
        assert doc["summary"] and doc["locator"]
    for claim in DELTA["claims"]:
        assert claim["edge_family"] in eg.FAMILIES
        assert claim["predicate"] in ef.PREDICATES
        for quantity in claim.get("quantities", []):
            result = ef.measurement("test", *quantity)
            assert result["unit"] and result["denominator"]
        if claim.get("state") == "announced":
            assert claim.get("topology") is False


def test_hershey_denominators_and_synchrony_group_not_misassigned():
    hsy = next(c for c in DELTA["claims"] if c["subject"] == "HSY" and c["predicate"] == "concentration")
    sales, receivables = hsy["quantities"]
    assert sales[0:4] == ["customer_revenue_share", "approx", 0.27, "fraction"]
    assert receivables[0:4] == ["receivables_share", "approx", 0.16, "fraction"]
    assert sales[4] != receivables[4]
    assert all(not c.get("quantities") for c in DELTA["claims"] if c["doc"] == "syf_10k25")


def test_post_cutoff_publication_cannot_fill_pilot_end():
    doc = DELTA["sources"]["shw_low26"]
    facts = pd.DataFrame([dict(published_date=doc["published_date"])])
    assert eg.publication_clocks(facts).iloc[0] == pd.Timestamp("2026-10-14T04:00:00Z")
    assert eg.publication_clocks(facts).iloc[0] > pd.Timestamp(builder.END)
