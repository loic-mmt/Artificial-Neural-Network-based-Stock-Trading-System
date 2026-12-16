"""Third research round: named counterparts do not justify invented weights."""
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

DELTA = json.loads((ROOT / "configs/data/active/us_economic_gnn_v4.json").read_text(encoding="utf-8"))
RECEIVED = "2026-10-16T12:00:00Z"  # Synthetic fixture, not a historical capture.


def claims(document):
    return [claim for claim in DELTA["claims"] if claim["doc"] == document]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    base = tmp_path_factory.mktemp("economic-v6")
    aliases = DELTA.get("aliases", {})
    tickers = sorted({c[side] for c in DELTA["claims"] for side in ("subject", "object")
                      if c[side].isupper() and c[side] not in aliases})
    instruments = pd.DataFrame(dict(ticker=tickers, issuer_id=["issuer:" + t for t in tickers],
                                    hourly_available=True))
    entities = pd.DataFrame(dict(entity_id=instruments.issuer_id, label=tickers,
        node_type="issuer", available_at=RECEIVED, hourly_available=True,
        identity_policy="synthetic_test_identity"))
    old = dict.fromkeys(ef.FACT_COLUMNS)
    old.update(fact_id="legacy", series_id="legacy", subject="issuer:ABT", predicate="partner",
        object="issuer:APD", source_id="legacy_source", evidence_summary="Synthetic legacy evidence",
        scope="Fixture only", state="existing", published_date="2025-09-01",
        available_at=RECEIVED, verified_at=RECEIVED, review_status="verified",
        point_in_time=False, topology_eligible=True)
    sources = pd.DataFrame([dict(source_id="legacy_source", url="https://example.org/legacy",
        published_date="2025-09-01", verified_at=RECEIVED, evidence_quote="Synthetic legacy evidence",
        locator="Fixture only")])
    frames = dict(facts=pd.DataFrame([old]), measurements=pd.DataFrame(columns=ef.MEASURE_COLUMNS),
                  entities=entities, sources=sources, instruments=instruments)
    manifest = []
    for name, frame in frames.items():
        path = base / (name + ".parquet")
        frame.to_parquet(path, index=False)
        manifest.append(dict(path=path.name, sha256=eg.file_sha256(path)))
    (base / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return builder.extend_bundle(base, DELTA, RECEIVED)


def test_delta_has_new_dated_sources_and_scoped_measurements():
    assert len(DELTA["sources"]) == 29
    assert len(DELTA["claims"]) == 51
    assert sum(len(c.get("quantities", [])) for c in DELTA["claims"]) == 19
    assert {c["doc"] for c in DELTA["claims"]} == set(DELTA["sources"])
    for version in (2, 3):
        prior = json.loads((ROOT / f"configs/data/archive/us_economic_gnn_v{version}.json").read_text(encoding="utf-8"))
        assert set(prior["sources"]).isdisjoint(DELTA["sources"])
        assert {s["url"] for s in prior["sources"].values()}.isdisjoint(
            s["url"] for s in DELTA["sources"].values())
    for source in DELTA["sources"].values():
        assert source["url"].startswith("https://")
        assert "2025-01-01" <= ef._date(source["published_date"]) <= "2026-10-16"
        assert source["locator"] and source["summary"]
    for claim in DELTA["claims"]:
        assert claim["predicate"] in ef.PREDICATES
        assert claim["edge_family"] in eg.FAMILIES
        for quantity in claim.get("quantities", []):
            measure = ef.measurement("fixture", *quantity)
            assert measure["unit"] and measure["denominator"]
        if claim["object"].startswith(("group:", "context:")):
            assert claim.get("topology") is False


@pytest.mark.parametrize("ticker", ["ABT", "APD", "COF", "GIS", "ISRG", "NKE", "PSA", "SPG", "UNH"])
def test_nine_previous_named_network_gaps_have_real_counterparts(bundle, ticker):
    facts, _, _, _, _ = bundle
    selected = eg.asof(facts, "2026-10-13T20:00:00Z", policy="publication_proxy")
    edges = eg.economic_edges(selected)
    assert (edges.source.eq("issuer:" + ticker) | edges.target.eq("issuer:" + ticker)).any()


def test_nasa_individual_ceiling_not_combined_award_or_realized_revenue(bundle):
    facts, measures, *_ = bundle
    award = facts.loc[facts.source_id.eq("apd_nasa_award25")].iloc[0]
    amounts = measures.loc[measures.fact_id.eq(award.fact_id)].set_index("metric")
    value = amounts.loc["published_contract_value_ceiling"]
    assert value.operator == "approx" and value.estimate == 144400000
    assert pd.isna(value.value)
    assert amounts.loc["published_hydrogen_quantity_ceiling", "estimate"] == 36500000
    assert amounts.loc["optional_extension_count", "value"] == 3
    assert award.economic_from == "2025-12-01" and award.economic_to == "2027-12-01"
    assert award.fact_id not in set(eg.asof(facts, "2025-11-25T12:00:00Z", policy="publication_proxy").fact_id)
    assert award.fact_id in set(eg.asof(facts, "2025-12-02T12:00:00Z", policy="publication_proxy").fact_id)


def test_fosun_majority_is_qualitative_not_an_invented_equity_fraction(bundle):
    facts, measures, *_ = bundle
    ids = facts.loc[facts.source_id.eq("isrg_fosun25"), "fact_id"]
    ownership = measures.loc[measures.fact_id.isin(ids)]
    assert len(ownership) == 2
    assert ownership.operator.eq("qualitative").all()
    assert ownership[["value", "estimate", "lower_bound", "upper_bound"]].isna().all().all()
    assert ownership.qualitative_value.str.contains("majority-owned").all()


def test_nikeskims_product_collaboration_is_not_equity_or_sponsorship():
    rows = claims("nke_skims25") + claims("nke_skims26")
    assert all(c["predicate"] == "partner" and c["edge_family"] == "commercial" for c in rows)
    assert all(not c.get("quantities") for c in rows)


def test_general_mills_equity_and_investee_sales_have_distinct_dates_and_bases():
    rows = claims("gis_jvs26")
    equity = [c for c in rows if c["predicate"] == "owns"]
    sales = [c for c in rows if c["predicate"] == "product_exposure"]
    assert len(equity) == len(sales) == 2
    assert all(c["subject"] == "GIS" and c["observed"] == "2026-05-31" for c in equity)
    assert all(c["quantities"][0][:4] == ["ownership_share", "eq", .5, "fraction"] for c in equity)
    assert {c["subject"]: c["quantities"][0][2] for c in sales} == {
        "cereal_partners_worldwide": 1678500000, "haagen_dazs_japan": 341700000}
    assert all(c["observed"] == "2026-03-31" and c["topology"] is False for c in sales)
    assert all("100%-basis" in c["quantities"][0][4] for c in sales)


def test_arrow_share_is_not_all_distributors_share(bundle):
    facts, measures, *_ = bundle
    rows = facts.loc[facts.source_id.eq("mchp_arrow25") & facts.predicate.eq("concentration")]
    arrow = rows.loc[rows.object.eq("external:arrow_electronics")].iloc[0]
    group = rows.loc[rows.object.str.startswith("group:")].iloc[0]
    assert arrow.topology_eligible and not group.topology_eligible
    one = measures.loc[measures.fact_id.eq(arrow.fact_id)].iloc[0]
    all_distributors = measures.loc[measures.fact_id.eq(group.fact_id)].iloc[0]
    assert one.metric == "customer_revenue_share" and one.value == .1
    assert all_distributors.metric == "channel_revenue_share" and all_distributors.value == .45
    edges = eg.economic_edges(eg.asof(facts, "2025-10-14T20:00:00Z", policy="publication_proxy"))
    assert group.object not in set(edges.target)


def test_general_electric_spin_off_and_non_universe_well_are_not_merged(bundle):
    facts, *_ = bundle
    assert facts.loc[facts.source_id.eq("duk_gev25"), "object"].tolist() == ["external:ge_vernova"]
    assert facts.loc[facts.source_id.eq("psa_well26"), "object"].tolist() == ["external:welltower"]
    assert claims("duk_gev25")[0]["quantities"][0][:4] == ["planned_turbine_limit", "lte", 11, "count"]


def test_northrop_award_is_not_subcontractor_sales_and_uses_original_date():
    assert DELTA["sources"]["noc_tacamo25"]["published_date"] == "2025-01-07"
    rows = claims("noc_tacamo25")
    prime = next(c for c in rows if c["subject"] == "NOC")
    assert prime["quantities"][0][:4] == ["awarded_contract_value", "approx", 3500000000, "USD"]
    subs = [c for c in rows if c["subject"] != "NOC"]
    assert {c["subject"] for c in subs} == {"RTX", "LMT"}
    assert all(c["object"] == "NOC" and not c.get("quantities") for c in subs)


def test_parker_competitors_not_promoted_to_customers_or_supply_contracts():
    rows = claims("ph_10k25")
    competitors = [c for c in rows if c["predicate"] == "competitor"]
    assert len(competitors) == 9
    assert not any(c["predicate"] in ("supplier", "customer") for c in rows)
    geography = next(c for c in rows if c["predicate"] == "geographic_exposure")
    assert geography["topology"] is False
    assert geography["quantities"][0][0] == "foreign_selling_location_revenue_share"


def test_current_fanuc_article_is_not_backdated_to_its_original_version(bundle):
    source = DELTA["sources"]["mmm_fanuc26"]
    assert source["published_date"] == "2026-05-15"
    assert source["original_published_date"] == "2025-01-15"
    facts, *_ = bundle
    ids = set(facts.loc[facts.source_id.eq("mmm_fanuc26"), "fact_id"])
    assert ids.isdisjoint(eg.asof(facts, "2025-10-14T20:00:00Z", policy="publication_proxy").fact_id)
    assert ids.issubset(eg.asof(facts, "2026-05-16T20:00:00Z", policy="publication_proxy").fact_id)


def test_published_collaboration_does_not_invent_missing_contract_terms():
    assert not claims("gild_kymera25")[0].get("quantities")
    assert claims("cof_amazon_rewards26")[0]["predicate"] == "partner"
    assert all(not c.get("quantities") for c in claims("spg_netflix25"))
    assert all(c["predicate"] == "partner" for c in claims("unh_cigna26"))


def test_actual_receipt_preserved_and_strict_historical_features_remain_masked(bundle):
    facts, measures, _, sources, instruments = bundle
    new = facts.loc[facts.source_id.isin(DELTA["sources"])]
    assert new.available_at.eq(RECEIVED).all() and new.verified_at.eq(RECEIVED).all()
    assert sources.loc[sources.source_id.isin(DELTA["sources"]), "verified_at"].eq(RECEIVED).all()
    assert eg.asof(facts, "2026-10-13T20:00:00Z").empty
    output = eg.features(facts, measures, instruments, "2026-10-13T20:00:00Z")
    assert output["gnn.mask.observed"].eq(0).all()
    assert output["gnn.network.mask.named_network"].eq(0).all()
    assert np.isnan(output["gnn.network.degree"]).all()


def test_repeated_real_documents_supply_evidence_without_duplicating_adjacency(bundle):
    facts, *_ = bundle
    selected = eg.asof(facts, "2026-10-13T20:00:00Z", policy="publication_proxy")
    edges = eg.economic_edges(selected)
    rows = edges.loc[edges.source.eq("issuer:SPG") & edges.target.eq("issuer:NFLX")]
    assert len(rows) == 1
    assert set(json.loads(rows.iloc[0].source_ids)) == {"spg_netflix25", "spg_holidays25"}


def test_measured_channel_total_never_creates_a_named_network_edge(bundle):
    facts, *_ = bundle
    selected = eg.asof(facts, "2026-10-13T20:00:00Z", policy="publication_proxy")
    edges = eg.economic_edges(selected)
    assert not edges.target.str.startswith(("group:", "context:")).any()
