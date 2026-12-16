"""Native PFE graph math and vectorized hourly channels must agree without leakage."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=next(parent for parent in Path(__file__).resolve().parents if (parent / "pyproject.toml").is_file())
if sys.version_info < (3,12) or not (ROOT/".cache/PFE/src/pfe").is_dir():
    pytest.skip("Needs isolated PFE Python 3.12+",allow_module_level=True)
sys.path[:0]=[str(ROOT),str(ROOT/".cache/PFE/src")]
import scripts.pfe.graph.build_us_pfe_graph_completion as graph
from trading_system.data import economic_facts as ef


@pytest.fixture
def bundle():
    rows=[]
    for i,(left,predicate,right) in enumerate([
        ("external:S","supplier","issuer:A"),("external:S","supplier","issuer:B"),
        ("issuer:A","supplier","issuer:B"),("issuer:A","competitor","issuer:C")]):
        row=dict.fromkeys(ef.FACT_COLUMNS)
        row.update(fact_id=f"f{i}",series_id=f"f{i}",subject=left,predicate=predicate,object=right,
            scope="Specific FY2025 relation",source_id=f"s{i}",state="existing",
            observation_period="FY2025",observation_end="2025-06-30",evidence_summary="Fixture evidence",
            published_date="2025-10-01",available_at="2026-10-16T12:00:00Z",
            verified_at="2026-10-16T12:00:00Z",review_status="verified",point_in_time=False,
            topology_eligible=True,edge_family="supply" if predicate=="supplier" else "commercial")
        rows.append(row)
    facts=pd.DataFrame(rows)
    measures=pd.DataFrame([ef.measurement("f2","customer_revenue_share","eq",.4,"fraction","A FY2025 sales")])
    ids=["issuer:A","issuer:B","issuer:C","issuer:D","external:S"]
    entities=pd.DataFrame(dict(entity_id=ids,label=ids,node_type=["issuer"]*4+["company"]))
    instruments=pd.DataFrame(dict(ticker=list("ABCD"),issuer_id=ids[:4],hourly_available=True))
    return facts,measures,entities,instruments


def test_native_structural_two_hop_and_unknown_issuer_masks(bundle):
    snapshot,edges,_=graph.pfe_snapshot(*bundle,"2025-10-14T12:00:00Z")
    native=graph.structural_features(snapshot,"2025-10-14T12:00:00Z",list(bundle[-1].issuer_id))
    assert native.loc["issuer:A","graph.mask.documented_business"]==1
    assert native.loc["issuer:D","graph.mask.documented_business"]==0
    assert np.isnan(native.loc["issuer:D","graph.topology.pagerank"])
    assert native.loc["issuer:A","graph.topology.in_degree"]==1
    assert native.loc["issuer:A","graph.topology.out_degree"]==2
    assert len(edges)==4


def test_hourly_neighbor_mean_does_not_fill_external_price_with_zero(bundle):
    snapshot,_,_=graph.pfe_snapshot(*bundle,"2025-10-14T12:00:00Z")
    values={metric:{"issuer:A":np.array([.1,np.nan]),"issuer:B":np.array([.2,.3]),
        "issuer:C":np.array([.4,.5])} for metric in graph.METRICS}
    out=graph.neighbor_arrays(snapshot,"issuer:B",values,np.array([0,1]))
    prefix="graph.neighbors.suppliers.returns.open_close"
    np.testing.assert_allclose(out[prefix+".mean"],[.1,np.nan],equal_nan=True)
    np.testing.assert_allclose(out[prefix+".coverage_fraction"],[.5,0.])
    assert np.isnan(out[prefix+".known_weighted_sum"]).all()  # supplier's revenue != buyer's supply share


@pytest.mark.parametrize("channel,direction,relations",[
    ("all","both",("supplier","customer")),("suppliers","upstream",("supplier","customer")),
    ("customers","downstream",("supplier","customer")),("competitors","both",("competitor",))])
def test_vectorized_channels_match_native_pfe(bundle,channel,direction,relations):
    from pfe import compute_graph_features
    instant=pd.Timestamp("2025-10-14T12:00:00Z")
    snapshot,_,_=graph.pfe_snapshot(*bundle,instant)
    values={metric:{"issuer:A":np.array([.1]),"issuer:B":np.array([.2]),"issuer:C":np.array([.4])}
        for metric in graph.METRICS}
    observations=[]
    for metric in graph.METRICS:
        for issuer,array in values[metric].items():
            observations.append(dict(entity_id=issuer,observation_date=(instant-pd.Timedelta("1h")).isoformat(),
                available_at=instant,published_at=None,value=float(array[0]),source_id="test_market",
                revision_id="1",metric=metric,unit="fraction",schema_version="1",point_in_time=False))
    native=compute_graph_features([instant],snapshot,entity_ids=["issuer:A"],
        node_features=pd.DataFrame(observations),node_feature_units={m:"fraction" for m in graph.METRICS},
        groups=("neighbors",),neighbor_direction=direction,neighbor_relations=relations)
    actual=graph.neighbor_arrays(snapshot,"issuer:A",values,np.array([0]))
    for metric in graph.METRICS:
        for suffix in ("mean","std","min","max","coverage_fraction","known_weighted_sum","weighted_coverage_fraction"):
            expected=native.iloc[0][f"graph.neighbors.{metric}.{suffix}"]
            np.testing.assert_allclose(actual[f"graph.neighbors.{channel}.{metric}.{suffix}"],[expected],equal_nan=True)


def test_no_future_edge_or_external_node_and_no_physical_role_inference(bundle):
    facts,measures,entities,instruments=bundle
    extra=facts.iloc[[0]].copy()
    extra["fact_id"],extra["series_id"],extra["published_date"]="future","future","2026-02-01"
    extra["subject"],extra["predicate"],extra["edge_family"]="external:future","owns","ownership"
    extended=pd.concat([entities,pd.DataFrame([dict(entity_id="external:future",label="future",node_type="company")])])
    snapshot,_,_=graph.pfe_snapshot(pd.concat([facts,extra]),measures,extended,instruments,"2025-10-14T12:00:00Z")
    assert "external:future" not in set(snapshot.nodes.entity_id)
    assert not snapshot.edges.relation_type.eq("owns").any()


def test_eight_edge_channels_keep_unknown_receipt_age_masked_and_weights_unmixed(bundle):
    snapshot,edges,selected=graph.pfe_snapshot(*bundle,"2025-10-14T12:00:00Z")
    table=graph.edge_attributes(edges,selected,bundle[1],"2025-10-14T12:00:00Z")
    chosen=table.loc[table.source.eq("issuer:A") & table.target.eq("issuer:B")].iloc[0]
    assert chosen["attr.revenue_dependency_fraction"]==.4
    assert chosen["attr_mask.revenue_dependency_fraction"]
    assert not chosen["attr_mask.receipt_age_seconds"]
    assert not chosen["attr_mask.supply_dependency_fraction"]
    assert len([c for c in table if c.startswith("attr.")])==8


def test_approximate_weight_not_promoted_to_exact(bundle):
    _,measures,_,_=bundle
    estimate=pd.DataFrame([ef.measurement("f2","customer_revenue_share","approx",.4,"fraction","A FY2025 sales")])
    assert graph.scalar_weight(estimate,["f2"],"customer_revenue_share") is None


def test_documentary_expiry_not_commercial_termination_and_no_future_counts(bundle):
    _,edges,selected=graph.pfe_snapshot(*bundle,"2025-10-14T12:00:00Z")
    events=defaultdict(list)
    graph.documentary_events(edges,edges.iloc[:0],pd.Timestamp("2025-10-20T12:00:00Z"),selected,events,{}, {})
    times=pd.DatetimeIndex(["2025-10-19T12:00:00Z","2025-10-20T12:00:00Z","2025-10-28T12:00:00Z"])
    out=graph.rolling_event_counts(times,events,"issuer:A")
    assert out["graph.documentary.disappeared_documentary_edges_w7D"].tolist()==[0.,3.,0.]
    assert not any("terminat" in name for name in out)


def test_sparse_pair_records_have_explicit_ending_not_indefinite_forward_fill():
    at=pd.Timestamp("2025-10-14T12:00:00Z"); following=at+pd.Timedelta("1D")
    table=pd.DataFrame(dict(decision_at=[at],left_entity_id=["A"],right_entity_id=["B"]))
    out=graph.close_state_intervals(table,[(at,None),(following,None)])
    assert out.valid_until.iloc[0]==following
    assert not ((out.decision_at<=following)&(following<out.valid_until)).any()


def test_native_pair_candidates_use_current_common_neighbor_only(bundle):
    snapshot,_,_=graph.pfe_snapshot(*bundle,"2025-10-14T12:00:00Z")
    pairs=graph.eligible_pairs(snapshot,list(bundle[-1].issuer_id))
    assert ("issuer:A","issuer:B") in pairs
    assert not any("issuer:D" in pair for pair in pairs)
    native=graph.pair_features(snapshot,"2025-10-14T12:00:00Z",pairs)
    assert len(native)==len(pairs)


def test_state_checkpoint_is_verified_and_not_recomputed(tmp_path,bundle,monkeypatch):
    at=pd.Timestamp("2025-10-14T12:00:00Z")
    snapshot,edges,selected=graph.pfe_snapshot(*bundle,at)
    first=graph.state_outputs(tmp_path,at,"recipe",snapshot,edges,selected,bundle[1],list(bundle[-1].issuer_id))
    monkeypatch.setattr(graph,"structural_features",lambda *args:(_ for _ in ()).throw(AssertionError("recomputed")))
    again=graph.state_outputs(tmp_path,at,"recipe",snapshot,edges,selected,bundle[1],list(bundle[-1].issuer_id))
    for left,right in zip(first,again): pd.testing.assert_frame_equal(left,right)
