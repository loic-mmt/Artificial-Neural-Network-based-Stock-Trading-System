"""PFE graph analytics plus causal, vectorized hourly neighbor channels.

The economic v6 corpus is read-only. These are exploratory publication-proxy
sidecars, not certified historical identities, exposures or dissemination.
"""
from __future__ import annotations

# Layout v2: real implementations live in domain folders.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_REPO_ROOT = next(p for p in _LayoutPath(__file__).resolve().parents
                  if (p / "pyproject.toml").is_file())
for _layout_dir in (_REPO_ROOT, _REPO_ROOT / "src"):
    if str(_layout_dir) not in _layout_sys.path:
        _layout_sys.path.insert(0, str(_layout_dir))
from scripts.pfe._source_identity import sealed_sha256, sealed_code, script_path, sealed_inputs, logical_path

import argparse
from collections import defaultdict
import json
from pathlib import Path

from scripts.pfe.us_pfe_completion_common import (
    ROOT, CONFIG, BASE, ECONOMIC, OUTPUT, START, END, initialize, locked, recipe,
    sha256, digest, now, atomic_json, atomic_parquet, read_verified, save_stage,
    stage_report, existing,
)
from trading_system.data import economic_gnn as eg

METRICS=("returns.open_close","candles.range_relative")
CHANNELS=("all","suppliers","customers","competitors")
ATTRIBUTE_NAMES=("revenue_dependency_fraction","supply_dependency_fraction","exposure_fraction",
    "exposure_lower_bound","exposure_upper_bound","publication_proxy_age_seconds",
    "receipt_age_seconds","point_in_time")


def scalar_weight(measurements, fact_ids, metric):
    """Only a unique exact fraction with compatible scope/period is scalar transport."""
    import pandas as pd
    candidates=measurements.loc[measurements.fact_id.isin(fact_ids)
        & measurements.metric.eq(metric) & measurements.unit.eq("fraction")]
    if not len(candidates): return None
    if not candidates.operator.eq("eq").all(): return None
    if candidates.value.nunique()!=1: return None
    if candidates.denominator.nunique()!=1: return None
    return float(candidates.value.iloc[0])


def pfe_snapshot(facts, measurements, entities, instruments, at):
    """Transient analytical projection; preserve original predicates and node kinds.

    Native PFE's enum has no government/product nodes: these are context factors
    in this analytical projection only. The original graph remains untouched.
    No ownership/collaboration is relabelled as a physical supply contract.
    """
    import pandas as pd
    from pfe.data.graph import GraphHistory, EDGE_COLUMNS, ISSUE_COLUMNS
    selected=eg.asof(facts.reset_index(drop=True),at,policy="publication_proxy")
    edges=eg.economic_edges(selected)
    edges=edges.loc[edges.family.isin(eg.MESSAGE_FAMILIES)].copy()
    ids=set(instruments.issuer_id) | set(edges.source) | set(edges.target)
    found=entities.loc[entities.entity_id.isin(ids)].copy()
    kinds={"issuer":"company","company":"company","country":"country","industry":"industry",
        "material":"commodity","commodity":"commodity"}
    nodes=found[["entity_id","label"]].copy()
    nodes["node_type"]=found.node_type.map(kinds).fillna("factor")
    nodes["original_node_type"]=found.node_type
    nodes["available_at"]=pd.Timestamp(at)
    rows=[]
    by_id=selected.set_index("fact_id")
    types=nodes.set_index("entity_id").node_type.to_dict()
    for edge in edges.itertuples():
        ids=json.loads(edge.fact_ids)
        evidence=by_id.loc[ids]
        moment=eg.publication_clocks(evidence).max()
        if pd.isna(moment): moment=pd.Timestamp(at)
        context=evidence[["observation_period","observation_end","scope"]].drop_duplicates()
        compatible=len(context)==1
        weight=scalar_weight(measurements,ids,"customer_revenue_share") if compatible else None
        row=dict.fromkeys(EDGE_COLUMNS)
        row.update(edge_id=digest([edge.source,edge.predicate,edge.target,edge.family]),
            fact_id=ids[0],source_entity_id=edge.source,target_entity_id=edge.target,
            relation_type=edge.predicate,source_role=edge.predicate,owner_entity_id=edge.source,
            target_node_type=types[edge.target],available_at=moment,
            effective_from=None,effective_to=None,active=True,
            revenue_dependency_pct=100*weight if weight is not None else None,
            record_json=json.dumps(dict(original_family=edge.family,supporting_fact_ids=ids)),
            source_document_id=json.loads(edge.source_ids)[0],evidence_quote="; ".join(evidence.scope),
            source_id="economic_v6_publication_proxy",revision_id=digest(ids),published_at=None,
            point_in_time=False,review_status="source_qualified",state="existing",
            weight_scope=context.scope.iloc[0] if compatible else None,
            weight_period=context.observation_period.iloc[0] if compatible else None,
            evidence_at=moment,state_date=moment.strftime("%Y-%m-%d"))
        rows.append(row)
    return GraphHistory(nodes,pd.DataFrame(rows,columns=EDGE_COLUMNS),pd.DataFrame(columns=ISSUE_COLUMNS)),edges,selected


def structural_features(snapshot, at, issuers):
    import numpy as np
    from pfe import compute_graph_features
    native=compute_graph_features([at],snapshot,entity_ids=issuers,
        groups=("degree","dependency","exposure","quality","two_hop","topology"),
        topology_relations=tuple(sorted(set(snapshot.edges.relation_type))) or ("supplier",),
        limits=dict(max_nodes=1024,max_edges=8192,max_operations=4000000,max_epochs=512,
            max_decisions=1,max_pairs=4096,max_history_rows=50000,max_output_cells=2000000))
    native=native.droplevel("decision_at")
    observed=set(snapshot.edges.source_entity_id)|set(snapshot.edges.target_entity_id)
    native["graph.mask.documented_business"]=native.index.isin(observed).astype(float)
    for column in native:
        if ".mask." not in column and ".quality." not in column:
            native.loc[~native.index.isin(observed),column]=np.nan
    return native.astype(float)


def eligible_pairs(snapshot, issuers):
    """As-of direct/two-hop company pairs only; never choose pairs using future edges."""
    neighbors=defaultdict(set)
    for edge in snapshot.edges.itertuples():
        neighbors[edge.source_entity_id].add(edge.target_entity_id)
        neighbors[edge.target_entity_id].add(edge.source_entity_id)
    pairs=set()
    universe=set(issuers)
    for left in issuers:
        direct=neighbors[left]
        second=set().union(*(neighbors[n] for n in direct)) if direct else set()
        for right in (direct|second)&universe-{left}:
            pairs.add(tuple(sorted((left,right))))
    return sorted(pairs)


def pair_features(snapshot, at, pairs):
    import pandas as pd
    from pfe import compute_graph_pair_features
    if not pairs: return pd.DataFrame()
    parts=[]
    relations=tuple(sorted(set(snapshot.edges.relation_type))) or ("supplier",)
    for offset in range(0,len(pairs),256):
        parts.append(compute_graph_pair_features([at],snapshot,pairs=pairs[offset:offset+256],
            relations=relations,limits=dict(max_nodes=1024,max_edges=8192,max_operations=4000000,
            max_epochs=512,max_decisions=1,max_pairs=4096,max_history_rows=50000,max_output_cells=2000000)))
    return pd.concat(parts).reset_index()


def neighbor_sets(snapshot,issuer,channel):
    from pfe.features.graph_analytics import neighbor_channels
    channels=neighbor_channels(snapshot,issuer)
    if channel=="all": return channels["suppliers"]|channels["customers"]
    return channels[channel]


def neighbor_arrays(snapshot,issuer,values,positions):
    """PFE unweighted channel formulas, strict SAME-hour observations, no stale joins.

    External companies without observations count in coverage, not as zero returns.
    Values use a declared canonical instrument per issuer, not duplicate share classes.
    """
    import numpy as np
    import pandas as pd
    company=set(snapshot.nodes.loc[snapshot.nodes.node_type.eq("company"),"entity_id"])
    result={}
    for channel in CHANNELS:
        neighbors=neighbor_sets(snapshot,issuer,channel)&company
        own=snapshot.edges.loc[snapshot.edges.owner_entity_id.eq(issuer)]
        weights={}
        scopes=set()
        for neighbor in neighbors:
            links=own.loc[own.source_entity_id.eq(neighbor)|own.target_entity_id.eq(neighbor)]
            choices=[]
            for edge in links.itertuples():
                if channel=="suppliers" and edge.source_role!="customer": continue
                if channel=="customers" and edge.source_role!="supplier": continue
                value=(edge.revenue_dependency_pct if edge.source_role=="supplier" else
                       edge.supply_dependency_pct if edge.source_role=="customer" else None)
                if value is not None and pd.notna(value):
                    choices.append(float(value)/100)
                    scopes.add((edge.weight_scope,edge.weight_period))
            if choices and len(set(choices))==1: weights[neighbor]=choices[0]
        if len(scopes)>1: weights={}
        for metric in METRICS:
            matrix=np.column_stack([values[metric][n][positions] for n in sorted(neighbors)
                if n in values[metric]]) if any(n in values[metric] for n in neighbors) else np.empty((len(positions),0))
            valid=np.isfinite(matrix)
            count=valid.sum(axis=1)
            sums=np.where(valid,matrix,0).sum(axis=1)
            mean=np.divide(sums,count,out=np.full(len(positions),np.nan),where=count>0)
            squares=np.where(valid,(matrix-mean[:,None])**2,0).sum(axis=1)
            std=np.sqrt(np.divide(squares,count,out=np.full(len(positions),np.nan),where=count>0))
            low=np.where(valid,matrix,np.inf).min(axis=1) if matrix.shape[1] else np.full(len(positions),np.nan)
            high=np.where(valid,matrix,-np.inf).max(axis=1) if matrix.shape[1] else np.full(len(positions),np.nan)
            low[count==0],high[count==0]=np.nan,np.nan
            weighted=np.zeros(len(positions)); weighted_count=np.zeros(len(positions))
            for neighbor,weight in weights.items():
                if neighbor not in values[metric]: continue
                series=values[metric][neighbor][positions]
                available=np.isfinite(series)
                weighted[available]+=series[available]*weight
                weighted_count[available]+=1
            weighted[weighted_count==0]=np.nan
            prefix=f"graph.neighbors.{channel}.{metric}"
            for name,array in dict(mean=mean,std=std,min=low,max=high,known_count=count.astype(float),
                coverage_fraction=count/len(neighbors) if neighbors else np.full(len(positions),np.nan),
                known_weighted_sum=weighted,weighted_coverage_fraction=weighted_count/len(neighbors)
                    if neighbors else np.full(len(positions),np.nan),
                age_seconds=np.where(count>0,0.,np.nan)).items(): result[prefix+"."+name]=array
            result[f"graph.mask.neighbors.{channel}.{metric}"]=(count>0).astype(float)
            result[f"graph.quality.neighbors.{channel}.{metric}.point_in_time"]=np.where(count>0,0.,np.nan)
    return result


def documentary_events(before,after,at,selected,events,weights_before,weights_after):
    """Newly DOCUMENTED/withdrawn links; expiry never becomes commercial termination."""
    def mapping(edges):
        return {(r.source,r.predicate,r.target,r.family) for r in edges.itertuples()}
    old,new=mapping(before),mapping(after)
    for kind,items in (("newly_documented_edges",new-old),("disappeared_documentary_edges",old-new)):
        for edge in items:
            for issuer in {edge[0],edge[2]}: events[issuer,kind].append(at)
    for edge in old&new:
        if weights_before.get(edge)!=weights_after.get(edge):
            for issuer in {edge[0],edge[2]}: events[issuer,"weight_observation_updates"].append(at)


def rolling_event_counts(decisions,events,issuer):
    import numpy as np
    import pandas as pd
    result={}
    for kind in ("newly_documented_edges","disappeared_documentary_edges","weight_observation_updates"):
        times=pd.DatetimeIndex(events.get((issuer,kind),[]),tz="UTC").as_unit("ns").asi8
        queries=decisions.as_unit("ns").asi8
        for days in (7,30):
            values=np.searchsorted(times,queries,side="right")-np.searchsorted(
                times,queries-pd.Timedelta(days=days).value,side="right")
            result[f"graph.documentary.{kind}_w{days}D"]=values.astype(float)
    return result


def edge_attributes(edges,selected,measurements,at):
    import numpy as np
    import pandas as pd
    by_id=selected.set_index("fact_id")
    rows=[]
    for edge in edges.itertuples():
        fact_ids=json.loads(edge.fact_ids)
        evidence=by_id.loc[fact_ids]
        contexts=evidence[["observation_period","observation_end","scope"]].drop_duplicates()
        compatible=len(contexts)==1
        weights=[scalar_weight(measurements,fact_ids,metric) if compatible else None for metric in
                 ("customer_revenue_share","supply_dependency_share","exposure_share")]
        pub=eg.publication_clocks(evidence).max()
        received=pd.to_datetime(evidence.available_at,utc=True,format="mixed").max()
        receipt_age=(pd.Timestamp(at)-received).total_seconds()
        values=weights+[None,None,(pd.Timestamp(at)-pub).total_seconds() if pd.notna(pub) else None,
            receipt_age if receipt_age>=0 else None,0.]
        item=dict(decision_at=at,source=edge.source,target=edge.target,predicate=edge.predicate,
            family=edge.family,fact_ids=edge.fact_ids,source_ids=edge.source_ids,point_in_time=False)
        for name,value in zip(ATTRIBUTE_NAMES,values):
            known=value is not None and np.isfinite(value)
            item["attr."+name]=float(value) if known else 0.
            item["attr_mask."+name]=known
        rows.append(item)
    return pd.DataFrame(rows)


def state_outputs(output,at,recipe_hash,snapshot,edges,selected,measures,issuers):
    """Checkpoint expensive PFE state/pair calculations; resume verifies each file."""
    import pandas as pd
    directory=output/"state_cache"/digest(str(at))[:20]
    path=directory/"receipt.json"
    if path.exists():
        saved=json.loads(path.read_text(encoding="utf-8"))
        if saved["recipe_sha256"]!=recipe_hash: raise ValueError("Changed cached graph recipe")
        frames=[]
        for label in ("structural","pairs","attributes"):
            item=saved[label]
            target=directory/item["path"]
            if sha256(target)!=item["sha256"]: raise ValueError("Changed cached graph state")
            frame=pd.read_parquet(target)
            for clock in ("known_from","decision_at"):
                if clock in frame: frame[clock]=pd.to_datetime(frame[clock],utc=True).dt.as_unit("ns")
            frames.append(frame)
        return tuple(frames)
    native=structural_features(snapshot,at,issuers).reset_index(); native["known_from"]=at
    pair=pair_features(snapshot,at,eligible_pairs(snapshot,issuers))
    attributes=edge_attributes(edges,selected,measures,at)
    saved=dict(recipe_sha256=recipe_hash,decision_at=str(at))
    for label,frame in (("structural",native),("pairs",pair),("attributes",attributes)):
        for clock in ("known_from","decision_at"):
            if clock in frame: frame[clock]=pd.to_datetime(frame[clock],utc=True).dt.as_unit("ns")
        target=directory/(label+".parquet")
        atomic_parquet(frame,target)
        saved[label]=dict(path=target.name,sha256=sha256(target))
    atomic_json(path,saved)
    return native,pair,attributes


def close_state_intervals(table,snapshots):
    """Sparse pair/edge tables must expire at the next state, never forward-fill blindly."""
    import pandas as pd
    if not len(table): return table
    ending={at:snapshots[i+1][0] if i+1<len(snapshots) else pd.Timestamp(END)+pd.Timedelta("1ns")
        for i,(at,_) in enumerate(snapshots)}
    out=table.copy()
    out["valid_until"]=out.decision_at.map(ending)
    return out


def load_market(instruments):
    import pandas as pd
    frames={}
    issuer_ticker=instruments.sort_values("ticker").drop_duplicates("issuer_id").set_index("issuer_id").ticker.to_dict()
    selected=set(issuer_ticker.values())
    metric_frames={}
    for path in sorted((BASE/"receipts").glob("*.json")):
        receipt=json.loads(path.read_text(encoding="utf-8"))
        columns=["timestamp","ticker","structural_bar_close"]
        if receipt["ticker"] in selected: columns+=list(METRICS)
        table=read_verified(BASE,receipt,columns=columns)
        frames[receipt["ticker"]]=table[["timestamp","ticker","structural_bar_close"]]
        if receipt["ticker"] in selected: metric_frames[receipt["ticker"]]=table
    decisions=pd.DatetimeIndex(sorted(set().union(*(set(f.structural_bar_close) for f in frames.values())))).as_unit("ns")
    values={metric:{} for metric in METRICS}
    for issuer,ticker in issuer_ticker.items():
        table=metric_frames[ticker].set_index("structural_bar_close").reindex(decisions)
        for metric in METRICS: values[metric][issuer]=table[metric].to_numpy(dtype=float)
    return frames,decisions,values,issuer_ticker


def execute(args):
    import numpy as np
    import pandas as pd
    output=Path(args.output_dir)/"graphs"
    with locked(output):
        rec=recipe(output,[CONFIG,ECONOMIC/"manifest.json",ECONOMIC/"recipe.json",BASE/"report.json"],
            resume=args.resume,code_paths=[__file__,ROOT/"scripts/pfe/us_pfe_completion_common.py"])
        if (output/"report.json").exists():
            report=json.loads((output/"report.json").read_text(encoding="utf-8"))
            for item in report["registered_files"]:
                if sha256(output/item["path"])!=item["sha256"]: raise ValueError("Changed graph completion output")
            print("Graph completion verified; no recalculation",flush=True)
            return report
        source={name:pd.read_parquet(eg.registered_path(ECONOMIC,name+".parquet")) for name in
            ("facts","measurements","entities","instruments")}
        facts,measures,entities=source["facts"],source["measurements"],source["entities"]
        instruments=source["instruments"].loc[source["instruments"].hourly_available]
        grids,decisions,values,canonical=load_market(instruments)
        issuers=sorted(set(instruments.issuer_id))
        # Topology boundaries only, unlike the old 30/90-day evidence-count states.
        clocks=eg.publication_clocks(facts).dropna()
        boundaries=set(clocks)|set(clocks+pd.Timedelta(days=550,nanoseconds=1))
        for field in ("economic_from","economic_to","end_uncertain_from"):
            boundaries.update(pd.to_datetime(facts[field].dropna(),utc=True))
        start=pd.Timestamp(START)-pd.Timedelta("30D")
        boundaries.add(start)
        boundaries=sorted(t for t in boundaries if start<=t<=decisions.max())
        states=[]; pairs=[]; attributes=[]; snapshots=[]; events=defaultdict(list)
        before=pd.DataFrame(columns=["source","target","predicate","family"])
        weights_before={}
        for pos,at in enumerate(boundaries,1):
            snapshot,edges,selected=pfe_snapshot(facts,measures,entities,instruments,at)
            weights={}
            for edge in edges.itertuples():
                subset=measures.loc[measures.fact_id.isin(json.loads(edge.fact_ids))]
                weights[edge.source,edge.predicate,edge.target,edge.family]=tuple(sorted({
                    (str(r.metric),str(r.operator),str(r.value),str(r.estimate),str(r.lower_bound),
                     str(r.upper_bound),str(r.unit),str(r.denominator)) for r in subset.itertuples()}))
            if pos>1: documentary_events(before,edges,at,selected,events,weights_before,weights)
            before,weights_before=edges,weights
            if at<pd.Timestamp(START): continue
            native,table,attribute=state_outputs(output,at,digest(rec),snapshot,edges,selected,measures,issuers)
            states.append(native)
            if len(table): pairs.append(table)
            if len(attribute): attributes.append(attribute)
            snapshots.append((at,snapshot))
            if len(states)%10==0: print(f"PFE graph states {pos}/{len(boundaries)}",flush=True)
        # Include initial live topology even if no source event falls on the first pilot day.
        first=decisions.min()
        if not snapshots or snapshots[0][0]>first:
            snapshot,edges,selected=pfe_snapshot(facts,measures,entities,instruments,first)
            native,table,attribute=state_outputs(output,first,digest(rec),snapshot,edges,selected,measures,issuers)
            states.insert(0,native); snapshots.insert(0,(first,snapshot))
            if len(table): pairs.insert(0,table)
            if len(attribute): attributes.insert(0,attribute)
        state_table=pd.concat(states,ignore_index=True).sort_values("known_from")
        atomic_parquet(state_table,output/"structural_states.parquet")
        pair_table=close_state_intervals(pd.concat(pairs,ignore_index=True),snapshots) if pairs else pd.DataFrame()
        attribute_table=close_state_intervals(pd.concat(attributes,ignore_index=True),snapshots) if attributes else pd.DataFrame()
        atomic_parquet(pair_table,output/"pair_states.parquet")
        atomic_parquet(attribute_table,output/"edge_attribute_states.parquet")
        serial_events=[dict(entity_id=entity,kind=kind,decision_at=instant)
            for (entity,kind),times in events.items() for instant in times]
        atomic_parquet(pd.DataFrame(serial_events),output/"documentary_events.parquet")
        receipts=[]
        for number,row in enumerate(instruments.itertuples(),1):
            keys=grids[row.ticker]
            times=pd.DatetimeIndex(keys.structural_bar_close).as_unit("ns")
            native=state_table.loc[state_table.entity_id.eq(row.issuer_id)].drop(columns="entity_id")
            aligned=pd.merge_asof(pd.DataFrame(dict(decision_at=times)),native,
                left_on="decision_at",right_on="known_from",direction="backward")
            feature=aligned.drop(columns=["decision_at","known_from"])
            elapsed=(aligned.decision_at-aligned.known_from).dt.total_seconds()
            feature["graph.evidence_age_seconds"]+=elapsed
            feature.index=times
            for name,array in rolling_event_counts(times,events,row.issuer_id).items(): feature[name]=array
            positions=decisions.get_indexer(times)
            channel_values={}
            for state_pos,(at,snapshot) in enumerate(snapshots):
                upper=snapshots[state_pos+1][0] if state_pos+1<len(snapshots) else times.max()+pd.Timedelta("1ns")
                chosen=(times>=at)&(times<upper)
                if not chosen.any(): continue
                arrays=neighbor_arrays(snapshot,row.issuer_id,values,positions[chosen])
                for name,array in arrays.items():
                    if name not in channel_values: channel_values[name]=np.full(len(times),np.nan)
                    channel_values[name][chosen]=array
            feature=pd.concat([feature,pd.DataFrame(channel_values,index=times)],axis=1)
            feature=feature.rename(columns=lambda name:"completion."+name)
            feature.index=pd.DatetimeIndex(keys.timestamp)
            inputs=dict(recipe=digest(rec),ticker=row.ticker)
            receipts.append(save_stage(output,"publication_proxy",row.ticker,feature,digest(rec),inputs))
            if number%20==0: print(f"PFE graph sidecars {number}/{len(instruments)}",flush=True)
        report=stage_report(output,"publication_proxy",expected=len(instruments),receipts=receipts)
        report.update(state_count=len(snapshots),pair_rows=len(pair_table),edge_attribute_rows=len(attribute_table),
            edge_attribute_columns=list(ATTRIBUTE_NAMES),canonical_instruments=canonical,
            policy="publication_proxy; explicit non-PIT research",point_in_time=False,
            original_economic_corpus_untouched=True,neighbor_metrics=list(METRICS),
            current_identity_mapping_only=True,
            note="PFE analytical projection; original edge predicates retained, government/product nodes are contexts only. No exposure weights inferred.")
        registered=[p for p in output.rglob("*") if p.is_file() and p.name not in ("report.json",".writer.lock")]
        report["registered_files"]=[dict(path=p.relative_to(output).as_posix(),sha256=sha256(p)) for p in registered]
        atomic_json(output/"report.json",report)
        return report


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=OUTPUT)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    initialize(ROOT/".cache/PFE")
    report=execute(args)
    print(json.dumps({k:v for k,v in report.items() if k not in ("registered_files","canonical_instruments")},indent=2))


if __name__=="__main__": main()
