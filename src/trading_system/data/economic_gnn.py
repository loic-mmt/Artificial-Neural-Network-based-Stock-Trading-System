"""Auditable GNN inputs from a partial economic evidence corpus.

The publication replay is research-only, NOT certified historical PIT.
Economic quantities never silently become adjacency weights.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from trading_system.data import economic_facts as ef

EXCLUDED = frozenset(("instrument_of", "classified_sector", "classified_industry"))
FAMILIES = ("supply", "commercial", "technology", "financial", "ownership",
            "research", "partnership", "exposure", "social", "marketing")
MESSAGE_FAMILIES = frozenset(FAMILIES) - {"social", "marketing", "exposure"}
RELATION_NAMES = tuple(family + ":" + predicate for family in FAMILIES
                       for predicate in ef.PREDICATES if predicate not in EXCLUDED)
NETWORK_COLUMNS = (
    "degree", "in_degree", "out_degree", "internal_degree", "external_degree",
    "two_hop_count", "component_size", "clustering", "pagerank", "neighbor_degree_mean",
    "shared_supplier_peer_count", "shared_customer_peer_count", "shared_partner_peer_count",
    "announced_fact_count", "terminating_fact_count", "directed_edge_count",
    "evidence_count_30d", "evidence_count_90d", "evidence_age_min_days",
    "evidence_age_max_days", "mask.named_network", "mask.identity_historical",
) + tuple("family." + family + ".degree" for family in FAMILIES)
FEATURE_COLUMNS = ef.FEATURE_COLUMNS + tuple("gnn.network." + key for key in NETWORK_COLUMNS)


def publication_clocks(facts):
    clocks = pd.Series(pd.NaT, index=facts.index, dtype="datetime64[ns, UTC]")
    dated = facts.published_date.notna()
    clocks.loc[dated] = (pd.DatetimeIndex(facts.loc[dated, "published_date"])
        .tz_localize("America/New_York") + pd.DateOffset(days=1)).tz_convert("UTC")
    return clocks


def family_for(predicate):
    return {"supplier": "supply", "customer_licensee": "commercial",
            "funding": "financial", "owns": "ownership", "acquisition": "ownership",
            "license": "commercial", "distribution": "commercial", "franchise": "commercial",
            "partner": "partnership", "competitor": "commercial",
            "joint_venture": "partnership"}.get(predicate, "exposure")


def asof(facts, decision_at, *, policy="strict", include_announced=False, max_age_days=550):
    """Use the original three clocks; uncertain endings censor, never invent a day."""
    checked = facts.copy()
    # Sources can legitimately use both Z and +00:00, with or without fractional
    # seconds. Normalize values, never alter the underlying receipt instants.
    checked["available_at"] = pd.to_datetime(checked.available_at, utc=True, format="mixed")
    selected = ef.facts_asof(checked, decision_at, policy=policy,
                            include_announced=include_announced, max_age_days=max_age_days)
    if policy != "retrospective" and max_age_days is not None:
        # At 550 days, float total_seconds rounds a +1ns change back to the
        # threshold. Exact timedeltas are required for cached expiry states.
        evidence_clock = publication_clocks(selected).fillna(selected.available_at)
        age = ef.instant(decision_at) - evidence_clock
        selected = selected.loc[age.le(pd.Timedelta(days=max_age_days))]
    if "end_uncertain_from" in selected:
        day = ef.instant(decision_at).strftime("%Y-%m-%d")
        selected = selected.loc[selected.end_uncertain_from.isna() | selected.end_uncertain_from.gt(day)]
    return selected


def economic_edges(selected):
    """One typed adjacency per endpoint pair/family; retain all supporting facts."""
    frame = selected.loc[selected.topology_eligible & ~selected.predicate.isin(EXCLUDED)].copy()
    if "edge_family" not in frame:
        frame["edge_family"] = frame.predicate.map(family_for)
    columns = ["source", "target", "predicate", "family", "fact_ids", "source_ids",
               "published_date", "scope_count"]
    rows = []
    for (subject, predicate, target, family), group in frame.groupby(
            ["subject", "predicate", "object", "edge_family"], sort=True):
        dates = group.published_date.dropna()
        rows.append(dict(source=subject, target=target, predicate=predicate, family=family,
            fact_ids=json.dumps(sorted(group.fact_id)), source_ids=json.dumps(sorted(set(group.source_id))),
            published_date=dates.max() if len(dates) else None, scope_count=group.scope.nunique()))
    return pd.DataFrame(rows, columns=columns)


@dataclass(frozen=True)
class GraphInputs:
    node_ids: tuple[str, ...]
    relation_names: tuple[str, ...]
    edge_index: np.ndarray
    edge_type: np.ndarray
    edge_attributes: np.ndarray
    edge_attribute_names: tuple[str, ...]
    evidence: pd.DataFrame
    policy: str
    decision_at: pd.Timestamp


def graph_inputs(facts, entities, decision_at, *, policy="strict", allow_non_pit=False,
                 families=None, add_reverse=False):
    """Heterogeneous graph; reverse messages are explicit, not new economic claims."""
    if policy != "strict" and not allow_non_pit:
        raise ValueError("Non-PIT research graph requires allow_non_pit=True")
    selected = asof(facts, decision_at, policy=policy)
    edges = economic_edges(selected)
    wanted = MESSAGE_FAMILIES if families is None else frozenset(families)
    if not wanted.issubset(FAMILIES):
        raise ValueError("Unknown economic edge family")
    edges = edges.loc[edges.family.isin(wanted)].reset_index(drop=True)
    if policy == "strict":
        mask = pd.to_datetime(entities.available_at, utc=True, format="mixed").le(ef.instant(decision_at))
    else:
        # The frozen market universe is an explicit input. Future external
        # counterparties must not leak into node counts or global pooling.
        frozen_issuers = entities.entity_id.str.startswith("issuer:")
        endpoints = set(edges.source) | set(edges.target)
        mask = frozen_issuers | entities.entity_id.isin(endpoints)
    ids = tuple(sorted(entities.loc[mask, "entity_id"]))
    positions = {node: index for index, node in enumerate(ids)}
    if not edges.source.isin(positions).all() or not edges.target.isin(positions).all():
        raise ValueError("Unavailable graph endpoint")
    # Embedding IDs must never shift when an unrelated edge type appears later.
    names = RELATION_NAMES
    attributes, indices, types, metadata = [], [], [], []
    for row in edges.itertuples():
        name = row.family + ":" + row.predicate
        published = publication_clocks(pd.DataFrame({"published_date": [row.published_date]})).iloc[0]
        age = max(0., (ef.instant(decision_at) - published).total_seconds() / 86400) if pd.notna(published) else np.nan
        # Only the tensor transport sentinel is zero; the paired mask makes
        # unknown publication age distinguishable from a genuinely fresh edge.
        vector = [1., age if pd.notna(age) else 0., float(pd.notna(age)), float(len(json.loads(row.source_ids)))]
        indices.append((positions[row.source], positions[row.target]))
        types.append(names.index(name))
        attributes.append(vector)
        metadata.append(row._asdict())
    if add_reverse:
        forward = len(indices)
        reverse_names = tuple("reverse:" + name for name in names)
        for i in range(forward):
            indices.append(indices[i][::-1]); types.append(types[i] + len(names))
            attributes.append(attributes[i].copy()); metadata.append(dict(metadata[i], reverse_message=True))
        names += reverse_names
    return GraphInputs(ids, names, np.asarray(indices, dtype=np.int64).reshape(-1, 2).T,
        np.asarray(types, dtype=np.int64), np.asarray(attributes, dtype=np.float32).reshape(-1, 4),
        ("documented_presence", "publication_age_days", "publication_age_observed", "supporting_source_count"),
        pd.DataFrame(metadata), policy, ef.instant(decision_at))


def edge_measurements(graph, measurements, facts):
    """Lossless long-form edge attributes; no averaging mixed metrics/denominators.

    One adjacency can have multiple observations or supporting documents.
    Consumers explicitly select metric, unit, denominator and fiscal period.
    Missing attributes remain absent/NaN, never an economic zero or unit weight.
    """
    rows = []
    for edge, record in graph.evidence.iterrows():
        for fact_id in json.loads(record.fact_ids):
            rows.append(dict(edge_position=edge, fact_id=fact_id))
    mapping = pd.DataFrame(rows, columns=("edge_position", "fact_id"))
    attributes = mapping.merge(measurements, on="fact_id", how="inner", validate="many_to_many")
    return attributes.merge(facts[["fact_id", "source_id", "scope", "observation_period",
                                   "observation_end", "published_date"]],
                            on="fact_id", how="left", validate="many_to_one")


def _network(edges, issuers):
    """Unweighted, undirected topology statistics on named business evidence only."""
    chosen = edges.loc[edges.family.isin(MESSAGE_FAMILIES)]
    neighbors = {node: set() for node in issuers}
    inbound, outbound = {}, {}
    for row in chosen.itertuples():
        neighbors.setdefault(row.source, set()).add(row.target)
        neighbors.setdefault(row.target, set()).add(row.source)
        outbound.setdefault(row.source, set()).add(row.target)
        inbound.setdefault(row.target, set()).add(row.source)
    # PageRank on the undirected projection; no self-loop, no quantity mixing.
    nodes = sorted(node for node, found in neighbors.items() if found)
    index = {node: i for i, node in enumerate(nodes)}
    rank = np.full(len(nodes), 1 / len(nodes)) if nodes else np.empty(0)
    for _ in range(200):
        update = np.full(len(nodes), .15 / len(nodes)) if nodes else np.empty(0)
        for node in nodes:
            share = .85 * rank[index[node]] / len(neighbors[node])
            for peer in neighbors[node]:
                update[index[peer]] += share
        if np.abs(rank - update).sum() < 1e-12:
            rank = update; break
        rank = update
    components = {}
    for node in nodes:
        if node in components:
            continue
        pending, component = [node], set()
        while pending:
            here = pending.pop()
            if here not in component:
                component.add(here); pending.extend(neighbors[here] - component)
        components.update(dict.fromkeys(component, len(component)))
    output = {}
    for node in issuers:
        first = neighbors.get(node, set())
        second = set().union(*(neighbors.get(peer, set()) for peer in first)) - first - {node}
        triangles = sum(len(first & neighbors.get(peer, set())) for peer in first)
        k = len(first)
        output[node] = dict(degree=k, in_degree=len(inbound.get(node, set())),
            out_degree=len(outbound.get(node, set())), internal_degree=len(first & issuers),
            external_degree=len(first - issuers), two_hop_count=len(second),
            component_size=components.get(node, 1), clustering=triangles / (k*(k-1)) if k > 1 else 0.,
            pagerank=rank[index[node]] if node in index else np.nan,
            neighbor_degree_mean=np.mean([len(neighbors[peer]) for peer in first]) if first else np.nan)
    return output


def stock_projection(selected, instruments):
    """Issuer-level direct/shared-neighbor channels, NOT inferred supplier contracts.

    Alphabet's two instruments never create a second company or a self-peer.
    """
    issuers = set(instruments.issuer_id)
    edges = economic_edges(selected)
    edges = edges.loc[edges.family.isin(MESSAGE_FAMILIES)]
    rows = []
    for row in edges.itertuples():
        if row.source in issuers and row.target in issuers:
            rows.append(dict(source=row.source, target=row.target,
                channel="direct:" + row.family + ":" + row.predicate, shared_count=1))
    for channel, predicate, side in (("shared_supplier", "supplier", "target"),
                                      ("shared_customer", "supplier", "source"),
                                      ("shared_partner", "partner", "both")):
        mapping = {}
        for row in edges.loc[edges.predicate.eq(predicate)].itertuples():
            if side in ("source", "both") and row.source in issuers:
                mapping.setdefault(row.source, set()).add(row.target)
            if side in ("target", "both") and row.target in issuers:
                mapping.setdefault(row.target, set()).add(row.source)
        for source in sorted(mapping):
            for target in sorted(mapping):
                if source < target:
                    common = len(mapping[source] & mapping[target])
                    if common:
                        rows.append(dict(source=source, target=target, channel=channel, shared_count=common))
                        rows.append(dict(source=target, target=source, channel=channel, shared_count=common))
    return pd.DataFrame(rows, columns=("source", "target", "channel", "shared_count"))


def features(facts, measures, instruments, decision_at, *, policy="strict"):
    selected = asof(facts, decision_at, policy=policy)
    # Reuse the tested dimensional concentration summaries, not invented weights.
    result = ef.issuer_features(selected, measures, instruments, decision_at, policy=policy)
    edges = economic_edges(selected)
    issuers = set(instruments.issuer_id)
    network = _network(edges, issuers)
    projection = stock_projection(selected, instruments)
    announced = asof(facts, decision_at, policy=policy, include_announced=True)
    rows = []
    for issuer in sorted(issuers):
        relevant = selected.loc[(selected.subject.eq(issuer) | selected.object.eq(issuer)) & ~selected.predicate.isin(EXCLUDED)]
        observed = not relevant.empty
        row = dict.fromkeys(("gnn.network." + name for name in NETWORK_COLUMNS), np.nan)
        row.update(issuer_id=issuer)
        row["gnn.network.mask.identity_historical"] = 0.
        degree = network[issuer]["degree"]
        row["gnn.network.mask.named_network"] = float(degree > 0)
        future = announced.loc[(announced.subject.eq(issuer) | announced.object.eq(issuer)) & announced.state.eq("announced")]
        row["gnn.network.announced_fact_count"] = float(len(future)) if observed or len(future) else np.nan
        if observed:
            row.update({"gnn.network." + key: value for key, value in network[issuer].items()})
            incident = edges.loc[edges.source.eq(issuer) | edges.target.eq(issuer)]
            for family in FAMILIES:
                group = incident.loc[incident.family.eq(family)]
                row["gnn.network.family." + family + ".degree"] = len((set(group.source) | set(group.target)) - {issuer})
            for channel in ("shared_supplier", "shared_customer", "shared_partner"):
                row["gnn.network." + channel + "_peer_count"] = projection.loc[projection.source.eq(issuer) & projection.channel.eq(channel), "target"].nunique()
            row["gnn.network.directed_edge_count"] = len(incident.loc[incident.family.isin(MESSAGE_FAMILIES)])
            row["gnn.network.terminating_fact_count"] = float(relevant.get("relation_status", pd.Series(dtype=str)).eq("terminating").sum())
            dates = publication_clocks(relevant)
            ages = (ef.instant(decision_at) - dates).dt.total_seconds() / 86400
            for days in (30, 90):
                row[f"gnn.network.evidence_count_{days}d"] = int(ages.between(0, days).sum())
            row["gnn.network.evidence_age_min_days"] = ages.min()
            row["gnn.network.evidence_age_max_days"] = ages.max()
        rows.append(row)
    result = result.merge(pd.DataFrame(rows), on="issuer_id", validate="many_to_one")
    result.attrs.update(policy=policy, point_in_time=False, corpus_complete=False)
    return result


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def registered_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact path escapes its registered root")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    records = [item for item in manifest if item["path"] == relative]
    if len(records) != 1 or not path.is_file() or file_sha256(path) != records[0]["sha256"]:
        raise ValueError("Missing, unregistered or changed GNN artifact: " + relative)
    return path


def read_graph(directory, decision_at, *, policy="strict", allow_non_pit=False,
               families=None, add_reverse=False):
    facts = pd.read_parquet(registered_path(directory, "facts.parquet"))
    entities = pd.read_parquet(registered_path(directory, "entities.parquet"))
    return graph_inputs(facts, entities, decision_at, policy=policy, allow_non_pit=allow_non_pit,
                        families=families, add_reverse=add_reverse)


def stock_graph_snapshot(directory, tickers, decision_at, *, channel,
                         policy="strict", allow_non_pit=False, add_reverse=False,
                         share_class_policy="reject"):
    """Single-channel bridge to the existing stock GNN, using presence weights.

    Choose one instrument per issuer, or explicitly accept replicated class
    messages. Prefer the heterogeneous graph to share one economic embedding.
    """
    from .multimodal import GraphSnapshot
    if policy != "strict" and not allow_non_pit:
        raise ValueError("Non-PIT graph requires allow_non_pit=True")
    if not isinstance(channel, str) or not channel or channel == "all":
        raise ValueError("Choose one explicit economic graph channel")
    if channel not in ("shared_supplier", "shared_customer", "shared_partner"):
        tokens = channel.split(":")
        if len(tokens) != 3 or tokens[0] != "direct" or tokens[1] not in MESSAGE_FAMILIES or tokens[2] not in ef.PREDICATES:
            raise ValueError("Unknown economic graph channel")
    if share_class_policy not in ("reject", "replicate"):
        raise ValueError("Choose reject or explicit replicate share-class policy")
    if len(tickers) != len(set(tickers)):
        raise ValueError("Duplicate ticker slots")
    instruments = pd.read_parquet(registered_path(directory, "instruments.parquet"))
    mapping = instruments.set_index("ticker").issuer_id
    if not set(tickers).issubset(mapping.index):
        raise ValueError("Unknown instrument in economic graph")
    ids = mapping.loc[list(tickers)]
    if ids.duplicated().any() and share_class_policy == "reject":
        raise ValueError("Multiple share classes: choose one per issuer or explicitly replicate")
    facts = pd.read_parquet(registered_path(directory, "facts.parquet"))
    selected = asof(facts, decision_at, policy=policy)
    projected = stock_projection(selected, instruments)
    chosen = projected.loc[projected.channel.eq(channel)]
    positions = {}
    for position, issuer in enumerate(ids):
        positions.setdefault(issuer, []).append(position)
    pairs = set()
    for edge in chosen.itertuples():
        for source in positions.get(edge.source, []):
            for target in positions.get(edge.target, []):
                if source != target:
                    pairs.add((source, target))
                    if add_reverse:
                        pairs.add((target, source))
    index = np.asarray(sorted(pairs), dtype=np.int64).reshape(-1, 2).T
    now = ef.instant(decision_at)
    return GraphSnapshot(session=now, source_end=now, edge_index=index,
                         edge_weight=np.ones(index.shape[1], dtype=np.float32))


def read_features(directory, ticker, *, policy="strict", allow_non_pit=False):
    if not isinstance(ticker, str) or not re.fullmatch(r"[A-Z][A-Z0-9.-]*", ticker):
        raise ValueError("Expected ticker, not path")
    if policy not in ("strict", "publication_proxy"):
        raise ValueError("Choose strict or publication_proxy")
    if policy != "strict" and not allow_non_pit:
        raise ValueError("Non-PIT features require allow_non_pit=True")
    path = registered_path(directory, f"exploratory/publication_proxy/{ticker}.parquet")
    frame = pd.read_parquet(path)
    if policy == "strict":
        recipe = json.loads((Path(directory) / "recipe.json").read_text(encoding="utf-8"))
        if not pd.to_datetime(frame.structural_bar_close, utc=True).lt(ef.instant(recipe["captured_at"])).all():
            raise ValueError("Only historical pilot grids are materialized")
        frame.loc[:, list(FEATURE_COLUMNS)] = np.nan
        for name in FEATURE_COLUMNS:
            if ".mask." in name:
                frame[name] = 0.
    frame.attrs.update(policy=policy, point_in_time=False, corpus_complete=False)
    return frame
