"""Typed, evidence-bound graph inputs; no inferred customer links or fake weights.

Receipt availability is strict by default. Date-only publication replay and
retrospective snapshots are separate, explicitly non-PIT exploration policies.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

RELATION_TYPES = (
    "classified_sector", "classified_industry", "owns", "partner", "supplier",
    "competitor", "manufactures_material", "processes_material", "serves_industry",
    "input_dependency", "inspects_material", "supplies_material", "statistical_exposure",
)
POLICIES = ("strict", "publication_proxy", "retrospective")


def _instant(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Relation clocks must be explicit timezone-aware instants")
    return stamp.tz_convert("UTC")


def validate_relations(frame, nodes):
    required = {"relationship_id", "source_entity_id", "target_entity_id", "relation_type",
                "source_id", "source_url", "evidence_quote", "available_at", "verified_at",
                "published_date", "economic_from", "economic_to", "weight", "weight_basis",
                "state", "point_in_time"}
    if not required.issubset(frame):
        raise ValueError(f"Missing relation columns: {sorted(required - set(frame))}")
    if nodes.entity_id.duplicated().any():
        raise ValueError("Duplicate graph node identities")
    node_clocks = pd.Series([_instant(v) for v in nodes.available_at], index=nodes.entity_id)
    out = frame.copy()
    identities = set(nodes.entity_id)
    if not out.relation_type.isin(RELATION_TYPES).all():
        raise ValueError("Unknown typed relation")
    if not out.source_entity_id.isin(identities).all() or not out.target_entity_id.isin(identities).all():
        raise ValueError("Unresolved relation endpoint")
    if out.source_entity_id.eq(out.target_entity_id).any():
        raise ValueError("Evidence relations cannot be self loops")
    if out.relationship_id.duplicated().any():
        raise ValueError("Duplicate relationship identity; version histories must be resolved upstream")
    out["available_at"] = pd.to_datetime([_instant(v) for v in out.available_at], utc=True)
    out["verified_at"] = pd.to_datetime([_instant(v) for v in out.verified_at], utc=True)
    if (out.available_at < out.verified_at).any():
        raise ValueError("Strict availability precedes verification")
    if (out.available_at < out.source_entity_id.map(node_clocks)).any() or (out.available_at < out.target_entity_id.map(node_clocks)).any():
        raise ValueError("Strict relation availability precedes endpoint availability")
    for field in ("published_date", "economic_from", "economic_to"):
        for value in out[field].dropna():
            if pd.Timestamp(value).strftime("%Y-%m-%d") != value:
                raise ValueError("Economic/publication dates require ISO date-only strings")
    interval = out.economic_from.notna() & out.economic_to.notna()
    if (out.loc[interval, "economic_from"] >= out.loc[interval, "economic_to"]).any():
        raise ValueError("Empty economic interval")
    weights = pd.to_numeric(out.weight, errors="raise")
    if ((weights.notna()) & (~np.isfinite(weights) | weights.lt(0) | weights.gt(1))).any():
        raise ValueError("Economic fractions must be in [0,1] or unknown")
    if ((weights.notna()) & ~out.weight_basis.isin(("ownership_fraction", "revenue_fraction", "supply_fraction"))).any():
        raise ValueError("A known economic weight needs an explicit denominator")
    for row in out.itertuples():
        if not isinstance(row.source_url, str) or not row.source_url.startswith(("https://", "local://")):
            raise ValueError("An evidence locator is required")
        if not isinstance(row.evidence_quote, str) or not row.evidence_quote.strip():
            raise ValueError("Relation requires an explicit evidence excerpt")
        if row.state not in ("existing", "announced", "historical"):
            raise ValueError("Unknown evidence state")
        if not isinstance(row.point_in_time, (bool, np.bool_)):
            raise ValueError("PIT flags cannot be inferred from the presence of a date")
    out["weight"] = weights.astype(float)
    return out


def relations_asof(relations, nodes, decision_at, *, policy="strict", include_announced=False):
    if policy not in POLICIES:
        raise ValueError("Choose strict, publication_proxy or retrospective")
    decision = _instant(decision_at)
    out = validate_relations(relations, nodes)
    known = out.available_at.le(decision)
    if policy == "publication_proxy":
        # Dates are not source publication hours. Midnight NEXT NY date is a
        # declared conservative replay convention, never a PIT certification.
        dated = out.published_date.notna()
        proxy = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns, UTC]")
        proxy.loc[dated] = (pd.DatetimeIndex(out.loc[dated, "published_date"])
            .tz_localize("America/New_York") + pd.DateOffset(days=1)).tz_convert("UTC")
        known |= dated & proxy.le(decision)
        # Undated node identities cannot be silently backdated for an alias replay.
        # All retained IDs are local, explicitly supplied security/context proxies.
    elif policy == "retrospective":
        known[:] = True
    date = decision.strftime("%Y-%m-%d")
    active = (out.economic_from.isna() | out.economic_from.le(date)) & (out.economic_to.isna() | out.economic_to.gt(date))
    # Planned deliveries are retained in the corpus, not silently activated.
    state = out.state.isin(("existing", "announced") if include_announced else ("existing",))
    return out.loc[known & active & state].copy()


@dataclass(frozen=True)
class TypedGraphSnapshot:
    node_ids: tuple[str, ...]
    relation_names: tuple[str, ...]
    edge_index: np.ndarray
    edge_type: np.ndarray
    economic_weight: np.ndarray
    weight_known: np.ndarray
    edge_state: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    policy: str

    @property
    def message_presence_weight(self):
        """Unit adjacency is an algorithm choice, not a made-up business percentage."""
        return np.ones(self.edge_index.shape[1], dtype=np.float32)


def build_typed_snapshot(relations, nodes, decision_at, *, policy="strict", include_announced=False):
    selected = relations_asof(relations, nodes, decision_at, policy=policy, include_announced=include_announced)
    available = pd.to_datetime(nodes.available_at, utc=True).le(_instant(decision_at)) if policy == "strict" else np.ones(len(nodes), dtype=bool)
    ids = tuple(nodes.loc[available, "entity_id"])
    locations = {entity: i for i, entity in enumerate(ids)}
    index = np.asarray([(locations[r.source_entity_id], locations[r.target_entity_id])
                        for r in selected.itertuples()], dtype=np.int64).reshape(-1, 2).T
    weights = selected.weight.to_numpy(dtype=np.float64)
    return TypedGraphSnapshot(ids, RELATION_TYPES, index,
        np.asarray([RELATION_TYPES.index(kind) for kind in selected.relation_type], dtype=np.int64),
        weights, np.isfinite(weights), tuple(selected.state), tuple(selected.relationship_id), policy)


def security_pair_edges(relations, nodes, decision_at, *, policy="strict", kinds=("sector", "industry", "documented", "shared_material")):
    """Typed projection for stock-only GNNs; retain the full heterogeneous graph too.

    Same material is a declared shared exposure, never relabelled as supplier.
    Directed supply/ownership remains directed; reverse messaging is a caller choice.
    """
    if set(kinds) - {"sector", "industry", "documented", "shared_material"}:
        raise ValueError("Unknown security projection")
    selected = relations_asof(relations, nodes, decision_at, policy=policy)
    usable = nodes.node_type.eq("security")
    if "price_available" in nodes:
        usable &= nodes.price_available.eq(True)
    stocks = set(nodes.loc[usable, "entity_id"])
    rows = []
    for name, relation in (("sector", "classified_sector"), ("industry", "classified_industry"),
                           ("shared_material", "processes_material")):
        if name not in kinds:
            continue
        subset = selected.loc[selected.relation_type.eq(relation) & selected.source_entity_id.isin(stocks)]
        if name == "shared_material":
            subset = selected.loc[selected.relation_type.isin(("processes_material", "input_dependency", "manufactures_material", "inspects_material", "supplies_material"))
                                  & selected.source_entity_id.isin(stocks)]
        for target, group in subset.groupby("target_entity_id"):
            members = sorted(group.source_entity_id.unique())
            evidence = json.dumps(sorted(group.relationship_id), separators=(",", ":"))
            for source in members:
                for destination in members:
                    if source != destination:
                        rows.append(dict(source_entity_id=source, target_entity_id=destination,
                            relation_type="same_" + name, context_entity_id=target,
                            evidence_ids=evidence, economic_weight=np.nan))
    if "documented" in kinds:
        for row in selected.loc[selected.source_entity_id.isin(stocks) & selected.target_entity_id.isin(stocks)].itertuples():
            rows.append(dict(source_entity_id=row.source_entity_id, target_entity_id=row.target_entity_id,
                relation_type=row.relation_type, context_entity_id=None,
                evidence_ids=json.dumps([row.relationship_id]), economic_weight=row.weight))
    result = pd.DataFrame(rows, columns=["source_entity_id", "target_entity_id", "relation_type", "context_entity_id", "evidence_ids", "economic_weight"])
    result["projection_policy"] = policy
    result["decision_at"] = _instant(decision_at)
    return result


def stock_graph_snapshot(projected, tickers, session, *, relation_type, allow_non_pit=False):
    """Explicit single-relation bridge to existing GraphSnapshot, no type collapse."""
    from .multimodal import GraphSnapshot
    if "projection_policy" not in projected or "decision_at" not in projected:
        raise ValueError("Graph projection must carry its availability policy and decision clock")
    if not allow_non_pit and projected.projection_policy.ne("strict").any():
        raise ValueError("Non-PIT graph requires explicit allow_non_pit=True")
    now = _instant(session)
    if pd.to_datetime(projected.decision_at, utc=True).gt(now).any():
        raise ValueError("Cannot use a future graph projection")
    names = {"stock:" + ticker: i for i, ticker in enumerate(tickers)}
    selected = projected.loc[projected.relation_type.eq(relation_type)]
    selected = selected.loc[selected.source_entity_id.isin(names) & selected.target_entity_id.isin(names)]
    pairs = sorted({(names[r.source_entity_id], names[r.target_entity_id]) for r in selected.itertuples()})
    index = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    return GraphSnapshot(session=now, source_end=now, edge_index=index,
                         edge_weight=np.ones(len(pairs), dtype=np.float32))


def read_sector_features(directory, ticker, *, policy="strict"):
    """Load the sidecar with an explicit classification-availability policy.

    Current classifications have no certified historical publication clocks.
    Default historical rows therefore keep NaN, not retrospective membership.
    """
    if policy not in ("strict", "retrospective"):
        raise ValueError("Sector features support strict or explicit retrospective policy")
    root = Path(directory).resolve()
    if not isinstance(ticker, str) or not ticker or Path(ticker).name != ticker or any(c in ticker for c in "/\\:"):
        raise ValueError("Expected a single ticker, not a path")
    recipe = json.loads((root / "recipe.json").read_text(encoding="utf-8"))
    receipt = json.loads((root / "receipts" / (ticker + ".json")).read_text(encoding="utf-8"))
    path = (root / receipt["features"]["path"]).resolve()
    if root not in path.parents:
        raise ValueError("Receipt points outside sidecar root")
    fingerprint = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(block)
    if fingerprint.hexdigest() != receipt["features"]["sha256"]:
        raise ValueError("Sector feature checksum mismatch")
    result = pd.read_parquet(path)
    available = _instant(recipe["captured_at"])
    if policy == "strict":
        missing = pd.to_datetime(result.structural_bar_close, utc=True).lt(available)
        result.loc[missing, receipt["columns"]] = np.nan
        result["classification.mask.historical_known"] = (~missing).astype(float)
        result["classification.mask.retrospective"] = 0.0
    result.attrs.update(classification_policy=policy, classification_available_at=available.isoformat(),
                        classification_point_in_time=False)
    return result
