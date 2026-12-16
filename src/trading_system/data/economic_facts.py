"""Versioned economic evidence: measurements are not adjacency weights.

This module intentionally leaves the frozen sector-relations-v2 recipe intact.
Unreviewed report rows are staging data, never graph edges. Publication replay
is explicitly non-PIT and never rewrites a real receipt/verification clock.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np
import pandas as pd

PREDICATES = (
    "classified_sector", "classified_industry", "instrument_of", "owns", "partner",
    "supplier", "competitor", "manufactures_material", "processes_material",
    "serves_industry", "input_dependency", "inspects_material", "supplies_material",
    "license", "distribution", "franchise", "joint_venture", "acquisition",
    "funding", "geographic_exposure", "product_exposure", "concentration",
    "program_exposure", "identity_change", "spin_off", "statistical_exposure", "customer_licensee",
)
OPERATORS = ("eq", "approx", "gt", "gte", "lt", "lte", "range", "qualitative", "unknown")
POLICIES = ("strict", "publication_proxy", "retrospective")
STATES = ("existing", "announced", "completed", "terminated", "historical")
FACT_COLUMNS = (
    "fact_id", "series_id", "subject", "predicate", "object", "scope", "source_id",
    "evidence_summary", "report_line", "observation_period", "observation_end", "economic_from",
    "economic_to", "state", "published_date", "available_at", "verified_at",
    "review_status", "point_in_time", "topology_eligible", "supersedes",
)
MEASURE_COLUMNS = (
    "measurement_id", "fact_id", "metric", "operator", "value", "estimate",
    "lower_bound", "upper_bound", "lower_inclusive", "upper_inclusive", "unit",
    "denominator", "qualitative_value",
)


def stable_id(prefix, value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()
    return prefix + hashlib.sha256(encoded).hexdigest()


def instant(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Evidence clock must be timezone-aware")
    return stamp.tz_convert("UTC")


def _date(value):
    if pd.isna(value):
        return None
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("Expected an ISO date, not a year or fiscal period")
    pd.Timestamp(value)
    return value


def measurement(fact_id, metric, operator, amount, unit, denominator):
    """Bounded values never acquire an invented exact point estimate."""
    if operator not in OPERATORS:
        raise ValueError("Unknown measurement operator")
    result = dict.fromkeys(MEASURE_COLUMNS)
    result.update(fact_id=fact_id, metric=metric, operator=operator, unit=unit,
                  denominator=denominator, lower_inclusive=False, upper_inclusive=False)
    result["measurement_id"] = stable_id("measure:", [fact_id, metric, operator, amount, unit, denominator])
    if operator == "eq":
        result["value"] = amount
        result.update(lower_bound=amount, upper_bound=amount, lower_inclusive=True, upper_inclusive=True)
    elif operator == "approx":
        result["estimate"] = amount
    elif operator in ("gt", "gte"):
        result.update(lower_bound=amount, lower_inclusive=operator == "gte")
    elif operator in ("lt", "lte"):
        result.update(upper_bound=amount, upper_inclusive=operator == "lte")
    elif operator == "range":
        result.update(lower_bound=amount[0], upper_bound=amount[1], lower_inclusive=True, upper_inclusive=True)
    elif operator == "qualitative":
        result["qualitative_value"] = amount
    elif amount is not None:
        raise ValueError("Unknown measurements cannot contain a number")
    return result


def validate_bundle(facts, measures, entities, sources):
    """Validate identities, evidence clocks, dimensional units and numeric bounds."""
    if not set(FACT_COLUMNS).issubset(facts) or not set(MEASURE_COLUMNS).issubset(measures):
        raise ValueError("Incomplete economic fact/measurement schema")
    for frame, key in ((facts, "fact_id"), (measures, "measurement_id"), (entities, "entity_id"), (sources, "source_id")):
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise ValueError(f"Null or duplicate identity: {key}")
    if not facts.subject.isin(entities.entity_id).all() or not facts.object.isin(entities.entity_id).all():
        raise ValueError("Unresolved economic endpoint")
    if not facts.source_id.isin(sources.source_id).all() or not measures.fact_id.isin(facts.fact_id).all():
        raise ValueError("Unresolved source or measurement fact")
    if not facts.predicate.isin(PREDICATES).all() or not facts.state.isin(STATES).all():
        raise ValueError("Unknown predicate or state")
    if not facts.review_status.eq("verified").all():
        raise ValueError("Candidate report rows must not enter the verified fact store")
    for row in sources.itertuples():
        if not row.url.startswith(("https://", "local://")):
            raise ValueError("Real evidence URL required; opaque citation IDs are insufficient")
        _date(row.published_date)
        instant(row.verified_at)
    clocks = entities.set_index("entity_id").available_at.map(instant)
    documents = sources.set_index("source_id")
    for row in facts.itertuples():
        available, verified = instant(row.available_at), instant(row.verified_at)
        doc = documents.loc[row.source_id]
        if available < verified or available < instant(doc.verified_at):
            raise ValueError("Receipt availability cannot precede verification")
        if available < clocks[row.subject] or available < clocks[row.object]:
            raise ValueError("Fact availability precedes its endpoint")
        if _date(row.published_date) != _date(doc.published_date):
            raise ValueError("Fact publication must match its evidence document")
        if pd.notna(row.published_date) and row.published_date > available.tz_convert("America/New_York").strftime("%Y-%m-%d"):
            raise ValueError("Receipt cannot precede the stated publication date")
        begin, end = _date(row.economic_from), _date(row.economic_to)
        observed = _date(row.observation_end)
        if observed and pd.notna(row.published_date) and observed > row.published_date and row.state != "announced":
            raise ValueError("An actual observation cannot postdate publication")
        if begin and end and begin >= end:
            raise ValueError("Empty economic validity interval")
        if not isinstance(row.point_in_time, (bool, np.bool_)) or row.point_in_time:
            raise ValueError("This research import does not certify historical PIT")
        if not isinstance(row.topology_eligible, (bool, np.bool_)):
            raise ValueError("Topology eligibility must be explicit boolean")
        if not str(row.scope).strip() or not str(row.evidence_summary).strip():
            raise ValueError("Scope and evidence summary required")
        if row.subject == row.object:
            raise ValueError("Economic facts cannot create self-loops")
        if pd.notna(row.supersedes) and row.supersedes not in set(facts.fact_id):
            raise ValueError("Superseded fact must resolve")
    for row in measures.itertuples():
        if row.operator not in OPERATORS or not row.metric or not row.denominator or not row.unit:
            raise ValueError("Measurement requires operator, unit and denominator")
        numeric = [row.value, row.estimate, row.lower_bound, row.upper_bound]
        for value in numeric:
            if pd.notna(value) and (not np.isfinite(value) or value < 0 or (row.unit == "fraction" and value > 1)):
                raise ValueError("Invalid economic value or fraction")
        if pd.notna(row.lower_bound) and pd.notna(row.upper_bound) and row.lower_bound > row.upper_bound:
            raise ValueError("Reversed bounds")
        if row.operator != "eq" and pd.notna(row.value):
            raise ValueError("A bounded/approximate value is not an exact scalar")
        if row.operator != "approx" and pd.notna(row.estimate):
            raise ValueError("Only approximate measurements have estimates")
        if row.operator == "eq" and (pd.isna(row.value) or row.lower_bound != row.value or row.upper_bound != row.value):
            raise ValueError("Exact measurements require matching bounds")
        if row.operator == "approx" and pd.isna(row.estimate):
            raise ValueError("Approximate estimate missing")
        if row.operator in ("gt", "gte", "range") and pd.isna(row.lower_bound):
            raise ValueError("Lower bound missing")
        if row.operator in ("lt", "lte", "range") and pd.isna(row.upper_bound):
            raise ValueError("Upper bound missing")
        if row.operator in ("qualitative", "unknown") and any(pd.notna(v) for v in numeric):
            raise ValueError("Qualitative/unknown measurements cannot invent numeric values")
    return facts, measures


def facts_asof(facts, decision_at, *, policy="strict", max_age_days=550, include_announced=False):
    if policy not in POLICIES:
        raise ValueError("Choose strict, publication_proxy or retrospective")
    if not facts.review_status.eq("verified").all():
        raise ValueError("Unreviewed candidates cannot enter an as-of graph")
    if max_age_days is not None and max_age_days <= 0:
        raise ValueError("Evidence expiration must be positive")
    decision = instant(decision_at)
    known_clock = pd.to_datetime(facts.available_at, utc=True)
    publication_clock = pd.Series(pd.NaT, index=facts.index, dtype="datetime64[ns, UTC]")
    dated = facts.published_date.notna()
    publication_clock.loc[dated] = (pd.DatetimeIndex(facts.loc[dated, "published_date"])
        .tz_localize("America/New_York") + pd.DateOffset(days=1)).tz_convert("UTC")
    if policy == "publication_proxy":
        known_clock = publication_clock
        # No fallback to a fabricated publication for undated documents.
    keep = known_clock.le(decision)
    if policy == "retrospective":
        keep[:] = True
    date = decision.strftime("%Y-%m-%d")
    keep &= (facts.economic_from.isna() | facts.economic_from.le(date))
    # Resolve supersession before removing terminal records, otherwise an old
    # existing record could resurrect after the termination became public.
    visible = facts.loc[keep].copy()
    removed = set(visible.supersedes.dropna())
    visible = visible.loc[~visible.fact_id.isin(removed)]
    order = publication_clock.fillna(pd.to_datetime(facts.available_at, utc=True))
    visible = visible.assign(_order=order.loc[visible.index]).sort_values(["_order", "available_at", "fact_id"]).drop_duplicates("series_id", keep="last").drop(columns="_order")
    if policy != "retrospective" and max_age_days is not None:
        # Re-reading an old document does not refresh its economic information.
        age = (decision - order.loc[visible.index]).dt.total_seconds()
        visible = visible.loc[age.le(max_age_days * 86400)]
    active = visible.economic_to.isna() | visible.economic_to.gt(date)
    states = ("existing", "completed", "announced") if include_announced else ("existing", "completed")
    return visible.loc[active & visible.state.isin(states)].copy()


@dataclass(frozen=True)
class EconomicGraphSnapshot:
    node_ids: tuple[str, ...]
    relation_names: tuple[str, ...]
    edge_index: np.ndarray
    edge_type: np.ndarray
    fact_ids: tuple[str, ...]
    policy: str
    decision_at: pd.Timestamp

    @property
    def message_presence_weight(self):
        return np.ones(len(self.fact_ids), dtype=np.float32)


def build_economic_graph(facts, entities, decision_at, *, policy="strict", include_announced=False):
    selected = facts_asof(facts, decision_at, policy=policy, include_announced=include_announced)
    selected = selected.loc[selected.topology_eligible]
    node_mask = pd.to_datetime(entities.available_at, utc=True).le(instant(decision_at)) if policy == "strict" else np.ones(len(entities), bool)
    ids = tuple(entities.loc[node_mask, "entity_id"])
    positions = {name: i for i, name in enumerate(ids)}
    if not selected.subject.isin(positions).all() or not selected.object.isin(positions).all():
        raise ValueError("Economic graph contains an unavailable node")
    index = np.asarray([(positions[r.subject], positions[r.object]) for r in selected.itertuples()], dtype=np.int64).reshape(-1, 2).T
    return EconomicGraphSnapshot(ids, PREDICATES, index,
        np.asarray([PREDICATES.index(v) for v in selected.predicate], dtype=np.int64),
        tuple(selected.fact_id), policy, instant(decision_at))


DEGREE_FEATURES = {"supplier_count": ("supplier", "in"), "customer_count": ("supplier", "out"),
                   "partner_count": ("partner", "both"), "competitor_count": ("competitor", "both"),
                   "owned_entity_count": ("owns", "out"), "license_count": ("license", "both"),
                   "distribution_count": ("distribution", "both"),
                   "customer_licensee_count": ("customer_licensee", "out"),
                   "commercial_provider_count": ("customer_licensee", "in")}
FEATURE_COLUMNS = tuple("gnn.documented." + key for key in DEGREE_FEATURES) + (
    "gnn.documented.external_counterparty_ratio", "gnn.evidence.fact_count",
    "gnn.evidence.source_count", "gnn.evidence.age_days", "gnn.mask.observed",
    "gnn.mask.publication_proxy", "gnn.mask.retrospective",
    "gnn.customer_share.named_exact", "gnn.customer_share.named_approx",
    "gnn.customer_share.named_lower_bound", "gnn.customer_share.named_upper_bound",
    "gnn.customer_share.anonymous_exact", "gnn.customer_share.anonymous_approx",
    "gnn.customer_share.anonymous_lower_bound", "gnn.customer_share.anonymous_upper_bound",
)


def issuer_features(facts, measures, instrument_map, decision_at, *, policy="strict", max_age_days=550):
    """Counts describe the documented corpus, never a complete supply network."""
    selected = facts_asof(facts, decision_at, policy=policy, max_age_days=max_age_days)
    graph = selected.loc[selected.topology_eligible]
    tradable = set(instrument_map.issuer_id)
    records = []
    for issuer in sorted(tradable):
        relevant = selected.loc[(selected.subject.eq(issuer) | selected.object.eq(issuer)) & ~selected.predicate.isin(("instrument_of", "classified_sector", "classified_industry"))]
        row = dict.fromkeys(FEATURE_COLUMNS, np.nan)
        row.update(issuer_id=issuer)
        row["gnn.mask.observed"] = float(not relevant.empty)
        row["gnn.mask.publication_proxy"] = float(policy == "publication_proxy")
        row["gnn.mask.retrospective"] = float(policy == "retrospective")
        if not relevant.empty:
            row["gnn.evidence.fact_count"] = len(relevant)
            row["gnn.evidence.source_count"] = relevant.source_id.nunique()
            if policy == "strict":
                last = pd.to_datetime(relevant.available_at, utc=True).max()
            else:
                dated = relevant.published_date.dropna()
                last = ((pd.DatetimeIndex(dated).tz_localize("America/New_York") + pd.DateOffset(days=1)).tz_convert("UTC").max()) if len(dated) else pd.NaT
            age = (instant(decision_at) - last).total_seconds() / 86400 if pd.notna(last) else np.nan
            row["gnn.evidence.age_days"] = age if age >= 0 else np.nan
            neighbors = set()
            for key, (predicate, direction) in DEGREE_FEATURES.items():
                subset = graph.loc[graph.predicate.eq(predicate)]
                targets = set(subset.loc[subset.subject.eq(issuer), "object"]) if direction in ("both", "out") else set()
                origins = set(subset.loc[subset.object.eq(issuer), "subject"]) if direction in ("both", "in") else set()
                found = targets | origins
                # Zero is zero DOCUMENTED neighbors, conditional on observation,
                # not proof that the company has no real-world counterparties.
                row["gnn.documented." + key] = len(found)
                neighbors |= found
            if neighbors:
                row["gnn.documented.external_counterparty_ratio"] = len(neighbors - tradable) / len(neighbors)
            claims = relevant.loc[relevant.subject.eq(issuer)]
            numeric = measures.loc[measures.fact_id.isin(claims.fact_id) & measures.metric.eq("customer_revenue_share") & measures.unit.eq("fraction")]
            anonymous_ids = set(claims.loc[claims.object.str.startswith("anonymous:"), "fact_id"])
            for label, anonymous in (("anonymous", True), ("named", False)):
                values = numeric.loc[numeric.fact_id.isin(anonymous_ids) == anonymous]
                # Aggregated category weights are never assigned to individual clients.
                values = values.loc[~values.fact_id.isin(set(claims.loc[claims.object.str.startswith("group:"), "fact_id"]))]
                observations = claims.set_index("fact_id").observation_end
                dates = values.fact_id.map(observations)
                # Never compare an old fiscal-year concentration to a newer one
                # as if both described today's customers. Undated quantities stay
                # available in the fact store, not in this scalar aggregate.
                values = values.loc[dates.notna() & dates.eq(dates.max())]
                for metric, column in (("exact", "value"), ("approx", "estimate"), ("lower_bound", "lower_bound"), ("upper_bound", "upper_bound")):
                    row[f"gnn.customer_share.{label}_{metric}"] = values[column].max()
        records.append(row)
    result = instrument_map.merge(pd.DataFrame(records), on="issuer_id", validate="many_to_one")
    result.attrs.update(policy=policy, point_in_time=False, graph_source="documented_partial_corpus")
    return result


def read_economic_features(directory, ticker, *, policy="strict"):
    """Default loader masks the exploratory publication replay before receipt."""
    from pathlib import Path
    if policy not in ("strict", "publication_proxy"):
        raise ValueError("Choose strict or explicit publication_proxy feature loading")
    if not isinstance(ticker, str) or not re.fullmatch(r"[A-Z][A-Z0-9.-]*", ticker):
        raise ValueError("Expected a ticker, not a path")
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    name = f"exploratory/publication_proxy/{ticker}.parquet"
    registration = next((item for item in manifest if item["path"] == name), None)
    if registration is None:
        raise ValueError("Unregistered economic feature artifact")
    path = root / name
    fingerprint = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(block)
    if fingerprint.hexdigest() != registration["sha256"]:
        raise ValueError("Economic feature checksum mismatch")
    frame = pd.read_parquet(path)
    if policy == "strict":
        recipe = json.loads((root / "recipe.json").read_text(encoding="utf-8"))
        missing = pd.to_datetime(frame.structural_bar_close, utc=True).lt(instant(recipe["captured_at"]))
        if not missing.all():
            raise ValueError("Only historical pilot grids are materialized; compute future strict states from facts")
        frame.loc[:, list(FEATURE_COLUMNS)] = np.nan
        for column in ("gnn.mask.observed", "gnn.mask.publication_proxy", "gnn.mask.retrospective"):
            frame[column] = 0.
    frame.attrs.update(policy=policy, point_in_time=False, source_corpus_complete=False)
    return frame


def parse_research_report(text):
    """Lossless table staging. No language model guesses facts or edge direction."""
    section = ""
    table = -1
    expected_header = True
    records = []
    for line_no, line in enumerate(text.splitlines(), 1):
        if line.startswith("## "):
            section = line[3:]
        if not line.startswith("|"):
            expected_header = True
            continue
        if re.fullmatch(r"[| :\-]+", line):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if expected_header:
            table += 1
            header = cells
            expected_header = False
            continue
        if len(cells) != len(header):
            raise ValueError(f"Malformed report table at line {line_no}")
        kind = {0: "coverage", 1: "identity", 2: "fact", 3: "fact", 4: "fact", 5: "event", 6: "illustration"}.get(table, "feature_design")
        records.append(dict(candidate_id=f"report:L{line_no}", report_line=line_no, section=section,
            table_kind=kind, subject_text=cells[0], raw_cells_json=json.dumps(dict(zip(header, cells)), ensure_ascii=False),
            citation_ids=json.dumps(sorted(set(re.findall(r"turn\d+(?:search|view)\d+", line)))),
            review_status="candidate", historical_receipt=None, source_url=None))
    return pd.DataFrame(records)
