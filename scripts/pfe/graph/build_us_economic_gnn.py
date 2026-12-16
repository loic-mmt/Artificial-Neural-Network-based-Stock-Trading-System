"""Build versioned economic GNN features without touching frozen PFE/options files."""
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
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys

ROOT = _REPO_ROOT
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from trading_system.data import economic_facts as ef
from trading_system.data import economic_gnn as eg
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import atomic_parquet, digest
from scripts.pfe.ohlcv.download_us_hourly_pfe import atomic_json

BASE = ROOT / "data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v4"
OUTPUT = ROOT / "data/derived/pfe-us-hourly/economic-gnn-20251014-20261014-v5"
CURATION = ROOT / "configs/data/archive/us_economic_gnn_v3.json"
REPORTS = (ROOT / "docs/deep-research-report.md", ROOT / "docs/deep-research-report_2.md")
START, END = "2025-10-14T00:00:00Z", "2026-10-14T00:00:00Z"


def stage_report(path):
    """Stage every table by its real header, not positional assumptions from report 1."""
    rows, section, header = [], "", None
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if line.startswith("## "):
            section = line[3:]
        if not line.startswith("|"):
            header = None
            continue
        if re.fullmatch(r"[| :\-]+", line):
            continue
        cells = [value.strip() for value in line.strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if len(cells) != len(header):
            raise ValueError(f"Malformed research table: {path.name}:{line_no}")
        rows.append(dict(report=path.name, report_line=line_no, section=section,
            subject_text=cells[0], raw_cells_json=json.dumps(dict(zip(header, cells)), ensure_ascii=False),
            review_status="candidate", source_url=None))
    return pd.DataFrame(rows)


def extend_bundle(base, curation, now):
    names = ("facts", "measurements", "entities", "sources", "instruments")
    frames = {name: pd.read_parquet(eg.registered_path(base, name + ".parquet")) for name in names}
    facts, measures, entities, sources, instruments = (frames[name] for name in names)
    facts = facts.copy()
    # A continuation must retain reviewed families and conservative endings.
    # In particular, commercial lessors must not become physical suppliers,
    # and an uncertain Ulta ending must not be resurrected by a new version.
    defaults = dict(edge_family=facts.predicate.map(eg.family_for),
                    relation_status=facts.state, end_uncertain_from=None,
                    origin_report="deep-research-report.md", support_kind="legacy_verified_evidence")
    for column, value in defaults.items():
        if column not in facts:
            facts[column] = value
    # Preserve the old version's real availability and verification clocks.
    entity_rows = entities.set_index("entity_id").to_dict(orient="index")
    instrument_ids = instruments.set_index("ticker").issuer_id.to_dict()
    aliases = curation.get("aliases", {})

    def entity(name):
        name = aliases.get(name, name)
        if name in instrument_ids:
            identity, kind = instrument_ids[name], "issuer"
        elif name == "alphabet":
            identity, kind = "issuer:alphabet", "issuer"
        elif ":" in name:
            identity = name
            kind = {"context": "context", "program": "program", "country": "country",
                    "industry": "industry", "material": "material", "product": "product",
                    "anonymous": "anonymous_counterparty", "group": "aggregate_group",
                    "government": "government", "nonprofit": "nonprofit", "person": "person",
                    "external": "company"}.get(name.split(":")[0])
            if kind is None:
                raise ValueError("Unknown entity namespace: " + name)
        else:
            if name.isupper():
                raise ValueError("Unmapped ticker cannot become an external company: " + name)
            identity, kind = "external:" + name, "company"
        if identity not in entity_rows:
            entity_rows[identity] = dict(label=name, node_type=kind, available_at=now,
                hourly_available=False, identity_policy="current_explicit_proxy_not_historical_master")
        return identity

    source_rows = sources.set_index("source_id").to_dict(orient="index")
    for name, document in curation["sources"].items():
        if name in source_rows:
            raise ValueError("New evidence must not overwrite a registered source")
        if not document["url"].startswith("https://") or not document["summary"].strip():
            raise ValueError("Official URL and reviewed evidence summary required")
        ef._date(document.get("published_date"))
        source_rows[name] = dict(url=document["url"], published_date=document.get("published_date"),
            verified_at=now, evidence_quote=document["summary"], locator=document["locator"],
            date_evidence_url=document.get("date_evidence_url", document["url"]),
            hash_scope="authored evidence summary, NOT full primary document or verbatim quote",
            evidence_excerpt_sha256=ef.stable_id("", document["summary"]))
    additions, quantities = [], []
    for claim in curation["claims"]:
        subject, target = entity(claim["subject"]), entity(claim["object"])
        source = source_rows[claim["doc"]]
        if claim["predicate"] not in ef.PREDICATES or claim["edge_family"] not in eg.FAMILIES:
            raise ValueError("Unknown economic predicate or family")
        key = ef.stable_id("fact:", [subject, claim["predicate"], target, claim["doc"], claim["scope"]])
        item = dict(fact_id=key, series_id=claim.get("series_id", key), subject=subject,
            predicate=claim["predicate"], object=target, scope=claim["scope"], source_id=claim["doc"],
            evidence_summary=claim["scope"], report_line=claim.get("report_line"),
            observation_period=claim.get("period"), observation_end=claim.get("observed"),
            economic_from=claim.get("economic_from"), economic_to=claim.get("economic_to"),
            state=claim.get("state", "existing"), published_date=source["published_date"],
            available_at=now, verified_at=now, review_status="verified", point_in_time=False,
            topology_eligible=claim.get("topology", True), supersedes=claim.get("supersedes"),
            edge_family=claim["edge_family"], relation_status=claim.get("relation_status", claim.get("state", "existing")),
            end_uncertain_from=claim.get("end_uncertain_from"), origin_report=claim.get("origin_report"),
            support_kind="independent_primary_source_review")
        ef._date(item["end_uncertain_from"])
        if item["end_uncertain_from"] and (not item["economic_to"] or item["end_uncertain_from"] >= item["economic_to"]):
            raise ValueError("Uncertain ending requires a later explicit upper bound")
        if target.startswith(("anonymous:", "group:")) and item["topology_eligible"]:
            raise ValueError("Anonymous/aggregate observations cannot create named network edges")
        additions.append(item)
        quantities.extend(ef.measurement(key, *value) for value in claim.get("quantities", []))
    facts = pd.concat([facts, pd.DataFrame(additions)], ignore_index=True)
    measures = pd.concat([measures, pd.DataFrame(quantities, columns=ef.MEASURE_COLUMNS)], ignore_index=True)
    for column in ("value", "estimate", "lower_bound", "upper_bound"):
        measures[column] = pd.to_numeric(measures[column]).astype(float)
    entities = pd.DataFrame.from_dict(entity_rows, orient="index").rename_axis("entity_id").reset_index()
    sources = pd.DataFrame.from_dict(source_rows, orient="index").rename_axis("source_id").reset_index()
    ef.validate_bundle(facts, measures, entities, sources)
    return facts, measures, entities, sources, instruments


def feature_panel(facts, measures, instruments, clocks):
    boundaries = {pd.Timestamp(START)}
    dates = eg.publication_clocks(facts).dropna().unique()
    for date in dates:
        stamp = pd.Timestamp(date)
        boundaries.update((stamp, stamp + pd.Timedelta(days=550, nanoseconds=1),
                           stamp + pd.Timedelta(days=30, nanoseconds=1), stamp + pd.Timedelta(days=90, nanoseconds=1)))
    for column in ("economic_from", "economic_to", "end_uncertain_from"):
        boundaries.update(pd.to_datetime(facts[column].dropna(), utc=True))
    ordered = sorted(stamp for stamp in boundaries if pd.Timestamp(START) <= stamp <= pd.Timestamp(END))
    snapshots = []
    for count, boundary in enumerate(ordered, 1):
        if count == 1 or count % 20 == 0:
            print(f"GNN evidence states: {count}/{len(ordered)}", flush=True)
        snapshot = eg.features(facts, measures, instruments.loc[instruments.hourly_available], boundary, policy="publication_proxy")
        snapshot["known_from"] = boundary
        snapshots.append(snapshot)
    states = pd.concat(snapshots, ignore_index=True)
    outputs = {}
    age_columns = ("gnn.evidence.age_days", "gnn.network.evidence_age_min_days", "gnn.network.evidence_age_max_days")
    for ticker, grid in clocks.items():
        right = states.loc[states.ticker.eq(ticker)].sort_values("known_from")
        result = pd.merge_asof(grid.sort_values("structural_bar_close"), right[["known_from", *eg.FEATURE_COLUMNS]],
            left_on="structural_bar_close", right_on="known_from", direction="backward")
        elapsed = (result.structural_bar_close - result.known_from).dt.total_seconds()/86400
        for column in age_columns:
            result[column] += elapsed
        result = result.drop(columns="known_from")
        result = result.astype({column: "float32" for column in eg.FEATURE_COLUMNS})
        if np.isinf(result[list(eg.FEATURE_COLUMNS)].to_numpy()).any():
            raise ValueError("Infinite economic GNN feature")
        outputs[ticker] = result
    return outputs, states, len(ordered)


def execute(args):
    base, output = args.base.resolve(), args.output_dir.resolve()
    curation = json.loads(args.curation.read_text(encoding="utf-8"))
    code = (Path(__file__), ROOT / "src/trading_system/data/economic_gnn.py", ROOT / "src/trading_system/data/economic_facts.py")
    inputs = (args.curation, base / "manifest.json", base / "recipe.json", *REPORTS)
    fixed = dict(schema_version=4, inputs=sealed_inputs(inputs),
        code=sealed_code(code, style="relative"),
        packages={name: importlib.metadata.version(name) for name in ("numpy", "pandas", "pyarrow")},
        start=START, end_exclusive=END, max_source_age_days=550, point_in_time=False)
    recipe_path = output / "recipe.json"
    if recipe_path.exists():
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        if not args.resume or any(recipe.get(key) != value for key, value in fixed.items()):
            raise ValueError("Changed GNN recipe: use a new destination")
        if (output / "manifest.json").exists():
            manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            for record in manifest:
                eg.registered_path(output, record["path"])
            # Parent evidence is also immutable, even on a no-compute resume.
            parent_manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
            consumed = {"facts.parquet", "measurements.parquet", "entities.parquet", "sources.parquet",
                        "instruments.parquet", "review_queue.parquet", "inherited_review_queue.parquet"}
            for record in parent_manifest:
                if record["path"] in consumed or record["path"].startswith("exploratory/publication_proxy/"):
                    eg.registered_path(base, record["path"])
            return json.loads((output / "report.json").read_text(encoding="utf-8"))
    elif any(path.name != ".writer.lock" for path in output.iterdir()):
        raise ValueError("Refuse unregistered GNN output directory")
    else:
        recipe = dict(fixed, captured_at=datetime.now(timezone.utc).isoformat())
        atomic_json(recipe_path, recipe)
    facts, measures, entities, sources, instruments = extend_bundle(base, curation, recipe["captured_at"])
    clocks = {}
    for ticker in instruments.loc[instruments.hourly_available, "ticker"]:
        old = pd.read_parquet(eg.registered_path(base, f"exploratory/publication_proxy/{ticker}.parquet"),
                              columns=["timestamp", "ticker", "structural_bar_close"])
        if old.timestamp.duplicated().any() or old.ticker.ne(ticker).any() or not old.structural_bar_close.eq(old.timestamp + pd.Timedelta("1h")).all():
            raise ValueError("Changed immutable decision grid")
        clocks[ticker] = old
    files = []

    def save(frame, relative):
        path = output / relative
        atomic_parquet(frame, path)
        files.append(dict(path=relative, sha256=eg.file_sha256(path), bytes=path.stat().st_size))

    for name, frame in (("facts", facts), ("measurements", measures), ("entities", entities),
                        ("sources", sources), ("instruments", instruments)):
        save(frame, name + ".parquet")
    staged = pd.concat([stage_report(path) for path in REPORTS], ignore_index=True)
    # Candidate tables remain candidate unless the exact reviewed assertion is linked.
    # New verified assertions live in facts, not an automatic whole-row certification.
    save(staged, "report_candidates.parquet")
    queue_name = "review_queue.parquet" if (base / "review_queue.parquet").exists() else "inherited_review_queue.parquet"
    save(pd.read_parquet(eg.registered_path(base, queue_name)), "inherited_review_queue.parquet")
    panels, states, state_count = feature_panel(facts, measures, instruments, clocks)
    save(states, "feature_states.parquet")
    for ticker, panel in panels.items():
        save(panel, f"exploratory/publication_proxy/{ticker}.parquet")
    for policy in ef.POLICIES:
        for label, stamp in (("pilot_start", START), ("pilot_end", pd.Timestamp(END)-pd.Timedelta("1ns")),
                             ("receipt", recipe["captured_at"])):
            selected = eg.asof(facts, stamp, policy=policy)
            save(eg.economic_edges(selected), f"graphs/{policy}_{label}.parquet")
            save(eg.stock_projection(selected, instruments), f"stock_projections/{policy}_{label}.parquet")
    business = facts.loc[~facts.predicate.isin(eg.EXCLUDED)]
    touched = set(business.subject) | set(business.object)
    latest = eg.features(facts, measures, instruments, pd.Timestamp(END)-pd.Timedelta("1ns"), policy="publication_proxy").set_index("ticker")
    coverage = instruments.loc[instruments.hourly_available].copy()
    coverage["verified_business_fact"] = coverage.issuer_id.isin(touched)
    for field in ("gnn.mask.observed", "gnn.network.mask.named_network", "gnn.network.degree"):
        coverage[field] = coverage.ticker.map(latest[field])
    for label, column in (("proxy", "gnn.mask.observed"), ("named_network", "gnn.network.mask.named_network")):
        fractions = {ticker: float(panel[column].eq(1).mean()) for ticker, panel in panels.items()}
        coverage[label + "_observed_fraction"] = coverage.ticker.map(fractions)
        coverage[label + "_ever_observed"] = coverage[label + "_observed_fraction"].gt(0)
    coverage["complete_economic_coverage"] = False
    coverage["historical_classification_verified"] = False
    save(coverage, "ticker_coverage.parquet")
    missing = dict(tickers_without_verified_business_fact=coverage.loc[~coverage.verified_business_fact, "ticker"].tolist(),
        tickers_without_end_proxy_observation=coverage.loc[coverage["gnn.mask.observed"].ne(1), "ticker"].tolist(),
        tickers_without_end_named_network=coverage.loc[coverage["gnn.network.mask.named_network"].ne(1), "ticker"].tolist(),
        historical_classification_missing=coverage.ticker.tolist(), complete_economic_coverage=False,
        note="A documentary link is not complete economic coverage. Current identities and publication replay are NOT certified historical PIT.")
    atomic_json(output / "remaining_work.json", missing)
    files.append(dict(path="remaining_work.json", sha256=eg.file_sha256(output / "remaining_work.json")))
    report = dict(status="complete", captured_at=recipe["captured_at"], recipe_sha256=digest(recipe),
        new_primary_sources=len(curation["sources"]), new_reviewed_assertions=len(curation["claims"]),
        facts=len(facts), measurements=len(measures), entities=len(entities), hourly_tickers=len(coverage),
        tickers_with_verified_business_fact=int(coverage.verified_business_fact.sum()),
        tickers_with_end_proxy_observation=int(coverage["gnn.mask.observed"].eq(1).sum()),
        tickers_with_end_named_network=int(coverage["gnn.network.mask.named_network"].eq(1).sum()),
        tickers_with_any_proxy_observation=int(coverage.proxy_ever_observed.sum()),
        tickers_with_any_named_network=int(coverage.named_network_ever_observed.sum()),
        feature_columns=len(eg.FEATURE_COLUMNS), feature_rows=sum(len(panel) for panel in panels.values()),
        change_point_states=state_count, feature_bytes=sum(record["bytes"] for record in files if record["path"].startswith("exploratory/")),
        point_in_time=False, complete_economic_coverage=False, no_lse_requests=True, frozen_outputs_untouched=True)
    atomic_json(output / "report.json", report)
    files.append(dict(path="report.json", sha256=eg.file_sha256(output / "report.json")))
    atomic_json(output / "manifest.json", files)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--curation", type=Path, default=CURATION)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = args.output_dir / ".writer.lock"
    try:
        with lock.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(pid=os.getpid())))
    except FileExistsError:
        raise ValueError("GNN writer lock exists; check the recorded PID") from None
    try:
        report = execute(args)
        print(json.dumps(report, indent=2), flush=True)
        return report
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
