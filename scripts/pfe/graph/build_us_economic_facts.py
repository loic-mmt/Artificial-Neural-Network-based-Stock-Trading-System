"""Import research evidence without changing frozen OHLCV/options/sector outputs."""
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
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = _REPO_ROOT
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from trading_system.data import economic_facts as ef
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import digest, atomic_parquet
from scripts.pfe.ohlcv.download_us_hourly_pfe import atomic_json

BASE = ROOT / "data/derived/pfe-us-hourly/sector-relations-20251014-20261014-v2"
OUTPUT = ROOT / "data/derived/pfe-us-hourly/economic-facts-20251014-20261014-v3"
REPORT = ROOT / "docs/deep-research-report.md"
CURATION = ROOT / "configs/data/active/us_economic_facts_v1.json"
START, END = "2025-10-14T00:00:00Z", "2026-10-14T00:00:00Z"


def sha256(path):
    fingerprint = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            fingerprint.update(block)
    return fingerprint.hexdigest()


def issuer_id(ticker):
    # Explicit economic issuer proxies, NOT a historical security master.
    return "issuer:" + ({"GOOG": "alphabet", "GOOGL": "alphabet", "BRK-A": "BRK-B"}.get(ticker, ticker))


def build_bundle(base, candidates, curation, now):
    """Canonical issuer nodes + reviewed facts + dimensioned measurement table."""
    metadata = pd.read_parquet(base / "classifications.parquet")
    old_nodes = pd.read_parquet(base / "gnn/nodes.parquet")
    old_edges = pd.read_parquet(base / "gnn/relations.parquet")
    old_sources = json.loads((base / "gnn/sources.json").read_text(encoding="utf-8"))
    entities, facts, measures, sources, reviewed_lines = {}, {}, [], {}, {}
    instruments = pd.DataFrame(dict(ticker=metadata.ticker, issuer_id=metadata.ticker.map(issuer_id), hourly_available=metadata.hourly_available))
    tradable = set(instruments.loc[instruments.hourly_available, "issuer_id"])
    tradable_tickers = set(instruments.loc[instruments.hourly_available, "ticker"])
    legacy_labels = old_nodes.set_index("entity_id").label.to_dict()

    def entity(name):
        if name in set(metadata.ticker):
            identity = issuer_id(name)
            kind = "issuer"
        elif name == "alphabet":
            identity, kind = "issuer:alphabet", "issuer"
        elif ":" in name:
            identity = name
            kind = {"stock": "instrument", "sector": "sector", "industry": "industry", "material": "material",
                    "country": "country", "group": "aggregate_group", "anonymous": "anonymous_counterparty",
                    "context": "context", "program": "program", "product": "product", "external": "company"}.get(name.split(":")[0])
            if kind is None:
                raise ValueError("Unknown economic entity namespace: " + name)
        else:
            if name.isupper():
                raise ValueError("Unknown ticker must not become an implicit external alias: " + name)
            identity, kind = "external:" + name, "company"
        if identity not in entities:
            entities[identity] = dict(entity_id=identity, label=legacy_labels.get(name, name), node_type=kind, available_at=now,
                hourly_available=identity in tradable or (identity.startswith("stock:") and identity[6:] in tradable_tickers), identity_policy="current_explicit_proxy_not_historical_master")
        return identity

    def old_entity(name):
        if name.startswith("stock:"):
            return entity(name[6:])
        return entity(name)

    for row in instruments.itertuples():
        entity(row.ticker)
        entity("stock:" + row.ticker)
    for item in old_sources:
        identity = "legacy:" + item["id"]
        sources[identity] = dict(source_id=identity, url=item["url"], published_date=item.get("published_date"),
            verified_at=now, evidence_quote=" | ".join(item["excerpts"]),
            locator=item.get("locator", "legacy reviewed excerpts"), date_evidence_url=item["url"],
            hash_scope="selected evidence excerpts, NOT full source document")
    local = "local:classifications-and-instrument-proxies"
    sources[local] = dict(source_id=local, url="local://sector-relations-v2/classifications.parquet",
        published_date=None, verified_at=now, evidence_quote="Undated local metadata snapshot",
        locator="classifications.parquet and explicit GOOG/GOOGL, BRK-A/BRK-B proxy map",
        date_evidence_url=None, hash_scope="local input file fingerprint in recipe")

    def put(subject, predicate, target, source_id, scope, *, line=None, period=None, observed=None,
            begin=None, end=None, state="existing", topology=True, quantities=(), series=None, supersedes=None):
        document = sources[source_id]
        key = ef.stable_id("fact:", [subject, predicate, target, source_id, scope, period, state])
        fact = dict(fact_id=key, series_id=series or key, subject=subject, predicate=predicate, object=target,
            scope=scope, source_id=source_id, evidence_summary=scope, report_line=line,
            observation_period=period, observation_end=observed, economic_from=begin, economic_to=end,
            state=state, published_date=document["published_date"], available_at=now, verified_at=now,
            review_status="verified", point_in_time=False, topology_eligible=bool(topology), supersedes=supersedes)
        if key not in facts:
            facts[key] = fact
            measures.extend(ef.measurement(key, *quantity) for quantity in quantities)
        return key

    for row in instruments.itertuples():
        put(entity("stock:" + row.ticker), "instrument_of", entity(row.ticker), local,
            "current instrument proxy; unavailable as a certified historical mapping")
    # Deduplicate classes of the same economic issuer; do not count GOOG/GOOGL
    # as two independent Google contracts, or BRK-A/B as two companies.
    old_seen = set()
    for row in old_edges.itertuples():
        subject, target = old_entity(row.source_entity_id), old_entity(row.target_entity_id)
        source_id = local if row.relation_type.startswith("classified_") else "legacy:" + row.source_id
        identity = (subject, row.relation_type, target, source_id)
        if identity in old_seen:
            continue
        old_seen.add(identity)
        quantities = []
        if pd.notna(row.weight):
            quantities.append(["ownership_share" if row.weight_basis == "ownership_fraction" else "legacy_fraction",
                               "eq", float(row.weight), "fraction", row.weight_basis])
        put(subject, row.relation_type, target, source_id, "legacy v2 evidence; " + row.evidence_quote,
            state=row.state, quantities=quantities)

    available_lines = set(candidates.report_line)
    for source_id, item in curation["sources"].items():
        if len(item["quote"].split()) > 25:
            raise ValueError("Bound evidence excerpts to 25 words per primary source")
        date_evidence = item.get("date_evidence")
        if not date_evidence and "sec.gov/Archives/edgar/data/" in item["url"]:
            parent = item["url"].rsplit("/", 1)[0]
            accession = parent.rsplit("/", 1)[1]
            date_evidence = parent + "/" + accession[:10] + "-" + accession[10:12] + "-" + accession[12:] + "-index-headers.html"
        sources[source_id] = dict(source_id=source_id, url=item["url"], published_date=item.get("published_date"),
            verified_at=now, evidence_quote=item["quote"], locator=item["locator"],
            date_evidence_url=date_evidence or item["url"], hash_scope="selected evidence excerpt, NOT full source document")

    for claim in curation["claims"]:
        line, source_id = claim["line"], claim["doc"]
        if line not in available_lines:
            raise ValueError(f"Curated report line no longer resolves: {line}")
        origins = claim.get("subjects", [claim.get("subject")])
        targets = claim.get("objects", [claim.get("object")])
        quantities = claim.get("quantities", [])
        if (len(origins) > 1 or len(targets) > 1) and quantities:
            raise ValueError("Group economic weights must not be broadcast to counterparties")
        document = curation["sources"][source_id]
        for origin in origins:
            for target in targets:
                put(entity(origin), claim["predicate"], entity(target), source_id, claim["scope"],
                    line=line, period=claim.get("period"), observed=claim.get("observed", document.get("period_end")),
                    begin=claim.get("economic_from"), end=claim.get("economic_to"),
                    state=claim.get("state", "existing"), topology=claim.get("topology", True), quantities=quantities)
        entry = reviewed_lines.setdefault(line, dict(source_ids=set(), notes=[], partial=False))
        entry["source_ids"].add(source_id)
        entry["partial"] |= claim.get("partial", False)
        if claim.get("correction"):
            entry["notes"].append(claim["correction"])

    fact_frame = pd.DataFrame(facts.values(), columns=ef.FACT_COLUMNS)
    measure_frame = pd.DataFrame(measures, columns=ef.MEASURE_COLUMNS)
    for column in ("value", "estimate", "lower_bound", "upper_bound"):
        measure_frame[column] = pd.to_numeric(measure_frame[column]).astype(float)
    entity_frame = pd.DataFrame(entities.values())
    source_frame = pd.DataFrame(sources.values())
    source_frame["evidence_excerpt_sha256"] = source_frame.evidence_quote.map(lambda x: ef.stable_id("", x))
    ef.validate_bundle(fact_frame, measure_frame, entity_frame, source_frame)
    staged = candidates.copy()
    for index, row in staged.iterrows():
        if row.report_line in reviewed_lines:
            info = reviewed_lines[row.report_line]
            staged.loc[index, "review_status"] = "partially_verified" if info["partial"] else "verified"
            staged.loc[index, "source_url"] = json.dumps([sources[s]["url"] for s in sorted(info["source_ids"])])
            staged.loc[index, "review_notes"] = " | ".join(info["notes"])
    return fact_frame, measure_frame, entity_frame, source_frame, instruments, staged


def inventory(facts, staged, instruments, metadata, decision):
    business = facts.loc[~facts.predicate.isin(("classified_sector", "classified_industry", "instrument_of"))]
    touched = set(business.subject) | set(business.object)
    proxy = ef.issuer_features(facts, pd.DataFrame(columns=ef.MEASURE_COLUMNS), instruments, decision, policy="publication_proxy")
    observed = proxy.set_index("ticker")["gnn.mask.observed"]
    result = instruments.loc[instruments.hourly_available].copy()
    result["sector_canonical"] = result.ticker.map(metadata.set_index("ticker").sector_canonical)
    result["verified_business_fact"] = result.issuer_id.isin(touched)
    result["pilot_end_proxy_observed"] = result.ticker.map(observed).eq(1)
    result["historical_classification_verified"] = False
    result["complete_economic_coverage"] = False
    report_covered = set()
    for row in staged.loc[staged.table_kind.eq("coverage")].itertuples():
        cells = list(json.loads(row.raw_cells_json).values())
        report_covered.update(t.strip() for t in cells[1].split(",") if t.strip() != "—")
    result["report_declared_covered"] = result.ticker.isin(report_covered)
    return result.sort_values(["sector_canonical", "ticker"]).reset_index(drop=True)


def feature_panel(facts, measures, instruments, clocks):
    """Compute evidence states only at change points, not per ticker/bar."""
    boundaries = {pd.Timestamp(START)}
    for date in facts.published_date.dropna().unique():
        available = pd.Timestamp(date).tz_localize("America/New_York") + pd.DateOffset(days=1)
        boundaries.update((available.tz_convert("UTC"), available.tz_convert("UTC") + pd.Timedelta(days=550, nanoseconds=1)))
    for field in ("economic_from", "economic_to"):
        boundaries.update(pd.to_datetime(facts[field].dropna(), utc=True))
    ordered = sorted(t for t in boundaries if pd.Timestamp(START) <= t <= pd.Timestamp(END))
    snapshots = []
    for boundary in ordered:
        snapshot = ef.issuer_features(facts, measures, instruments.loc[instruments.hourly_available], boundary, policy="publication_proxy")
        snapshot["known_from"] = boundary
        snapshots.append(snapshot)
    states = pd.concat(snapshots, ignore_index=True)
    outputs = {}
    for ticker, times in clocks.items():
        right = states.loc[states.ticker.eq(ticker)].sort_values("known_from")
        target = pd.DataFrame(dict(timestamp=times))
        target["structural_bar_close"] = target.timestamp + pd.Timedelta("1h")
        target["ticker"] = ticker
        result = pd.merge_asof(target.sort_values("structural_bar_close"), right[["known_from", *ef.FEATURE_COLUMNS]],
            left_on="structural_bar_close", right_on="known_from", direction="backward", allow_exact_matches=True)
        # Age increases inside a stable evidence state; recompute that column
        # from the snapshot's age rather than freezing it between events.
        elapsed = (result.structural_bar_close - result.known_from).dt.total_seconds() / 86400
        result["gnn.evidence.age_days"] += elapsed
        outputs[ticker] = result.drop(columns="known_from")
    return outputs, len(ordered)


def execute(args):
    output = args.output_dir.resolve()
    curation = json.loads(args.curation.read_text(encoding="utf-8"))
    if sha256(args.report) != curation["report_sha256"]:
        raise ValueError("Research report changed; review line anchors in a new curation version")
    code = [Path(__file__), ROOT / "src/trading_system/data/economic_facts.py"]
    inputs = [args.report, args.curation, BASE / "recipe.json", BASE / "classifications.parquet",
              BASE / "gnn/relations.parquet", BASE / "gnn/nodes.parquet", BASE / "gnn/sources.json",
              *sorted((BASE / "receipts").glob("*.json"))]
    fixed = dict(schema_version=3, inputs=sealed_inputs(inputs, style="relative_if_local", root=ROOT),
                 code=sealed_code(code, style="relative"),
                 packages={p: importlib.metadata.version(p) for p in ("pandas", "numpy", "pyarrow")},
                 start=START, end_exclusive=END, max_source_age_days=550)
    recipe_path = output / "recipe.json"
    if recipe_path.exists():
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        if not args.resume or any(recipe.get(k) != v for k, v in fixed.items()):
            raise ValueError("Changed economic-facts recipe; use a new destination")
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            for item in json.loads(manifest_path.read_text()):
                if sha256(output / item["path"]) != item["sha256"]:
                    raise ValueError("Economic-facts resume checksum mismatch: " + item["path"])
            return json.loads((output / "report.json").read_text())
    elif any(p.name != ".writer.lock" for p in output.iterdir()):
        raise ValueError("Refuse unregistered economic-facts destination")
    else:
        recipe = fixed | dict(captured_at=datetime.now(timezone.utc).isoformat())
        atomic_json(recipe_path, recipe)
    candidates = ef.parse_research_report(args.report.read_text(encoding="utf-8"))
    bundle = build_bundle(BASE, candidates, curation, recipe["captured_at"])
    facts, measures, entities, sources, instruments, staged = bundle
    metadata = pd.read_parquet(BASE / "classifications.parquet")
    files = []

    def save(frame, name):
        path = output / name
        atomic_parquet(frame, path)
        files.append(dict(path=name, sha256=sha256(path), bytes=path.stat().st_size))

    for name, frame in (("facts", facts), ("measurements", measures), ("entities", entities),
                        ("sources", sources), ("instruments", instruments), ("report_candidates", staged)):
        save(frame, name + ".parquet")
    save(staged.loc[staged.table_kind.isin(("fact", "identity", "event")) & staged.review_status.ne("verified")], "review_queue.parquet")
    coverage = inventory(facts, staged, instruments, metadata, pd.Timestamp(END) - pd.Timedelta("1ns"))
    save(coverage, "ticker_coverage.parquet")
    for policy in ef.POLICIES:
        for label, decision in (("pilot_start", START), ("pilot_end", pd.Timestamp(END) - pd.Timedelta("1ns"))):
            snapshot = ef.facts_asof(facts, decision, policy=policy)
            save(snapshot.loc[snapshot.topology_eligible], f"graphs/{policy}_{label}.parquet")
    clocks = {}
    for row in instruments.loc[instruments.hourly_available].itertuples():
        receipt = json.loads((BASE / "receipts" / (row.ticker + ".json")).read_text())
        source = BASE / receipt["features"]["path"]
        if sha256(source) != receipt["features"]["sha256"]:
            raise ValueError("Changed registered sector-v2 decision grid")
        # Only the immutable three-key projection is read; numerical PFE features
        # and their 4.5 GiB source content are not recalculated.
        frame = pd.read_parquet(source, columns=["timestamp", "ticker", "structural_bar_close"])
        if frame.ticker.ne(row.ticker).any() or frame.timestamp.duplicated().any() or not frame.structural_bar_close.eq(frame.timestamp + pd.Timedelta("1h")).all():
            raise ValueError("Changed PFE decision grid")
        clocks[row.ticker] = frame.timestamp
    print("Economic facts: build as-of states once; broadcast onto existing hourly keys", flush=True)
    panels, state_count = feature_panel(facts, measures, instruments, clocks)
    for ticker, frame in panels.items():
        save(frame, f"exploratory/publication_proxy/{ticker}.parquet")
    missing = dict(
        tickers_without_verified_business_fact=coverage.loc[~coverage.verified_business_fact, "ticker"].tolist(),
        tickers_without_pilot_end_proxy_observation=coverage.loc[~coverage.pilot_end_proxy_observed, "ticker"].tolist(),
        tickers_missing_historical_classification=coverage.ticker.tolist(),
        priorities=["Historical dated sector/industry changes", "Legal issuer/security identity histories",
            "Named clients/suppliers outside technology, especially utilities and finance",
            "Complete publication timestamps and primary evidence URLs for pending report lines",
            "FY2025/FY2026 updates and terminations, not perpetual forward-fill of FY2024",
            "Economic weights with denominator, units, bounds and anonymous/group identity retained"],
        note="Any documented fact is not complete coverage; candidates are not verified facts; source publications are not historical receipts")
    atomic_json(output / "remaining_work.json", missing)
    files.append(dict(path="remaining_work.json", sha256=sha256(output / "remaining_work.json")))
    counts = staged.loc[staged.table_kind.isin(("fact", "identity", "event"))].review_status.value_counts().to_dict()
    report = dict(status="complete", recipe_sha256=digest(recipe), captured_at=recipe["captured_at"],
        candidate_fact_rows=int(staged.table_kind.eq("fact").sum()), candidate_identity_rows=int(staged.table_kind.eq("identity").sum()),
        candidate_event_rows=int(staged.table_kind.eq("event").sum()), review_status=counts,
        verified_facts=len(facts), curated_primary_documents=len(curation["sources"]),
        measurements=len(measures), entities=len(entities), hourly_tickers=len(coverage),
        tickers_with_any_verified_business_fact=int(coverage.verified_business_fact.sum()),
        tickers_with_pilot_end_proxy_observation=int(coverage.pilot_end_proxy_observed.sum()),
        feature_columns=len(ef.FEATURE_COLUMNS), feature_rows=sum(len(x) for x in panels.values()),
        state_computations=state_count, feature_parquet_bytes=sum(x.get("bytes", 0) for x in files if x["path"].startswith("exploratory/")),
        historical_classification_tickers=0, point_in_time=False, historical_receipts_reconstructed=False,
        complete_economic_coverage=False, original_artifacts_untouched=True, no_lse_requests=True)
    atomic_json(output / "report.json", report)
    files.append(dict(path="report.json", sha256=sha256(output / "report.json")))
    atomic_json(output / "manifest.json", files)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT)
    parser.add_argument("--curation", type=Path, default=CURATION)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = args.output_dir / ".writer.lock"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError:
        raise ValueError("Economic-facts writer lock exists; verify its PID before recovery") from None
    try:
        with stream:
            stream.write(json.dumps(dict(pid=os.getpid())))
        result = execute(args)
        print(json.dumps(result, indent=2), flush=True)
        return result
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
