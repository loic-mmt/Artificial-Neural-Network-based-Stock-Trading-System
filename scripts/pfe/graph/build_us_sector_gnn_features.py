"""Lossless classifications, sector sidecars and a partial sourced GNN corpus.

Reads existing one-year PFE features only. No LSE call; no frozen collector edit.
Output under exploratory/ is intentionally a retrospective classification view.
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
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import sys

ROOT = _REPO_ROOT
sys.path.insert(0, str(ROOT / "src"))
from trading_system.classification import CANONICAL_SECTORS, MAPPING_VERSION, canonicalize_frame
from trading_system.data.economic_relations import validate_relations, security_pair_edges, build_typed_snapshot
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import sha256, digest, atomic_parquet, profile, aggregate_profiles
from scripts.pfe.ohlcv.download_us_hourly_pfe import atomic_json
from scripts.pfe.context.build_us_pfe_additional_features import BASE, RAW, START, END, CROSS, cross_snapshot

OUTPUT = ROOT / "data/derived/pfe-us-hourly/sector-relations-20251014-20261014-v2"
SOURCES = ROOT / "configs/data/active/us_economic_relations_v1.json"


def relation_row(source, target, kind, source_id, url, quote, now, **changes):
    identity = digest([source, target, kind, source_id, changes.get("scope")])
    result = dict(relationship_id="relation:" + identity, source_entity_id=source, target_entity_id=target,
        relation_type=kind, source_id=source_id, source_url=url, evidence_quote=quote,
        evidence_excerpt_sha256=digest(quote), available_at=now, verified_at=now,
        published_date=None, economic_from=None, economic_to=None, weight=None,
        weight_basis="unknown", state="existing", point_in_time=False,
        evidence_scope="issuer business represented by current security proxy")
    result.update(changes)
    return result


def relation_bundle(metadata, curation, now, available_tickers):
    import pandas as pd
    nodes, rows = {}, []

    def node(identity, label, kind):
        candidate = dict(entity_id=identity, label=label, node_type=kind, available_at=now,
                         price_available=identity.startswith("stock:") and identity[6:] in available_tickers)
        if identity in nodes and nodes[identity]["node_type"] != kind:
            raise ValueError("Conflicting typed graph identity")
        nodes.setdefault(identity, candidate)
        return identity

    for item in metadata.itertuples():
        security = node("stock:" + item.ticker, item.ticker, "security")
        for kind, prefix, label in (("classified_sector", "sector:", item.sector_canonical),
                                    ("classified_industry", "industry:", item.industry_canonical)):
            if label == "unknown":
                continue
            target = node(prefix + label, label, "sector" if kind.endswith("sector") else "industry")
            quote = f"sector={item.sector_raw}; industry={item.industry_raw}; original_bucket={item.sector_bucket_raw}"
            rows.append(relation_row(security, target, kind, "local-metadata-" + MAPPING_VERSION,
                "local://data/processed/mt5_stocks_us_daily_clean.parquet", quote, now,
                weight_basis="not_applicable_membership"))
    sources = []
    for document in curation["sources"]:
        if sum(len(value.split()) for value in document["excerpts"]) > 25:
            raise ValueError("Keep evidence excerpts bounded to 25 words per source")
        sources.append({k: v for k, v in document.items() if k != "facts"} | dict(
            verified_at=now, verification_method=curation["review_method"],
            excerpt_sha256=digest(document["excerpts"]), hash_scope="selected excerpts, NOT full source document",
            document_sha256=None))
        for fact in document["facts"]:
            origin = fact["source"] if ":" in fact["source"] else "stock:" + fact["source"]
            target = fact["target"] if ":" in fact["target"] else "stock:" + fact["target"]
            if origin not in nodes:
                raise ValueError(f"Unresolved fact subject: {origin}")
            if target not in nodes:
                node(target, fact["target_label"], fact["target_type"])
            changes = {key: fact[key] for key in ("weight", "weight_basis", "scope", "state") if key in fact}
            rows.append(relation_row(origin, target, fact["relation"], document["id"], document["url"],
                document["excerpts"][fact["excerpt"]], now,
                published_date=document.get("published_date"), **changes))
    frame = pd.DataFrame(nodes.values())
    return frame, validate_relations(pd.DataFrame(rows), frame), sources


def grouped_cross(panel, metadata, scope):
    import pandas as pd
    grouping = "sector_canonical" if scope == "sector" else "industry_canonical"
    mapping = metadata.set_index("ticker")[grouping]
    labels = panel.ticker.map(mapping)
    parts = []
    for label, group in panel.groupby(labels, sort=True):
        if label == "unknown":
            continue
        out = cross_snapshot(group, {"returns.log": "anchor1", "returns.log_w20": "anchor20",
            "volatility.atr_relative_w20": "anchor20", "volume.relative_w20": "anchor19"})
        names = {c: c.replace(".universe.", f".{scope}.").replace("cross_section.mask.", f"cross_section.mask.{scope}.")
                 for c in out if c not in ("timestamp", "ticker")}
        parts.append(out.rename(columns=names))
    return pd.concat(parts, ignore_index=True).set_index(["timestamp", "ticker"])


def peer_inputs(panel, metadata, scope):
    import numpy as np
    import pandas as pd
    label = panel.ticker.map(metadata.set_index("ticker")[scope + "_canonical"])
    value = panel["returns.open_close"].where(np.isfinite(panel["returns.open_close"]) & label.ne("unknown"))
    keys = [panel.timestamp, label]
    count = value.groupby(keys).transform("count") - value.notna().astype(int)
    total = value.groupby(keys).transform("sum") - value.fillna(0)
    up = value.gt(0).astype(float).where(value.notna())
    eligible = count.ge(1) & label.ne("unknown")
    return pd.DataFrame({"timestamp": panel.timestamp, "ticker": panel.ticker,
        f"{scope}_peers.intrabar_return": (total / count.where(count > 0)).where(eligible),
        f"{scope}_peers.breadth_up": ((up.groupby(keys).transform("sum") - up.fillna(0)) / count.where(count > 0)).where(eligible),
        f"{scope}_peers.count": count.where(label.ne("unknown"), 0).astype(float)})


def legacy_daily_stage(source, destination, receipts):
    """Regenerate old sector columns only; retain earlier benchmark artifacts."""
    import pandas as pd
    from trading_system.features.expanded import compute_expanded_features, GROUP_COLUMNS
    path = destination / "exploratory/legacy_daily_sector_v2.parquet"
    receipt_path = destination / "legacy_daily_receipt.json"
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text())
        if sha256(path) != saved["sha256"]:
            raise ValueError("Changed regenerated daily sector artifact")
        return saved
    first, last = pd.Timestamp(START).tz_localize(None), pd.Timestamp(END).tz_localize(None)
    chosen = source.loc[source.ticker.isin([r["ticker"] for r in receipts])].copy()
    chosen.date = pd.to_datetime(chosen.date).dt.tz_localize(None)
    prefix = chosen.loc[chosen.date < first].sort_values("date").groupby("ticker").tail(250)
    target = chosen.loc[chosen.date.ge(first) & chosen.date.lt(last)]
    result = compute_expanded_features(pd.concat([prefix, target], ignore_index=True))
    result = result.loc[result.date.ge(first) & result.date.lt(last)]
    keys = ["date", "ticker", "sector_raw", "industry_raw", "sector_bucket_raw", "sector_bucket", "sector_canonical", "industry_canonical", "subsector_canonical"]
    output = result[keys + list(GROUP_COLUMNS["sector"])].copy()
    output["classification.mask.historical_known"] = 0.0
    atomic_parquet(output, path)
    saved = dict(path=path.relative_to(destination).as_posix(), sha256=sha256(path), rows=len(output),
                 columns=list(GROUP_COLUMNS["sector"]), last_date=str(output.date.max()),
                 point_in_time=False, classification_policy="retrospective_current_snapshot")
    atomic_json(receipt_path, saved)
    return saved


def _execute(args):
    import numpy as np
    import pandas as pd
    output = args.output_dir.resolve()
    source_path = ROOT / "data/processed/mt5_stocks_us_daily_clean.parquet"
    inputs = dict(daily=sha256(source_path), curation=sha256(args.sources),
                  base_recipe=sha256(BASE / "recipe.json"), raw_report=sha256(RAW / "report.json"))
    code = [Path(__file__), ROOT / "src/trading_system/classification.py",
            ROOT / "src/trading_system/features/market.py", ROOT / "src/trading_system/features/expanded.py",
            ROOT / "src/trading_system/data/economic_relations.py",
            ROOT / "scripts/pfe/context/build_us_pfe_additional_features.py",
            ROOT / "scripts/pfe/ohlcv/build_us_hourly_pfe_features.py"]
    fixed = dict(schema_version=2, mapping_version=MAPPING_VERSION, start=START, end_exclusive=END,
                 inputs=inputs, sources=sealed_code(code, style="name"),
                 packages={p: importlib.metadata.version(p) for p in ("pandas", "numpy", "pyarrow")})
    recipe_path = output / "recipe.json"
    if recipe_path.exists():
        recipe = json.loads(recipe_path.read_text())
        if not args.resume or any(recipe.get(k) != v for k, v in fixed.items()):
            raise ValueError("Changed sector/GNN recipe; use a new destination")
    elif output.exists() and any(p.name != ".writer.lock" for p in output.iterdir()):
        raise ValueError("Refuse unregistered sector/GNN destination")
    else:
        recipe = fixed | dict(captured_at=datetime.now(timezone.utc).isoformat())
        atomic_json(recipe_path, recipe)
    now, recipe_hash = recipe["captured_at"], digest(recipe)
    source = pd.read_parquet(source_path)
    metadata = canonicalize_frame(source[["ticker", "sector", "industry", "sector_bucket"]].drop_duplicates())
    if metadata.ticker.duplicated().any():
        raise ValueError("Multiple source classifications need dated resolution; do not pick one")
    metadata["available_at"] = now
    metadata["valid_from"] = None
    metadata["valid_to"] = None
    metadata["point_in_time"] = False
    raw = json.loads((RAW / "report.json").read_text())
    items = [r for r in raw["results"] if r["status"] == "downloaded"]
    tickers = {r["ticker"] for r in items}
    metadata["hourly_available"] = metadata.ticker.isin(tickers)
    atomic_parquet(metadata, output / "classifications.parquet")
    atomic_parquet(metadata.loc[metadata.sector_bucket_corrected], output / "classification_changes.parquet")
    curation = json.loads(args.sources.read_text(encoding="utf-8"))
    nodes, edges, sources = relation_bundle(metadata, curation, now, tickers)
    atomic_parquet(nodes, output / "gnn/nodes.parquet")
    atomic_parquet(edges, output / "gnn/relations.parquet")
    atomic_json(output / "gnn/sources.json", sources)
    atomic_json(output / "gnn/coverage_limits.json", curation["omissions"])
    pair_edges = security_pair_edges(edges, nodes, now, policy="retrospective")
    atomic_parquet(pair_edges, output / "gnn/security_pairs_retrospective.parquet")
    proxy = security_pair_edges(edges, nodes, pd.Timestamp(END) - pd.Timedelta("1ns"), policy="publication_proxy", kinds=("documented",))
    atomic_parquet(proxy, output / "gnn/security_pairs_publication_proxy_at_pilot_end.parquet")
    atomic_json(output / "gnn/statistical_features.json", dict(
        source=str(ROOT / "data/derived/pfe-us-hourly/additional-20251014-20261014-v1"),
        reference_ids=["SPY", "QQQ", "XLB", "VOX", "XLE", "XLF", "XLI", "XLK", "XLP", "VNQ", "XLU", "XLV", "XLY"],
        windows=[20, 60], metrics=["beta", "corr", "relative_strength", "sample_count"],
        semantics="statistical exposures, not documented suppliers or economic fractions; reuse existing features"))
    receipt_paths = [output / "receipts" / (item["ticker"] + ".json") for item in items]
    receipts = []
    for path in receipt_paths:
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["recipe_sha256"] != recipe_hash:
                raise ValueError("Changed sector sidecar recipe")
            for label in ("features", "profile"):
                if sha256(output / saved[label]["path"]) != saved[label]["sha256"]:
                    raise ValueError("Changed sector sidecar checksum")
            receipts.append(saved)
    if len(receipts) != len(items):
        print("Sector/GNN: reading selected PFE columns; no OHLCV recalculation", flush=True)
        parts = []
        for item in items:
            receipt = json.loads((BASE / "receipts" / (item["ticker"] + ".json")).read_text())
            if sha256(BASE / receipt["features"]["path"]) != receipt["features"]["sha256"]:
                raise ValueError("Changed registered PFE source")
            frame = pd.read_parquet(BASE / receipt["features"]["path"], columns=["timestamp", "ticker", *CROSS])
            if sha256(RAW / item["path"]) != item["sha256"]:
                raise ValueError("Changed hourly price source")
            clocks = pd.read_parquet(RAW / item["path"], columns=["timestamp"]).timestamp
            anchors = pd.DataFrame(dict(timestamp=clocks, anchor1=clocks.shift(1), anchor19=clocks.shift(19), anchor20=clocks.shift(20)))
            parts.append(frame.merge(anchors, on="timestamp", validate="one_to_one"))
        panel = pd.concat(parts, ignore_index=True)
        cross = {scope: grouped_cross(panel, metadata, scope) for scope in ("sector", "industry")}
        peers = {scope: peer_inputs(panel, metadata, scope).set_index(["timestamp", "ticker"]) for scope in ("sector", "industry")}
        industries = sorted(metadata.loc[metadata.hourly_available, "industry_canonical"].unique())
        known = {r["ticker"] for r in receipts}
        for ticker, group in panel.groupby("ticker", sort=True):
            if ticker in known:
                continue
            index = pd.DatetimeIndex(group.timestamp)
            location = pd.MultiIndex.from_arrays([index, [ticker] * len(index)], names=["timestamp", "ticker"])
            blocks = []
            own = pd.Series(group["returns.open_close"].to_numpy(), index=index)
            for scope in ("sector", "industry"):
                blocks.append(cross[scope].reindex(location).set_axis(index))
                values = peers[scope].reindex(location).set_axis(index).copy()
                reference = values[f"{scope}_peers.intrabar_return"]
                values[f"{scope}_peers.beta_w60"] = own.rolling(60).cov(reference, ddof=0) / reference.rolling(60).var(ddof=0).where(lambda v: v > 0)
                values[f"{scope}_peers.corr_w60"] = own.rolling(60).corr(reference)
                values[f"stock_minus_{scope}.intrabar_return"] = own - reference
                blocks.append(values)
            row = metadata.set_index("ticker").loc[ticker]
            categorical = {"classification.sector." + s: float(row.sector_canonical == s) for s in CANONICAL_SECTORS}
            categorical.update({"classification.industry." + i: float(row.industry_canonical == i) for i in industries})
            for sub in ("banks", "insurance", "telecom"):
                categorical["classification.subsector." + sub] = float(row.subsector_canonical == sub)
            categorical.update({"classification.mask.historical_known": 0., "classification.mask.retrospective": 1.})
            blocks.append(pd.DataFrame(categorical, index=index))
            features = pd.concat(blocks, axis=1).replace([np.inf, -np.inf], np.nan).astype(float)
            feature_path = output / "exploratory/features" / (ticker + ".parquet")
            profile_path = output / "profiles" / (ticker + ".parquet")
            result = features.copy()
            result.insert(0, "structural_bar_close", index + pd.Timedelta("1h"))
            result.insert(0, "ticker", ticker)
            result.insert(0, "timestamp", index)
            atomic_parquet(result, feature_path)
            atomic_parquet(profile(features), profile_path)
            saved = dict(ticker=ticker, rows=len(result), columns=list(features), recipe_sha256=recipe_hash,
                missing_cells=int(features.isna().sum().sum()), classification_policy="retrospective_current_snapshot")
            for label, path in (("features", feature_path), ("profile", profile_path)):
                saved[label] = dict(path=path.relative_to(output).as_posix(), sha256=sha256(path), bytes=path.stat().st_size)
            atomic_json(output / "receipts" / (ticker + ".json"), saved)
            receipts.append(saved)
            print(f"Sector/GNN [{len(receipts)}/{len(items)}] {ticker}: {len(result)} x {len(features.columns)}", flush=True)
    receipts.sort(key=lambda r: r["ticker"])
    inventory = aggregate_profiles(output, receipts)
    atomic_parquet(inventory, output / "feature_inventory.parquet")
    atomic_json(output / "catalog.json", dict(columns=receipts[0]["columns"]))
    legacy = legacy_daily_stage(source, output, receipts)
    strict_before = build_typed_snapshot(edges, nodes, pd.Timestamp(END) - pd.Timedelta("1ns"))
    assert strict_before.edge_index.shape[1] == 0  # no silently backdated current snapshot
    touched = set(edges.loc[~edges.relation_type.str.startswith("classified_"), "source_entity_id"]) | set(edges.loc[~edges.relation_type.str.startswith("classified_"), "target_entity_id"])
    covered = sum("stock:" + ticker in touched for ticker in tickers)
    report = dict(status="complete", recipe_sha256=recipe_hash, captured_at=now,
        classification_tickers=len(metadata), hourly_tickers=len(receipts), rows=sum(r["rows"] for r in receipts),
        corrected_buckets=int(metadata.sector_bucket_corrected.sum()), canonical_sectors=metadata.sector_canonical.nunique(),
        industries=len(set(metadata.industry_canonical)), feature_columns=len(receipts[0]["columns"]),
        feature_parquet_bytes=sum(r["features"]["bytes"] for r in receipts),
        nodes=len(nodes), typed_relations=len(edges), primary_documents=len(sources),
        documented_relations=int((~edges.relation_type.str.startswith("classified_")).sum()),
        hourly_tickers_with_documented_relationship=covered, economic_weights_known=int(edges.weight.notna().sum()),
        security_projected_edges=len(pair_edges), publication_proxy_documented_pairs_at_pilot_end=len(proxy),
        strict_edges_before_snapshot=0, point_in_time=False, no_lse_requests=True, old_artifacts_untouched=True,
        legacy_daily=legacy, source_corpus_complete=False)
    atomic_json(output / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main(argv=None):
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--sources", type=Path, default=SOURCES)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock = args.output_dir / ".writer.lock"
    try:
        stream = lock.open("x", encoding="utf-8")
    except FileExistsError:
        raise ValueError(f"Sector/GNN writer lock exists: {lock}; verify its PID before recovery") from None
    try:
        with stream:
            stream.write(json.dumps(dict(pid=os.getpid())))
        return _execute(args)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
