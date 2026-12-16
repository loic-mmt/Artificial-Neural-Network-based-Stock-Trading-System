"""Compare immutable economic GNN versions: provenance, masks and missing values."""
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
import json
from pathlib import Path
import sys

ROOT = _REPO_ROOT
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from trading_system.data import economic_gnn as eg
from scripts.pfe.graph.build_us_economic_gnn import BASE, OUTPUT, CURATION
from scripts.pfe.ohlcv.build_us_hourly_pfe_features import atomic_parquet
from scripts.pfe.ohlcv.download_us_hourly_pfe import atomic_json


def compare_panels(before, after):
    keys = ["timestamp", "ticker", "structural_bar_close"]
    pd.testing.assert_frame_equal(before[keys], after[keys])
    if before[keys].isna().any().any() or before.timestamp.duplicated().any():
        raise ValueError("Missing or duplicate decision-grid keys")
    columns = list(eg.FEATURE_COLUMNS)
    left, right = before[columns], after[columns]
    if np.isinf(left.to_numpy()).any() or np.isinf(right.to_numpy()).any():
        raise ValueError("Infinite economic features")
    missing_left, missing_right = left.isna(), right.isna()
    fields = pd.DataFrame(dict(feature=columns,
        before_nan=missing_left.sum().to_numpy(), after_nan=missing_right.sum().to_numpy(),
        nan_to_value=(missing_left & ~missing_right).sum().to_numpy(),
        value_to_nan=(~missing_left & missing_right).sum().to_numpy()))
    masks = {}
    for label, column in (("observed", "gnn.mask.observed"),
                          ("named_network", "gnn.network.mask.named_network")):
        for panel in (before, after):
            if not panel[column].isin([0., 1.]).all():
                raise ValueError("Observation masks must remain binary")
        masks.update({"before_" + label + "_bars": int(before[column].eq(1).sum()),
                      "after_" + label + "_bars": int(after[column].eq(1).sum()),
                      "gained_" + label + "_bars": int((before[column].eq(0) & after[column].eq(1)).sum()),
                      "lost_" + label + "_bars": int((before[column].eq(1) & after[column].eq(0)).sum())})
    return fields, dict(rows=len(before), before_nan=int(missing_left.to_numpy().sum()),
                        after_nan=int(missing_right.to_numpy().sum()), **masks)


def retained_records(before, after, key):
    """Existing receipts, scope, conservative endings and quantities are immutable."""
    if before[key].duplicated().any() or after[key].duplicated().any():
        raise ValueError("Duplicate evidence identity")
    left, right = before.set_index(key), after.set_index(key)
    pd.testing.assert_frame_equal(left, right.loc[left.index, left.columns], check_dtype=False)


def audit(before, after, curation_path):
    before, after = Path(before).resolve(), Path(after).resolve()
    for directory in (before, after):
        if (directory / ".writer.lock").exists():
            raise ValueError("Do not audit an active writer")
        for record in json.loads((directory / "manifest.json").read_text(encoding="utf-8")):
            eg.registered_path(directory, record["path"])
    frames = {}
    for name, key in (("facts", "fact_id"), ("measurements", "measurement_id"),
                      ("sources", "source_id"), ("entities", "entity_id"), ("instruments", "ticker")):
        old = pd.read_parquet(eg.registered_path(before, name + ".parquet"))
        new = pd.read_parquet(eg.registered_path(after, name + ".parquet"))
        retained_records(old, new, key)
        frames[name] = (old, new)
    queue = "inherited_review_queue.parquet"
    pd.testing.assert_frame_equal(pd.read_parquet(eg.registered_path(before, queue)),
                                  pd.read_parquet(eg.registered_path(after, queue)))
    old_facts, facts = frames["facts"]
    new_facts = facts.loc[~facts.fact_id.isin(old_facts.fact_id)]
    delta = json.loads(Path(curation_path).read_text(encoding="utf-8"))
    if set(new_facts.source_id) != set(delta["sources"]) or len(new_facts) != len(delta["claims"]):
        raise ValueError("New evidence does not match the reviewed delta")
    recipe = json.loads((after / "recipe.json").read_text(encoding="utf-8"))
    config_key = str(logical_path(curation_path))
    if recipe["inputs"].get(config_key) != eg.file_sha256(curation_path):
        raise ValueError("Curation differs from the generated recipe")
    instruments = frames["instruments"][1]
    totals, tickers = [], []
    for item in instruments.loc[instruments.hourly_available].itertuples():
        relative = f"exploratory/publication_proxy/{item.ticker}.parquet"
        left = pd.read_parquet(eg.registered_path(before, relative))
        right = pd.read_parquet(eg.registered_path(after, relative))
        fields, counts = compare_panels(left, right)
        totals.append(fields.set_index("feature"))
        claims = new_facts.loc[new_facts.subject.eq(item.issuer_id) | new_facts.object.eq(item.issuer_id)]
        tickers.append(dict(ticker=item.ticker, issuer_id=item.issuer_id,
            new_claim_count=len(claims), new_source_ids=json.dumps(sorted(set(claims.source_id))),
            first_observed_after=(right.loc[right["gnn.mask.observed"].eq(1), "structural_bar_close"].min()),
            first_named_network_after=(right.loc[right["gnn.network.mask.named_network"].eq(1), "structural_bar_close"].min()),
            historical_classification_verified=False, **counts))
    ticker_table = pd.DataFrame(tickers)
    field_table = sum(totals[1:], totals[0]).reset_index()
    rows = int(ticker_table.rows.sum())
    field_table["before_nan_fraction"] = field_table.before_nan / rows
    field_table["after_nan_fraction"] = field_table.after_nan / rows
    report = dict(status="passed", audited_at=datetime.now(timezone.utc).isoformat(),
        before=str(before), after=str(after), curation_sha256=eg.file_sha256(curation_path),
        inherited_records_identical=True, inherited_queue_identical=True,
        new_sources=len(delta["sources"]), new_claims=len(new_facts), tickers=len(ticker_table), rows=rows,
        before_nan=int(field_table.before_nan.sum()), after_nan=int(field_table.after_nan.sum()),
        nan_to_value=int(field_table.nan_to_value.sum()), value_to_nan=int(field_table.value_to_nan.sum()),
        before_annual_observed=int(ticker_table.before_observed_bars.gt(0).sum()),
        after_annual_observed=int(ticker_table.after_observed_bars.gt(0).sum()),
        before_annual_named_network=int(ticker_table.before_named_network_bars.gt(0).sum()),
        after_annual_named_network=int(ticker_table.after_named_network_bars.gt(0).sum()),
        remaining_all_year_unobserved=ticker_table.loc[ticker_table.after_observed_bars.eq(0), "ticker"].tolist(),
        remaining_all_year_no_named_network=ticker_table.loc[ticker_table.after_named_network_bars.eq(0), "ticker"].tolist(),
        gained_observed_bars=int(ticker_table.gained_observed_bars.sum()),
        lost_observed_bars=int(ticker_table.lost_observed_bars.sum()),
        gained_named_network_bars=int(ticker_table.gained_named_network_bars.sum()),
        lost_named_network_bars=int(ticker_table.lost_named_network_bars.sum()),
        point_in_time=False, complete_economic_coverage=False,
        note="Counts measure documentary replay coverage, not company completeness or economic exposure weights.")
    return ticker_table, field_table, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=BASE)
    parser.add_argument("--after", type=Path, default=OUTPUT)
    parser.add_argument("--curation", type=Path, default=CURATION)
    args = parser.parse_args(argv)
    tickers, fields, report = audit(args.before, args.after, args.curation)
    manifest_path = args.after / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs = (("audit/ticker_research.parquet", tickers), ("audit/feature_missingness.parquet", fields),
               ("audit/research.json", report))
    for relative, content in outputs:
        path = args.after / relative
        if isinstance(content, pd.DataFrame):
            atomic_parquet(content, path)
        else:
            atomic_json(path, content)
        manifest = [record for record in manifest if record["path"] != relative]
        manifest.append(dict(path=relative, sha256=eg.file_sha256(path), bytes=path.stat().st_size))
    atomic_json(manifest_path, manifest)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
