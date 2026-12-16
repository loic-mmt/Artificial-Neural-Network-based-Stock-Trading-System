"""Read-only numerical audit, then register its separate JSON audit record."""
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

from trading_system.data import economic_facts as ef
from trading_system.data import economic_gnn as eg
from scripts.pfe.ohlcv.download_us_hourly_pfe import atomic_json
from scripts.pfe.graph.build_us_economic_gnn import BASE, OUTPUT


FROZEN = {
    "scripts/run_us_options_pfe.py": "23f1d3d54c1eb0d03d4673019f071e151f1694509972408be14fab4c1f6ab6f1",
    "scripts/build_us_options_pfe_features.py": "2da199b529206c5dd695b560181004a9fdd8b536ae73403af18c055db3643ca6",
    "scripts/download_us_options_pfe.py": "0081644d14e6d77d17eae46093f0266f319cf291d207cb3bb1baa9da896a75af",
    "scripts/build_us_hourly_pfe_features.py": "b2e3031147bdd4c1d9d36dd1d5e5530a8c6fc83bbbcce8d778301a2383b83a9f",
    "scripts/download_us_hourly_pfe.py": "9e8e772e74180c8a7184842f52b1e64c3524a07ceb38a7d7cffa7772d8b02438",
    "scripts/build_us_pfe_additional_features.py": "835c22c351fcb1020a26bddd9e1f4a8e289e398c1b90c36952fc38a7e95ceeb7",
}


def validate(directory, base):
    root, parent = Path(directory).resolve(), Path(base).resolve()
    if (root / ".writer.lock").exists():
        raise ValueError("Do not audit an active writer")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for record in manifest:
        eg.registered_path(root, record["path"])
    facts = pd.read_parquet(eg.registered_path(root, "facts.parquet"))
    measures = pd.read_parquet(eg.registered_path(root, "measurements.parquet"))
    entities = pd.read_parquet(eg.registered_path(root, "entities.parquet"))
    sources = pd.read_parquet(eg.registered_path(root, "sources.parquet"))
    instruments = pd.read_parquet(eg.registered_path(root, "instruments.parquet"))
    ef.validate_bundle(facts, measures, entities, sources)
    keys = ["timestamp", "ticker", "structural_bar_close"]
    panels, count = {}, 0
    for ticker in instruments.loc[instruments.hourly_available, "ticker"]:
        panel = eg.read_features(root, ticker, policy="publication_proxy", allow_non_pit=True)
        original = pd.read_parquet(eg.registered_path(parent, f"exploratory/publication_proxy/{ticker}.parquet"), columns=keys)
        pd.testing.assert_frame_equal(panel[keys], original)
        if not panel[list(eg.FEATURE_COLUMNS)].dtypes.eq(np.dtype("float32")).all():
            raise ValueError("Expected float32 GNN numerical sidecars")
        if np.isinf(panel[list(eg.FEATURE_COLUMNS)].to_numpy()).any():
            raise ValueError("Infinite numerical feature")
        strict = eg.read_features(root, ticker)
        mask = [column for column in eg.FEATURE_COLUMNS if ".mask." in column]
        numeric = [column for column in eg.FEATURE_COLUMNS if column not in mask]
        if not strict[numeric].isna().all().all() or not strict[mask].eq(0).all().all():
            raise ValueError("Strict historical feature leakage")
        panels[ticker] = panel
        count += len(panel)
    points = []
    for ticker in ("AMT", "PLD", "HON", "QCOM", "SYK", "TGT", "ADI", "UNP"):
        panel = panels[ticker]
        for position in (0, len(panel)//2, len(panel)-1):
            row = panel.iloc[position]
            direct = eg.features(facts, measures, instruments.loc[instruments.hourly_available],
                row.structural_bar_close, policy="publication_proxy").set_index("ticker").loc[ticker]
            np.testing.assert_allclose(row[list(eg.FEATURE_COLUMNS)].astype(float),
                direct[list(eg.FEATURE_COLUMNS)].astype(float), equal_nan=True, rtol=1e-6)
            points.append(dict(ticker=ticker, decision_at=row.structural_bar_close.isoformat()))
    left, right = panels["GOOG"], panels["GOOGL"]
    merged = left.merge(right, on="timestamp", suffixes=("_a", "_b"), validate="one_to_one")
    np.testing.assert_allclose(merged[[column + "_a" for column in eg.FEATURE_COLUMNS]],
        merged[[column + "_b" for column in eg.FEATURE_COLUMNS]], equal_nan=True)
    graph = eg.read_graph(root, "2026-10-13T20:00:00Z", policy="publication_proxy", allow_non_pit=True)
    if not np.isfinite(graph.edge_attributes).all() or (graph.edge_index[0] == graph.edge_index[1]).any():
        raise ValueError("Invalid graph tensor attributes or self loops")
    strict_graph = eg.read_graph(root, "2026-10-13T20:00:00Z")
    if strict_graph.edge_index.shape != (2, 0):
        raise ValueError("Strict historical graph leakage")
    preserved = {}
    for name, expected in FROZEN.items():
        actual = sealed_sha256(ROOT / name)
        if actual != expected:
            raise ValueError("Frozen script changed: " + name)
        preserved[name] = actual
    return dict(status="passed", validated_at=datetime.now(timezone.utc).isoformat(),
        sidecars=len(panels), rows=count, feature_columns=len(eg.FEATURE_COLUMNS),
        float32=True, identical_parent_keys=True, finite_or_masked=True,
        strict_history_masked=True, direct_asof_points=len(points), checked_points=points,
        share_class_features_identical=True, graph_edges=graph.edge_index.shape[1],
        graph_relation_vocabulary=len(graph.relation_names),
        strict_history_edges=0, frozen_script_hashes=preserved,
        note="Numerical/provenance validation, not proof of complete or certified PIT economic coverage")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args(argv)
    report = validate(args.output_dir, args.base)
    atomic_json(args.output_dir / "validation.json", report)
    manifest_path = args.output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = [item for item in manifest if item["path"] != "validation.json"]
    path = args.output_dir / "validation.json"
    manifest.append(dict(path="validation.json", sha256=eg.file_sha256(path), bytes=path.stat().st_size))
    atomic_json(manifest_path, manifest)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
