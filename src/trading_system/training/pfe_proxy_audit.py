"""Fixed-budget linear/nonlinear diagnostics on a verified screening cache.

No automatic feature exclusion: a proxy's zero coefficient or a noisy ablation
is not proof of irrelevance to a temporal/relational network.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet

from trading_system.training.pfe_screening import read_json, sha256, split_masks, write_json


def standardize(train, val, clip=12.):
    """TRAIN-only mean/std; bounded z-scores for proxies, source data unchanged.

    Near-constant training diagnostics can move by >1e17 standard deviations in
    validation. Extrapolating a linear model there is not an importance measure.
    The fixed clipping limit applies identically to TRAIN/validation; it is not
    fitted to validation and is not imposed on future GRU/GNN architectures.
    """
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be finite and positive")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(train, axis=0, dtype=np.float64)
        scale = np.nanstd(train, axis=0, dtype=np.float64)
    mean = np.where(np.isfinite(mean), mean, 0.)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.)
    def transform(values):
        result = (np.asarray(values, dtype=float) - mean) / scale
        return np.clip(np.where(np.isfinite(result), result, 0.), -clip, clip).astype(np.float32)
    return transform(train), transform(val), mean, scale


def scores(y, prediction, baseline):
    mse = float(np.square(y - prediction).mean())
    baseline_mse = float(np.square(y - baseline).mean())
    variance = float(np.square(y - y.mean()).mean())
    return {"mse": mse, "r2": 1 - mse / variance if variance else None,
            "skill_vs_train_mean": 1 - mse / baseline_mse if baseline_mse else None}


def group_ablations(model, x, y, groups, y_mean, y_scale):
    """Diagnostic neutralization to TRAIN means, NOT causal importance."""
    pred = model.predict(x) * y_scale + y_mean
    mse = float(np.square(y - pred).mean())
    work = x.copy()
    rows = []
    for name, indices in sorted(groups.items()):
        work[:, indices] = 0.
        neutral = model.predict(work) * y_scale + y_mean
        difference = float(np.square(y - neutral).mean()) - mse
        rows.append({"group": name, "columns": len(indices), "neutralized_minus_original_mse": difference})
        work[:, indices] = x[:, indices]
    return rows


def audit(directory):
    directory = Path(directory).resolve()
    complete = read_json(directory / "complete.json")
    for name, checksum in complete["outputs"].items():
        if sha256(directory / name) != checksum:
            raise ValueError("Changed screening input: " + name)
    signature = {"source_complete_sha256": sha256(directory / "complete.json"),
                 "code_sha256": sha256(__file__), "sklearn": sklearn.__version__,
                 "numpy": np.__version__, "pandas": pd.__version__, "normalized_clip": 12.}
    output = directory / "proxy-audit-robust-v2"
    if (output / "complete.json").exists():
        saved = read_json(output / "complete.json")
        if saved["signature"] != signature:
            raise ValueError("Changed proxy recipe; use a new screening destination")
        for name, checksum in saved["outputs"].items():
            if sha256(output / name) != checksum:
                raise ValueError("Changed proxy output")
        print("Proxy audit reused; no refitting", flush=True)
        return read_json(output / "report.json")
    output.mkdir(exist_ok=True)
    values = np.load(directory / "values.npy", mmap_mode="r")
    keys = pd.read_parquet(directory / "sample_keys.parquet")
    columns = read_json(directory / "columns.json")["candidates"]
    lookup = {r["name"]: i for i, r in enumerate(columns)}
    y = keys.target.to_numpy(float)
    reports, coefficients, ablations = [], [], []
    started = time.perf_counter()
    for fold in read_json(directory / "cache-ready.json")["folds"]:
        selected = read_json(directory / f"fold-{fold['fold']}.json")["selected_columns"]
        positions = [lookup[name] for name in selected]
        train, val = split_masks(keys, fold)
        tx, vx, _, _ = standardize(values[np.ix_(train, positions)], values[np.ix_(val, positions)])
        ty, vy = y[train], y[val]
        y_mean, y_scale = float(ty.mean()), float(ty.std())
        if y_scale <= 0:
            raise ValueError("Constant training target")
        ty = (ty - y_mean) / y_scale
        groups = {}
        for j, pos in enumerate(positions):
            record = columns[pos]
            groups.setdefault(record["block"] + "/" + record["family"], []).append(j)
        models = {
            "elastic_net": ElasticNet(alpha=.01, l1_ratio=.5, max_iter=100, tol=.005, selection="cyclic"),
            "shallow_boosting": HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=7,
                 max_depth=3, max_bins=32, l2_regularization=1., early_stopping=False, random_state=1),
        }
        for name, model in models.items():
            print(f"Proxy fold={fold['fold']} model={name} features={len(selected)}", flush=True)
            began = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(tx, ty)
            pred = model.predict(vx) * y_scale + y_mean
            result = {"fold": fold["fold"], "model": name, "columns": len(selected),
                      "train_rows": len(tx), "validation_rows": len(vx),
                      "fit_seconds": time.perf_counter() - began,
                      "convergence_warning": any(isinstance(w.message, ConvergenceWarning) for w in caught),
                      **scores(vy, pred, y_mean)}
            reports.append(result)
            print(result, flush=True)
            if name == "elastic_net":
                coefficients.extend({"fold": fold["fold"], "name": n, "standardized_coefficient": float(c)}
                                    for n, c in zip(selected, model.coef_))
            ablations.extend({"fold": fold["fold"], "model": name, **r}
                             for r in group_ablations(model, vx, vy, groups, y_mean, y_scale))
        del tx, vx
    pd.DataFrame(coefficients).to_csv(output / "linear_coefficients.csv", index=False)
    pd.DataFrame(ablations).to_csv(output / "group_neutralizations.csv", index=False)
    report = {"signature": signature, "models": reports, "fits": len(reports),
              "elapsed_seconds": time.perf_counter() - started, "non_pit_exploratory": True,
              "fit_scope": "inner_train_only; scores and diagnostics on inner validation",
              "neural_training": False, "automatic_supervised_exclusion": False,
              "limitations": ["Fixed-budget proxies, not optimized estimates of the best achievable R2.",
                 "No independent-row significance claims on overlapping financial targets.",
                 "Group neutralization is an out-of-distribution stress test, not causal importance.",
                 "Missing values are mean-imputed only for proxy fitting. Source NaNs and protected masks are unchanged.",
                 "Proxy z-scores are clipped to +/-12, fixed before validation, to bound extrapolation of nearly constant TRAIN features.",
                 "A coefficient equal to zero does not establish irrelevance to GRU/GNN interactions."]}
    write_json(output / "report.json", report)
    write_json(output / "complete.json", {"signature": signature, "outputs": {n: sha256(output / n) for n in
               ("report.json", "linear_coefficients.csv", "group_neutralizations.csv")}})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screening-dir", default="artifacts/feature-selection/pfe-hourly-h5-v2")
    return audit(parser.parse_args(argv).screening_dir)
