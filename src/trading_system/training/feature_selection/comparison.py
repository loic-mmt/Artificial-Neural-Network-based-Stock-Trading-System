"""Resumable budget comparison over the existing immutable screening cache."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import platform
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

from trading_system.artifacts.multimodal_study import atomic_write_json, atomic_write_text, stable_digest
from trading_system.experiments.multimodal_study import _peak_memory_usage
from trading_system.training import pfe_proxy_audit, pfe_screening
from trading_system.training.pfe_proxy_audit import scores, standardize
from trading_system.training.pfe_screening import read_json, sha256, split_masks
from .artifacts import artifact_path, load_screening, output_lock, verify_manifest
from .budgets import nested_order, recommend
from .ranking import cross_family_filter, temporal_ranking

MODELS = ("elastic_net", "shallow_boosting")


@dataclass(frozen=True)
class BudgetConfig:
    budgets: tuple[int, ...] = (256, 512, 1024)
    correlation: float = .98
    correlation_rows: int = 4096
    min_overlap: int = 128
    ranking_periods: int = 3
    min_observed: int = 30
    selection_tolerance: float = .002
    clip: float = 12.
    threads: int = 2

    def __post_init__(self):
        if (not self.budgets or tuple(sorted(set(self.budgets))) != self.budgets
                or any(isinstance(k, bool) or not isinstance(k, int) or k < 1 for k in self.budgets)):
            raise ValueError("Budgets must be distinct increasing positive integers")
        if (not 0 < self.correlation <= 1 or not np.isfinite(self.selection_tolerance)
                or self.selection_tolerance < 0 or not np.isfinite(self.clip) or self.clip <= 0):
            raise ValueError("Invalid correlation/tolerance/normalization")
        for name, lower in (("min_overlap", 4), ("ranking_periods", 2), ("min_observed", 3), ("threads", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < lower:
                raise ValueError("Invalid integer budget: " + name)
        if (isinstance(self.correlation_rows, bool) or not isinstance(self.correlation_rows, int)
                or self.correlation_rows < self.min_overlap):
            raise ValueError("Correlation sample smaller than minimum overlap")


def _fingerprint(cache, config):
    files = sorted(Path(__file__).parent.glob("*.py")) + [Path(pfe_proxy_audit.__file__), Path(pfe_screening.__file__)]
    return {"version": 1, "screening_complete_sha256": cache.fingerprint,
            "configuration": json.loads(json.dumps(asdict(config))),
            "code": {str(p.name if p.parent == Path(__file__).parent else p.stem + "-legacy.py"): sha256(p) for p in files},
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
            "budget_scope": "node_plus_global_context; masks and edges excluded",
            "fit_scope": "inner_train_only", "non_pit_exploratory": True}


def _checkpoint(root, name, payload):
    path = artifact_path(root, name)
    atomic_write_json(path, payload)
    atomic_write_json(path.with_suffix(".receipt.json"), {"sha256": sha256(path)})


def _read_checkpoint(root, name):
    path = artifact_path(root, name)
    receipt = path.with_suffix(".receipt.json")
    if receipt.exists():
        if not path.exists() or sha256(path) != read_json(receipt)["sha256"]:
            raise ValueError("Changed partial result: " + name)
        return read_json(path)
    return None


def _selection(cache, fold, budget, names, records, config):
    blocks = {records[name]["block"] for name in names}
    masks = [r for r in cache.masks if r["block"] in blocks]
    return {**fold, "budget": budget, "fit_scope": "inner_train_only", "non_pit_exploratory": True,
            "screening_complete_sha256": cache.fingerprint, "budget_scope": "node_plus_global_context",
            "target_horizon": 5, "selected_columns": names,
            "node_columns": [name for name in names if not records[name]["global_block"]],
            "market_columns": [name for name in names if records[name]["global_block"]],
            "protected_masks": masks, "masks_are_model_inputs": False,
            "normalization_for_proxy_only": {"fit_scope": "inner_train_only", "z_clip": config.clip},
            "warning": "Heuristic budget selection, not proof of intrinsic usefulness or certified historical PIT."}


def prepare_fold(cache, output, fold, config, recipe_hash):
    number = fold["fold"]
    prefix = f"fold-{number}"
    marker_name = prefix + "/selections-complete.json"
    marker = _read_checkpoint(output, marker_name)
    if marker is not None:
        if marker["recipe_sha256"] != recipe_hash:
            raise ValueError("Changed selection recipe")
        verify_manifest(output, marker["outputs"])
        return marker
    lookup = {r["name"]: i for i, r in enumerate(cache.columns)}
    prior = cache.prior_selections[number]
    positions = [lookup[name] for name in prior]
    records = [cache.columns[j] for j in positions]
    train, _ = split_masks(cache.keys, fold)
    if train.sum() < config.min_observed * config.ranking_periods:
        raise ValueError("Too few purged training rows for ranking")
    tx = np.asarray(cache.values[np.ix_(train, positions)])
    keys = cache.keys.loc[train].reset_index(drop=True)
    print(f"Select fold={number}: {len(records)} prior candidates; TRAIN rows={len(keys)}", flush=True)
    with threadpool_limits(limits=config.threads):
        ranked = temporal_ranking(tx, keys, records, periods=config.ranking_periods, min_observed=config.min_observed)
        ranked = cross_family_filter(tx, ranked, threshold=config.correlation,
                   max_rows=config.correlation_rows, min_overlap=config.min_overlap)
    order = nested_order(ranked)
    del tx
    feasible = [budget for budget in config.budgets if budget <= len(order)]
    if not feasible:
        raise ValueError("No requested budget is feasible; refusing to pad with redundant/empty columns")
    folder = output / prefix
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    indexed = ranked.set_index("name", drop=False)
    record_lookup = {r["name"]: r for r in cache.columns}
    for budget in config.budgets:
        ranked[f"selected_{budget}"] = ranked.name.isin(order[:budget]) if budget in feasible else False
    atomic_write_text(folder / "ranking.csv", ranked.to_csv(index=False))
    files.append(prefix + "/ranking.csv")
    counts = {}
    for budget in feasible:
        names = order[:budget]
        payload = _selection(cache, fold, budget, names, record_lookup, config)
        atomic_write_json(folder / f"selection-{budget}.json", payload)
        chosen = indexed.loc[names].copy()
        chosen.insert(0, "selection_order", np.arange(1, len(chosen) + 1))
        atomic_write_text(folder / f"selection-{budget}.csv", chosen.to_csv(index=False))
        files += [f"{prefix}/selection-{budget}.json", f"{prefix}/selection-{budget}.csv"]
        counts[str(budget)] = {"node": len(payload["node_columns"]), "market": len(payload["market_columns"]),
                               "protected_masks": len(payload["protected_masks"])}
    result = {"fold": number, "recipe_sha256": recipe_hash, "prior_candidates": len(prior),
              "after_cross_family": len(order), "removed_cross_family": len(prior) - len(order),
              "feasible_budgets": feasible, "infeasible_budgets": sorted(set(config.budgets) - set(feasible)),
              "counts": counts, "outputs": {name: sha256(output / name) for name in files}}
    _checkpoint(output, marker_name, result)
    print(f"fold={number}: cross-family retained={len(order)}, budgets={feasible}", flush=True)
    return result


def _model(name):
    if name == "elastic_net":
        return ElasticNet(alpha=.01, l1_ratio=.5, max_iter=100, tol=.005, selection="cyclic")
    if name == "shallow_boosting":
        return HistGradientBoostingRegressor(max_iter=40, max_leaf_nodes=7, max_depth=3,
                     max_bins=32, l2_regularization=1., early_stopping=False, random_state=1)
    raise ValueError("Unknown fixed-budget proxy")


def evaluate_budget(cache, output, fold, budget, config, recipe_hash):
    number = fold["fold"]
    selection_file = f"fold-{number}/selection-{budget}.json"
    selection = read_json(output / selection_file)
    signature = {"recipe_sha256": recipe_hash, "selection_sha256": sha256(output / selection_file)}
    pending = []
    results = []
    for name in MODELS:
        filename = f"fold-{number}/fit-{budget}-{name}.json"
        saved = _read_checkpoint(output, filename)
        if saved is not None:
            if saved["signature"] != signature:
                raise ValueError("Changed fit signature")
            results.append(saved)
        else:
            pending.append((name, filename))
    if not pending:
        return results
    lookup = {r["name"]: i for i, r in enumerate(cache.columns)}
    positions = [lookup[n] for n in selection["selected_columns"]]
    train, val = split_masks(cache.keys, fold)
    if train.sum() < 100 or val.sum() < 100:
        raise ValueError("Too few purged proxy TRAIN/validation rows")
    y = cache.keys.target.to_numpy(float)
    tx, vx, _, _ = standardize(cache.values[np.ix_(train, positions)],
                                cache.values[np.ix_(val, positions)], clip=config.clip)
    ty, vy = y[train], y[val]
    y_mean, y_scale = float(ty.mean()), float(ty.std())
    if not np.isfinite(y_scale) or y_scale <= 0:
        raise ValueError("Invalid training target dispersion")
    for name, filename in pending:
        model = _model(name)
        print(f"Proxy fold={number} budget={budget} model={name}", flush=True)
        started = time.perf_counter()
        with threadpool_limits(limits=config.threads), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(tx, (ty - y_mean) / y_scale)
            prediction = model.predict(vx) * y_scale + y_mean
        result = {"signature": signature, "fold": number, "budget": budget, "model": name,
                  "node_features": len(selection["node_columns"]), "market_features": len(selection["market_columns"]),
                  "train_rows": len(tx), "validation_rows": len(vx),
                  "elapsed_seconds": time.perf_counter() - started,
                  "dense_proxy_arrays_bytes": tx.nbytes + vx.nbytes,
                  "peak_process_ram_mb": _peak_memory_usage()["peak_ram_mb"],
                  "convergence_warning": any(isinstance(w.message, ConvergenceWarning) for w in caught),
                  "model_parameters": model.get_params(), "non_pit_exploratory": True,
                  **scores(vy, prediction, y_mean)}
        if not all(v is None or np.isfinite(v) for v in (result["r2"], result["mse"], result["skill_vs_train_mean"])):
            raise ValueError("Non-finite proxy metrics; refusing a misleading recommendation")
        _checkpoint(output, filename, result)
        results.append(result)
    return results


def _write_reports(cache, output, config, preparations, results, elapsed):
    recommendations = []
    for fold in cache.folds:
        number = fold["fold"]
        choice = {"fold": number, **recommend([r for r in results if r["fold"] == number], tolerance=config.selection_tolerance)}
        choice["selection"] = f"fold-{number}/selection-{choice['budget']}.json"
        recommendations.append(choice)
    report = {"status": "complete", "budget_scope": "action_plus_market_total", "budgets": list(config.budgets),
              "fits": len(results), "maximum_fits": len(config.budgets) * len(MODELS) * len(cache.folds),
              "elapsed_seconds": elapsed, "non_pit_exploratory": True, "neural_training_launched": False,
              "folds": preparations, "metrics": results, "recommendations": recommendations,
              "limitations": ["Ranking is a TRAIN-only heuristic, not an optimal feature subset.",
                 "Budget choice is fold-local; no common budget is backdated using future folds.",
                 "Validation is internal development evidence, not an independent final test.",
                 "The positive-skill/tolerance rule is fixed, not a significance test.",
                 "Low proxy importance does not establish irrelevance to temporal/GNN interactions.",
                 "Peak RAM is process-lifetime high-water, not isolated per-fit memory.",
                 "Masks remain separate guards; edge/counterparty features are not flattened into this budget."]}
    atomic_write_json(output / "report.json", report)
    rows = []
    for r in results:
        rows.append({k: v for k, v in r.items() if k not in ("signature", "model_parameters")})
    atomic_write_text(output / "metrics.csv", pd.DataFrame(rows).to_csv(index=False))
    lines = ["# Comparaison des budgets PFE hourly", "", "Action + contexte inclus dans le budget ; masques séparés.", "",
             "Sélection TRAIN uniquement ; scores de validation interne. Pas de benchmark GPU lancé.", "",
             "| Fold | Budget | Action | Contexte | R² ElasticNet | R² boosting |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for prep in preparations:
        for budget in prep["feasible_budgets"]:
            pair = {r["model"]: r for r in results if r["fold"] == prep["fold"] and r["budget"] == budget}
            a, b = pair["elastic_net"], pair["shallow_boosting"]
            display = lambda value: "indéfini" if value is None else f"{value:.5f}"
            lines.append(f"| {prep['fold']} | {budget} | {a['node_features']} | {a['market_features']} | {display(a['r2'])} | {display(b['r2'])} |")
    lines += ["", "## Choix proposés par fold", ""]
    for r in recommendations:
        lines.append(f"- Fold {r['fold']} → {r['budget']} ; {r['status']}. Aucun optimum ou gain neuronal démontré.")
    atomic_write_text(output / "report.md", "\n".join(lines) + "\n")
    features = ["# Features gardées — propositions par fold", "", "Listes distinctes : aucun usage du futur des autres folds.",
                "Les trois budgets sont aussi exportés en CSV/JSON dans chaque dossier fold.", ""]
    record_lookup = {r["name"]: r for r in cache.columns}
    for r in recommendations:
        selected = read_json(output / r["selection"])
        features += [f"## Fold {r['fold']} — {r['budget']} candidates", "", r["status"], ""]
        groups = {}
        for name in selected["selected_columns"]:
            record = record_lookup[name]
            groups.setdefault(record["block"] + "/" + record["family"], []).append(name)
        for group, names in sorted(groups.items()):
            features += [f"### {group} — {len(names)}", ""] + [f"- `{name}`" for name in names] + [""]
    atomic_write_text(output / "kept-features.md", "\n".join(features))
    return report


def compare_budgets(screening_dir, output_dir, *, config=BudgetConfig(), stage="compare", resume=False,
                    allow_non_pit=False, dry_run=False):
    if stage not in ("select", "compare"):
        raise ValueError("Unknown budget stage")
    cache = load_screening(screening_dir, allow_non_pit=allow_non_pit)
    output = Path(output_dir).resolve()
    if output == cache.directory or output in cache.directory.parents or cache.directory in output.parents:
        raise ValueError("Output must be separate from the immutable screening source")
    recipe = _fingerprint(cache, config)
    recipe_hash = stable_digest(recipe)
    if dry_run:
        return {"status": "dry_run", "budgets": list(config.budgets), "maximum_fits": len(config.budgets) * 2 * len(cache.folds),
                "screening_rows": len(cache.keys), "screening_columns": len(cache.columns), "non_pit_exploratory": True}
    if output.exists() and any(output.iterdir()):
        if not resume or not (output / "recipe.json").is_file():
            raise ValueError("Non-empty output: explicit --resume and matching recipe required")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with output_lock(output):
        recipe_path = output / "recipe.json"
        if recipe_path.exists() and read_json(recipe_path) != recipe:
            raise ValueError("Changed code, configuration or cache; use a new output destination")
        if not recipe_path.exists():
            atomic_write_json(recipe_path, recipe)
        if (output / "complete.json").exists():
            saved = read_json(output / "complete.json")
            if saved["recipe_sha256"] != recipe_hash:
                raise ValueError("Changed completion recipe")
            verify_manifest(output, saved["outputs"])
            print("Budget comparison reused: verified outputs; zero refits", flush=True)
            return read_json(output / "report.json")
        preparations = [prepare_fold(cache, output, fold, config, recipe_hash) for fold in cache.folds]
        if stage == "select":
            return {"status": "selections_ready", "folds": preparations, "fits": 0}
        results = []
        for fold, prep in zip(cache.folds, preparations):
            for budget in prep["feasible_budgets"]:
                results.extend(evaluate_budget(cache, output, fold, budget, config, recipe_hash))
        report = _write_reports(cache, output, config, preparations, results, time.perf_counter() - started)
        files = [p for p in output.rglob("*") if p.is_file() and p.name not in (".lock", "complete.json") and not p.name.endswith(".tmp")]
        atomic_write_json(output / "complete.json", {"recipe_sha256": recipe_hash,
             "outputs": {p.relative_to(output).as_posix(): sha256(p) for p in files}})
        return report
