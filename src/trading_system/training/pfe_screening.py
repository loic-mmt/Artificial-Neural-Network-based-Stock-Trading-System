"""Bounded, exploratory PFE screening; no neural training or sealed-test fitting.

Annual inventories enumerate columns only. Every exclusion is fitted again on
the inner TRAIN of each outer fold. Univariate validation scores are diagnostics,
not evidence that an uninformative marginal feature has no interaction value.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

KEYS = ["timestamp", "ticker", "structural_bar_close"]
HOURLY = "data/derived/pfe-us-hourly/"
COMPLETION = HOURLY + "completion-20251014-20261014-v2/"
RAW = "data/external/lse/us-hourly-20261014/processed"
VERSION = 2


@dataclass(frozen=True)
class Block:
    name: str
    path: str
    folder: str = "features"
    global_block: bool = False


BLOCKS = (
    Block("ohlcv", HOURLY + "one-year-20251014-20261014-causal-v1"),
    Block("local", HOURLY + "additional-20251014-20261014-v1/local"),
    Block("context", HOURLY + "additional-20251014-20261014-v1/context", global_block=True),
    Block("options_transform", HOURLY + "additional-20251014-20261014-v1/options"),
    Block("sector", HOURLY + "sector-relations-20251014-20261014-v2", "exploratory/features"),
    Block("economic", HOURLY + "economic-gnn-20251014-20261014-v6", "exploratory/publication_proxy"),
    Block("macro", COMPLETION + "local/macro", global_block=True),
    Block("references", COMPLETION + "local/references", global_block=True),
    Block("daily", COMPLETION + "local/daily"),
    Block("public_market", COMPLETION + "public/market", global_block=True),
    Block("politics", COMPLETION + "public/politics", global_block=True),
    Block("graph", COMPLETION + "graphs/publication_proxy"),
    Block("pagerank", COMPLETION + "pagerank/publication_proxy"),
    Block("sec", COMPLETION + "sec_sparse_v2/publication_proxy"),
    Block("intrabar", COMPLETION + "intrabar/publication_proxy"),
    Block("options", "data/derived/pfe-us-options/one-year-20251014-20261014-price-volume-v1"),
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    """Replace only this run's own checkpoint, never source artifacts."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def utc(value):
    result = pd.Timestamp(value)
    return result.tz_localize("UTC") if result.tzinfo is None else result.tz_convert("UTC")


def target_frame(frame, horizon, start, end):
    """Close-to-close *diagnostic* target, not an executable trading return."""
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    result = frame.loc[:, ["timestamp", "ticker", "close"]].copy()
    result["timestamp"] = pd.to_datetime(result.timestamp, utc=True)
    result = result.loc[result.timestamp.ge(start) & result.timestamp.lt(end)].sort_values(["ticker", "timestamp"])
    if result.duplicated(["ticker", "timestamp"]).any():
        raise ValueError("Duplicate price keys")
    if not (np.isfinite(result.close) & result.close.gt(0)).all():
        raise ValueError("Non-positive or non-finite price; no silent price repair")
    group = result.groupby("ticker", sort=False)
    future = group.close.shift(-horizon)
    result["target"] = future / result.close - 1.0
    result["target_available_at"] = group.timestamp.shift(-horizon) + pd.Timedelta(hours=1)
    result["structural_bar_close"] = result.timestamp + pd.Timedelta(hours=1)
    return result.drop(columns="close").sort_values(["timestamp", "ticker"]).reset_index(drop=True)


def make_folds(decisions, count=3, end_exclusive=None):
    """Expanding outer TRAIN; last 20% of it is internal validation."""
    dates = pd.DatetimeIndex(decisions).unique().sort_values()
    if count < 2 or len(dates) < 60:
        raise ValueError("Need >= 2 folds and >= 60 development timestamps")
    if end_exclusive is not None:
        dates = dates[dates < utc(end_exclusive)]
        if len(dates) < 60:
            raise ValueError("Too few development decisions before the holdout")
    cuts = [len(dates) // 2 + (len(dates) - len(dates) // 2) * i // count for i in range(count + 1)]
    folds = []
    for i in range(count):
        outer_end = cuts[i]
        folds.append({"fold": i, "inner_train_end": dates[int(outer_end * .8)].isoformat(),
                      "outer_train_end": dates[outer_end].isoformat(),
                      "outer_validation_end": (dates[cuts[i + 1]] if cuts[i + 1] < len(dates)
                                                else utc(end_exclusive) if end_exclusive is not None
                                                else dates[-1] + pd.Timedelta(hours=1)).isoformat()})
    return folds


def split_masks(keys, fold):
    inner_end, outer_end = utc(fold["inner_train_end"]), utc(fold["outer_train_end"])
    decision = pd.to_datetime(keys.structural_bar_close, utc=True)
    maturity = pd.to_datetime(keys.target_available_at, utc=True)
    known = np.isfinite(keys.target.to_numpy(float))
    train = decision.lt(inner_end) & maturity.lt(inner_end) & known
    val = decision.ge(inner_end) & decision.lt(outer_end) & maturity.lt(outer_end) & known
    return train.to_numpy(), val.to_numpy()


def registry(root, blocks=BLOCKS):
    columns, sources, masks, seen = [], [], [], set()
    for block in blocks:
        directory = root / block.path
        files = sorted((directory / block.folder).glob("*.parquet"))
        if not files:
            raise ValueError(f"Missing materialized block: {block.name}")
        inventory = directory / "feature_inventory.parquet"
        if inventory.exists():
            inv = pd.read_parquet(inventory, columns=["name", "family", "is_presence_mask"])
            records = inv.to_dict("records")
        else:
            import pyarrow.parquet as pq
            names = [name for name in pq.read_schema(files[0]).names if name not in KEYS]
            records = [{"name": name, "family": name.split(".")[0], "is_presence_mask": ".mask." in name}
                       for name in names]
        for record in records:
            name = record["name"]
            if name in seen:
                raise ValueError(f"Duplicate column across retained blocks: {name}")
            seen.add(name)
            record = {**record, "block": block.name, "global_block": block.global_block}
            (masks if record["is_presence_mask"] else columns).append(record)
        manifest = directory / "manifest.json"
        registered = {r["path"]: r["sha256"] for r in read_json(manifest)} if manifest.exists() else None
        for file in files:
            if registered is None:
                receipt = read_json(directory / "receipts" / (file.stem + ".json"))
                entry = receipt["features"]
                if (directory / entry["path"]).resolve() != file.resolve():
                    raise ValueError("Receipt points at a different feature file")
                expected = entry["sha256"]
            else:
                expected = registered[file.relative_to(directory).as_posix()]
            sources.append({"path": file.relative_to(root).as_posix(), "sha256": expected, "block": block.name})
        for meta in (directory / "recipe.json", inventory):
            if meta.exists():
                sources.append({"path": meta.relative_to(root).as_posix(), "sha256": sha256(meta), "block": "metadata"})
    return columns, masks, sources


def validate_sources(root, sources):
    from tqdm import tqdm
    for item in tqdm(sources, desc="Verify registered inputs", unit="file"):
        if sha256(root / item["path"]) != item["sha256"]:
            raise ValueError("Changed registered source: " + item["path"])


def sample_keys(keys, max_rows, seed):
    """Sample whole cross-sections, never independent random ticker rows."""
    dates = pd.DatetimeIndex(keys.timestamp).unique().sort_values()
    tickers = keys.ticker.nunique()
    count = min(len(dates), max_rows // tickers)
    if count < 30:
        raise ValueError("Sampling budget too small for the universe")
    edges = np.linspace(0, len(dates), count + 1).astype(int)
    rng = np.random.default_rng(seed)
    selected = dates[[rng.integers(edges[i], edges[i + 1]) for i in range(count)]]
    return keys.loc[keys.timestamp.isin(selected)].reset_index(drop=True)


def _accumulate(stats, fold_index, positions, values):
    finite = np.isfinite(values)
    n = finite.sum(axis=0)
    small = np.where(finite, values, np.inf).min(axis=0, initial=np.inf)
    large = np.where(finite, values, -np.inf).max(axis=0, initial=-np.inf)
    stats["count"][fold_index, positions] += n
    stats["min"][fold_index, positions] = np.minimum(stats["min"][fold_index, positions], small)
    stats["max"][fold_index, positions] = np.maximum(stats["max"][fold_index, positions], large)


def prepare_cache(root, output, columns, blocks, full_keys, keys, folds, start, end):
    """Read one ticker/block at a time. No sequence tensor is materialized."""
    from tqdm import tqdm
    by_name = {r["name"]: i for i, r in enumerate(columns)}
    values = np.lib.format.open_memmap(output / "values.npy", mode="w+", dtype="float32", shape=(len(keys), len(columns)))
    values[:] = np.nan
    stats = {"count": np.zeros((len(folds), len(columns)), dtype=np.int64),
             "min": np.full((len(folds), len(columns)), np.inf),
             "max": np.full((len(folds), len(columns)), -np.inf)}
    for block in blocks:
        names = [r["name"] for r in columns if r["block"] == block.name]
        positions = np.array([by_name[n] for n in names])
        files = sorted((root / block.path / block.folder).glob("*.parquet"))
        for file in tqdm(files, desc="Read " + block.name, unit="ticker"):
            frame = pd.read_parquet(file, columns=KEYS + names,
                                    filters=[("timestamp", ">=", start), ("timestamp", "<", end)])
            if frame.duplicated(KEYS[:2]).any() or not frame.structural_bar_close.eq(frame.timestamp + pd.Timedelta(hours=1)).all():
                raise ValueError("Invalid source grid: " + str(file))
            if not frame.ticker.eq("GLOBAL" if block.global_block else file.stem).all():
                raise ValueError("Wrong ticker in source")
            frame = frame.set_index("timestamp")
            if frame.index.has_duplicates:
                raise ValueError("Duplicate source timestamps")
            subset = keys if block.global_block else keys.loc[keys.ticker.eq(file.stem)]
            aligned = frame.reindex(pd.DatetimeIndex(subset.timestamp))
            sample = aligned[names].to_numpy(dtype=np.float64)
            if np.isinf(sample).any():
                raise ValueError("Infinite feature values")
            if (np.abs(sample[np.isfinite(sample)]) > np.finfo(np.float32).max).any():
                raise ValueError("Feature exceeds float32 range; explicit scaling needed")
            values[np.ix_(subset.index.to_numpy(), positions)] = sample.astype(np.float32)
            full_subset = full_keys if block.global_block else full_keys.loc[full_keys.ticker.eq(file.stem)]
            if block.global_block:
                # One global observation per clock, not 142 replicated samples.
                full_subset = full_subset.drop_duplicates("timestamp")
            full = frame.reindex(pd.DatetimeIndex(full_subset.timestamp))[names].to_numpy(float)
            if np.isinf(full).any():
                raise ValueError("Infinite full-TRAIN feature values")
            for j, fold in enumerate(folds):
                if block.global_block:
                    # Global quality fit requires only the TRAIN clock, not a
                    # particular asset's label maturity.
                    mask = full_subset.structural_bar_close.lt(utc(fold["inner_train_end"])).to_numpy()
                else:
                    mask, _ = split_masks(full_subset, fold)
                _accumulate(stats, j, positions, full[mask])
        values.flush()
    np.savez(output / "train_profiles.npz", **stats)
    keys.to_parquet(output / "sample_keys.parquet", index=False)
    return values, stats


def univariate_scores(x_train, y_train, x_val, y_val, chunk=64):
    """Vectorized OLS+intercept, fitted on observed TRAIN pairs only.

    Missing validation cells predict the TRAIN target mean. All features are
    evaluated on the SAME validation rows, avoiding sparse-feature cherry-picks.
    """
    n_features = x_train.shape[1]
    r2 = np.full(n_features, np.nan)
    skill = np.full(n_features, np.nan)
    baseline = float(y_train.mean())
    sst = float(np.square(y_val - y_val.mean()).sum())
    baseline_sse = float(np.square(y_val - baseline).sum())
    for lo in range(0, n_features, chunk):
        hi = min(lo + chunk, n_features)
        x = np.asarray(x_train[:, lo:hi], dtype=float)
        finite = np.isfinite(x)
        n = finite.sum(axis=0)
        safe_n = np.maximum(n, 1)
        z = np.where(finite, x, 0.)
        mean_x = z.sum(axis=0) / safe_n
        mean_y = (finite * y_train[:, None]).sum(axis=0) / safe_n
        centered = np.where(finite, x - mean_x, 0.)
        denominator = np.square(centered).sum(axis=0)
        numerator = (centered * (y_train[:, None] - mean_y)).sum(axis=0)
        beta = np.divide(numerator, denominator, out=np.zeros(hi-lo), where=denominator > 0)
        v = np.asarray(x_val[:, lo:hi], dtype=float)
        pred = mean_y + beta * (v - mean_x)
        pred = np.where(np.isfinite(v), pred, baseline)
        sse = np.square(y_val[:, None] - pred).sum(axis=0)
        enough = (n >= 30) & (denominator > 0)
        if sst > 0:
            r2[lo:hi] = np.where(enough, 1 - sse / sst, np.nan)
        if baseline_sse > 0:
            skill[lo:hi] = np.where(enough, 1 - sse / baseline_sse, np.nan)
    return r2, skill


def redundancy_filter(values, columns, count, low, high, *, threshold=.98, min_overlap=128):
    """Conservative family-local Pearson AND Spearman filter on TRAIN only.

    Different sampled availability patterns are NEVER merged. No label-based
    pruning, no arbitrary top-K, no scale-dependent variance ranking.
    """
    if not 0 < threshold <= 1:
        raise ValueError("Correlation threshold must be in (0, 1]")
    groups, reasons, representatives = {}, {}, {}
    for j, record in enumerate(columns):
        name = record["name"]
        if count[j] == 0:
            reasons[name] = "empty_inner_train"
        elif low[j] == high[j]:
            # A constant observed value can still carry information through
            # missingness; its source availability masks remain protected.
            reasons[name] = "constant_observed_inner_train"
        else:
            finite = np.isfinite(values[:, j])
            if finite.sum() < min_overlap or np.unique(values[finite, j]).size < 2:
                reasons[name] = "keep_insufficient_sample"
                continue
            pattern = np.packbits(finite).tobytes()
            key = (record["block"], record["family"], pattern)
            groups.setdefault(key, []).append(j)
    for indices in groups.values():
        indices.sort(key=lambda j: (-int(count[j]), columns[j]["name"]))
        active = np.isfinite(values[:, indices[0]])
        x = np.asarray(values[np.ix_(active, indices)], dtype=np.float64)
        x -= x.mean(axis=0)
        norms = np.sqrt(np.square(x).sum(axis=0))
        x /= np.where(norms > 0, norms, 1.)
        ranks = rankdata(values[np.ix_(active, indices)], axis=0)
        ranks -= ranks.mean(axis=0)
        ranks /= np.sqrt(np.square(ranks).sum(axis=0))
        pearson = np.abs(x.T @ x)
        spearman = np.abs(ranks.T @ ranks)
        selected = []
        for local, j in enumerate(indices):
            name = columns[j]["name"]
            similar = [k for k in selected if pearson[local, k] >= threshold and spearman[local, k] >= threshold]
            if similar:
                reasons[name] = "sample_redundant_inner_train"
                representatives[name] = columns[indices[similar[0]]]["name"]
            else:
                selected.append(local)
                reasons[name] = "keep"
    return reasons, representatives


def screen_fold(values, keys, columns, stats, fold, output, threshold):
    train, val = split_masks(keys, fold)
    if train.sum() < 100 or val.sum() < 100:
        raise ValueError("Too few purged TRAIN/validation samples")
    y = keys.target.to_numpy(float)
    x_train, x_val = np.asarray(values[train]), np.asarray(values[val])
    j = fold["fold"]
    reasons, representatives = redundancy_filter(x_train, columns, stats["count"][j], stats["min"][j], stats["max"][j], threshold=threshold)
    r2, skill = univariate_scores(x_train, y[train], x_val, y[val])
    rows = [{"name": r["name"], "block": r["block"], "family": r["family"],
             "train_observed": int(stats["count"][j, k]), "reason": reasons[r["name"]],
             "representative": representatives.get(r["name"]), "ols_validation_r2": r2[k],
             "ols_validation_skill_vs_train_mean": skill[k]} for k, r in enumerate(columns)]
    table = pd.DataFrame(rows)
    selected = table.loc[table.reason.str.startswith("keep"), "name"].tolist()
    summary = {**fold, "fit_scope": "inner_train_only", "non_pit_exploratory": True,
               "target": "close[t+5]/close[t]-1; 5 observed bars, not 5 clock hours",
               "sample_train_rows": int(train.sum()), "sample_validation_rows": int(val.sum()),
               "candidates": len(columns), "retained": len(selected),
               "reasons": table.reason.value_counts().to_dict(), "selected_columns": selected,
               "supervised_pruning": False,
               "warning": "R2 is diagnostic only. Marginal weakness cannot exclude nonlinear/graph interactions. These columns are not certified PIT."}
    table.to_parquet(output / f"fold-{j}-scores.parquet", index=False)
    table.to_csv(output / f"fold-{j}-scores.csv", index=False)
    write_json(output / f"fold-{j}.json", summary)
    return summary


def run(args):
    started = time.perf_counter()
    root, output = Path(args.root).resolve(), Path(args.output_dir).resolve()
    if not args.exploratory_non_pit:
        raise ValueError("These inputs are not certified historical PIT. Explicit --exploratory-non-pit required.")
    if args.horizon != 5:
        raise ValueError("This pilot freezes the agreed 5-observed-bar target")
    start, end = utc(args.start), utc(args.development_end)
    if end <= start or args.max_rows < 1000 or not 0 < args.correlation <= 1:
        raise ValueError("Invalid development interval or row budget")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise ValueError("Non-empty output: use --resume or a new destination")
    columns, masks, sources = registry(root)
    tickers = sorted(p.stem for p in (root / BLOCKS[0].path / "features").glob("*.parquet"))
    for ticker in tickers:
        receipt = read_json(root / BLOCKS[0].path / "receipts" / (ticker + ".json"))
        sources.append({"path": RAW + "/" + ticker + ".parquet", "sha256": receipt["source_sha256"], "block": "prices"})
    validate_sources(root, sources)
    configuration = {k: v for k, v in vars(args).items() if k not in ("resume", "root", "output_dir")}
    recipe = {"version": VERSION, "configuration": configuration, "sources": sources,
              "code_sha256": sha256(__file__), "blocks": [asdict(b) for b in BLOCKS],
              "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}}
    if (output / "recipe.json").exists() and read_json(output / "recipe.json") != recipe:
        raise ValueError("Changed code/configuration/source: resume refused")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "recipe.json", recipe)
    if (output / "complete.json").exists():
        complete = read_json(output / "complete.json")
        for name, checksum in complete["outputs"].items():
            if sha256(output / name) != checksum:
                raise ValueError("Changed screening output: " + name)
        print("Screening reused: verified outputs, no recomputation", flush=True)
        return complete
    if (output / "cache-ready.json").exists():
        cached = read_json(output / "cache-ready.json")
        for name, checksum in cached["outputs"].items():
            if sha256(output / name) != checksum:
                raise ValueError("Changed screening cache")
        values = np.load(output / "values.npy", mmap_mode="r")
        keys = pd.read_parquet(output / "sample_keys.parquet")
        stats = dict(np.load(output / "train_profiles.npz"))
        folds = cached["folds"]
    else:
        frames = [pd.read_parquet(root / RAW / (ticker + ".parquet"), columns=["timestamp", "ticker", "close"],
                                 filters=[("timestamp", ">=", start), ("timestamp", "<", end)]) for ticker in tickers]
        full_keys = target_frame(pd.concat(frames, ignore_index=True), args.horizon, start, end)
        folds = make_folds(full_keys.structural_bar_close, end_exclusive=end)
        keys = sample_keys(full_keys, args.max_rows, args.seed)
        write_json(output / "columns.json", {"candidates": columns, "protected_masks": masks})
        print(f"Prepare bounded cache: {len(keys)} rows x {len(columns)} columns; sealed holdout starts {end}", flush=True)
        values, stats = prepare_cache(root, output, columns, BLOCKS, full_keys, keys, folds, start, end)
        write_json(output / "cache-ready.json", {"folds": folds, "outputs": {name: sha256(output / name) for name in
                   ("values.npy", "train_profiles.npz", "sample_keys.parquet", "columns.json")}})
    summaries = []
    for fold in folds:
        print("Screening fold " + str(fold["fold"]), flush=True)
        summary = screen_fold(values, keys, columns, stats, fold, output, args.correlation)
        summaries.append({k: v for k, v in summary.items() if k != "selected_columns"})
        print(f"fold={fold['fold']} retained={summary['retained']}/{len(columns)} reasons={summary['reasons']}", flush=True)
    report = {"status": "complete_unsupervised_filter_and_univariate_diagnostics", "target_horizon": args.horizon,
              "candidates": len(columns), "protected_masks": len(masks), "folds": summaries,
              "development_end_exclusive": end.isoformat(), "non_pit_exploratory": True,
              "no_neural_training": True, "no_supervised_exclusion": True,
              "elapsed_seconds": time.perf_counter() - started,
              "next_step": "Bounded nonlinear/regularized proxy audit, then adapters for matched GRU/GNN/fusion benchmark. No top-K cutoff applied."}
    write_json(output / "report.json", report)
    names = ["recipe.json", "report.json", "columns.json", "cache-ready.json", "values.npy", "train_profiles.npz", "sample_keys.parquet"]
    names += [f"fold-{f['fold']}{suffix}" for f in folds for suffix in (".json", "-scores.parquet", "-scores.csv")]
    complete = {"status": report["status"], "outputs": {name: sha256(output / name) for name in names}}
    write_json(output / "complete.json", complete)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[3]))
    parser.add_argument("--output-dir", default="artifacts/feature-selection/pfe-hourly-h5-v2")
    parser.add_argument("--start", default="2025-10-14")
    parser.add_argument("--development-end", default="2026-07-14", help="Exclusive; last three months remain sealed")
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=40000)
    parser.add_argument("--correlation", type=float, default=.98)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exploratory-non-pit", action="store_true")
    return run(parser.parse_args(argv))
