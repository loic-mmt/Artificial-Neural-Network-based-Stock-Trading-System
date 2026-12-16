"""Training-only temporal association and cross-family redundancy screening."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _association(x, y, min_observed):
    finite = np.isfinite(x)
    x, y = np.asarray(x[finite], dtype=float), np.asarray(y[finite], dtype=float)
    if len(x) < min_observed or np.unique(x).size < 2:
        return 0., 0., False
    dx, dy = x - x.mean(), y - y.mean()
    xx, yy = float(dx @ dx), float(dy @ dy)
    if xx <= 0 or yy <= 0:
        return 0., 0., False
    pearson = min(1., abs(float(dx @ dy) / np.sqrt(xx * yy)))
    # Five quantile bins detect simple nonlinear relationships without fitting
    # one model per column. No p-values or independent-row inference claimed.
    edges = np.unique(np.quantile(x, [.2, .4, .6, .8]))
    bins = np.searchsorted(edges, x, side="left")
    count = np.bincount(bins, minlength=len(edges) + 1)
    total = np.bincount(bins, weights=y, minlength=len(edges) + 1)
    active = count > 0
    means = total[active] / count[active]
    eta2 = float((count[active] * np.square(means - y.mean())).sum() / yy)
    # Rough complexity correction for ranking only, NOT a significance test.
    nonlinear = np.sqrt(max(0., min(1., eta2) - (active.sum() - 1) / max(len(x) - 1, 1)))
    return pearson, float(nonlinear), True


def temporal_ranking(values, keys, columns, *, periods=3, min_observed=30):
    """Input MUST contain inner TRAIN only, with matured five-bar targets.

    Purge labels crossing internal period boundaries as well. Ranking never
    reads the old validation-R2 or proxy-importance tables.
    """
    if len(keys) != len(values) or values.shape[1] != len(columns):
        raise ValueError("Ranking dimensions disagree")
    if periods < 2 or min_observed < 3 or not np.isfinite(keys.target).all():
        raise ValueError("Invalid temporal ranking configuration/targets")
    dates = pd.DatetimeIndex(keys.structural_bar_close).unique().sort_values()
    if len(dates) < periods:
        raise ValueError("Too few training dates for temporal stability")
    partitions = np.array_split(dates, periods)
    effect = np.zeros((periods, len(columns)))
    pearson = effect.copy()
    nonlinear = effect.copy()
    supported = np.zeros_like(effect, dtype=bool)
    y = keys.target.to_numpy(float)
    for period, dates_in_period in enumerate(partitions):
        mask = keys.structural_bar_close.isin(dates_in_period).to_numpy()
        if period + 1 < periods:
            mask &= keys.target_available_at.lt(partitions[period + 1][0]).to_numpy()
        for col in range(len(columns)):
            a, b, valid = _association(values[mask, col], y[mask], min_observed)
            pearson[period, col], nonlinear[period, col], supported[period, col] = a, b, valid
            effect[period, col] = max(a, b)
    percentile = np.zeros_like(effect)
    for period in range(periods):
        valid = supported[period]
        if valid.any():
            percentile[period, valid] = rankdata(effect[period, valid], method="average") / valid.sum()
    stability = np.median(percentile, axis=0) - .25 * np.std(percentile, axis=0)
    return pd.DataFrame([{
        **record, "position": j, "group": record["block"] + "/" + record["family"],
        "role": "market" if record["global_block"] else "node",
        "train_observed": int(np.isfinite(values[:, j]).sum()),
        "supported_periods": int(supported[:, j].sum()), "stability_score": float(stability[j]),
        "median_abs_pearson": float(np.median(pearson[:, j])),
        "median_binned_effect": float(np.median(nonlinear[:, j])),
    } for j, record in enumerate(columns)])


def _correlations(values):
    centered = values - values.mean(axis=0)
    norm = np.sqrt(np.square(centered).sum(axis=0))
    centered /= np.where(norm > 0, norm, 1.)
    ranks = rankdata(values, axis=0)
    ranks -= ranks.mean(axis=0)
    norm = np.sqrt(np.square(ranks).sum(axis=0))
    ranks /= np.where(norm > 0, norm, 1.)
    return centered.T @ centered, ranks.T @ ranks


def cross_family_filter(values, ranking, *, threshold=.98, max_rows=4096, min_overlap=128):
    """Both correlations must agree in both chronological halves of TRAIN.

    Preserve separate node/global roles and differing availability patterns.
    This is approximate screening on bounded samples, not formula equivalence.
    """
    if not 0 < threshold <= 1 or min_overlap < 4 or max_rows < min_overlap:
        raise ValueError("Invalid cross-family correlation budget")
    order = ranking.sort_values(["stability_score", "supported_periods", "train_observed", "name"],
                                ascending=[False, False, False, True])
    groups = defaultdict(list)
    reasons, representatives = {}, {}
    for record in order.to_dict("records"):
        j, name = record["position"], record["name"]
        finite = np.isfinite(values[:, j])
        if finite.sum() < min_overlap or np.unique(values[finite, j]).size < 2:
            reasons[name] = "keep_insufficient_sample"
        else:
            groups[(record["role"], np.packbits(finite).tobytes())].append((j, name))
    for entries in groups.values():
        if len(entries) == 1:
            reasons[entries[0][1]] = "keep"
            continue
        positions = [j for j, _ in entries]
        rows = np.flatnonzero(np.isfinite(values[:, positions[0]]))
        rows = rows[np.linspace(0, len(rows) - 1, min(max_rows, len(rows))).astype(int)]
        halves = np.array_split(rows, 2)
        p0, s0 = _correlations(np.asarray(values[np.ix_(halves[0], positions)], dtype=float))
        p1, s1 = _correlations(np.asarray(values[np.ix_(halves[1], positions)], dtype=float))
        similar = ((np.abs(p0) >= threshold) & (np.abs(s0) >= threshold)
                   & (np.abs(p1) >= threshold) & (np.abs(s1) >= threshold)
                   & (p0 * p1 > 0) & (s0 * s1 > 0) & (p0 * s0 > 0))
        kept = []
        for local, (_, name) in enumerate(entries):
            matches = [k for k in kept if similar[local, k]]
            if matches:
                reasons[name] = "redundant_across_families_train"
                representatives[name] = entries[matches[0]][1]
            else:
                kept.append(local)
                reasons[name] = "keep"
    result = ranking.copy()
    result["reason"] = result.name.map(reasons)
    result["representative"] = result.name.map(representatives)
    return result
