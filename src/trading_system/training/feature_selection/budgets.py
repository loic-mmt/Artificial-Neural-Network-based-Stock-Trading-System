"""Deterministic family-diverse nested budgets and fold-local choice."""
from __future__ import annotations

import heapq
import math

import numpy as np


def nested_order(ranking):
    """Weighted fair queues: sqrt(family size), relevance within each family.

    Budgets are prefixes of ONE order, so 256 is always a subset of 512/1024.
    Diversity is an explicit selection prior, not an inferred performance gain.
    """
    eligible = ranking.loc[ranking.reason.str.startswith("keep")].sort_values(
        ["stability_score", "supported_periods", "train_observed", "name"],
        ascending=[False, False, False, True])
    queues = {group: frame.to_dict("records") for group, frame in eligible.groupby("group", sort=True)}
    heap = []
    for group, rows in queues.items():
        heapq.heappush(heap, (1 / math.sqrt(len(rows)), -rows[0]["stability_score"], group, 0))
    names = []
    while heap:
        _, _, group, index = heapq.heappop(heap)
        rows = queues[group]
        names.append(rows[index]["name"])
        index += 1
        if index < len(rows):
            heapq.heappush(heap, ((index + 1) / math.sqrt(len(rows)), -rows[index]["stability_score"], group, index))
    return names


def recommend(results, *, tolerance=.002):
    """Mean validation skill across the TWO fixed proxies, within ONE fold.

    A recommendation is advisory; no positive baseline gain is not called a
    successful feature discovery. No metrics from future folds are consulted.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid comparison tolerance")
    groups = {}
    for result in results:
        groups.setdefault(result["budget"], []).append(result)
    choices = []
    for budget, rows in groups.items():
        if {r["model"] for r in rows} != {"elastic_net", "shallow_boosting"} or len(rows) != 2:
            raise ValueError("Exactly two proxy results required per feasible budget")
        skills = [r["skill_vs_train_mean"] for r in rows]
        if all(s is not None and np.isfinite(s) for s in skills):
            choices.append((budget, float(np.mean(skills)), not any(r["convergence_warning"] for r in rows)))
    if not choices:
        raise ValueError("No finite proxy comparison")
    best = max(score for _, score, _ in choices)
    budget, score, converged = min((row for row in choices if row[1] >= best - tolerance), key=lambda row: row[0])
    return {"budget": budget, "mean_proxy_skill": score, "best_mean_proxy_skill": best,
            "tolerance": tolerance, "positive_mean_proxy_gain": score > 0,
            "all_proxies_converged": converged, "validated_for_neural_benchmark": False,
            "status": "advisory_positive_proxy_mean" if score > 0 and converged else "provisional_no_reliable_proxy_gain"}
