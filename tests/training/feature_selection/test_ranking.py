import numpy as np
import pandas as pd
import pytest

from trading_system.training.feature_selection.budgets import nested_order, recommend
from trading_system.training.feature_selection.ranking import (
    _association, cross_family_filter, temporal_ranking,
)


def records(n):
    return [{"name": f"x{i}", "block": "prices", "family": f"family-{i}",
             "global_block": False, "is_presence_mask": False} for i in range(n)]


def ranking(values):
    n = values.shape[1]
    return pd.DataFrame([{**r, "position": i, "role": "node", "group": r["family"],
                          "stability_score": 1 - i / n, "supported_periods": 3,
                          "train_observed": np.isfinite(values[:, i]).sum()}
                         for i, r in enumerate(records(n))])


def test_association_detects_nonlinear_relationship_and_rare_not_supported():
    x = np.linspace(-3, 3, 300)
    linear, nonlinear, valid = _association(x, x*x, 30)
    assert valid and linear < .01 and nonlinear > .8
    assert _association(np.array([1., 2., np.nan]), np.ones(3), 30) == (0., 0., False)
    # Quantile ties must not destroy a binary feature's association.
    binary = np.repeat([0., 1.], 150)
    assert _association(binary, binary, 30)[1] > .99


def test_period_targets_are_purged_before_computing_rank(monkeypatch):
    import trading_system.training.feature_selection.ranking as module
    dates = pd.date_range("2026-01-01", periods=60, freq="h", tz="UTC")
    keys = pd.DataFrame({"structural_bar_close": dates, "target_available_at": dates + pd.Timedelta(hours=5),
                         "target": np.arange(60.)})
    seen = []
    original = module._association
    def collect(x, y, minimum):
        seen.append(y.copy())
        return original(x, y, minimum)
    monkeypatch.setattr(module, "_association", collect)
    result = temporal_ranking(np.arange(60.)[:, None], keys, records(1), min_observed=3)
    assert result.supported_periods.tolist() == [3]
    assert [a.tolist() for a in seen] == [list(range(15)), list(range(20, 35)), list(range(40, 60))]


def test_cross_family_redundancy_preserves_roles_missingness_and_regimes():
    rng = np.random.default_rng(1)
    a = rng.normal(size=400)
    x = np.column_stack([a, 3*a + 5, a.copy(), a.copy(), a.copy(), a.copy()])
    x[:20, 2] = np.nan
    x[200:, 4] *= -1  # opposite sign after a regime change: not redundant
    x[:, 5] = np.nan
    x[:2, 5] = [1., 2.]
    rows = ranking(x)
    rows.loc[3, "role"] = "market"
    result = cross_family_filter(x, rows).set_index("name")
    assert result.loc["x1", "reason"] == "redundant_across_families_train"
    assert result.loc["x1", "representative"] == "x0"
    for name in ("x0", "x2", "x3", "x4"):
        assert result.loc[name, "reason"] == "keep"
    assert result.loc["x5", "reason"] == "keep_insufficient_sample"


def test_nested_budgets_exact_deterministic_and_family_diverse():
    rows = ranking(np.ones((2, 1200)))
    rows["reason"] = "keep"
    rows["group"] = ["large"] * 1100 + ["small"] * 100
    order = nested_order(rows)
    assert order == nested_order(rows.sample(frac=1, random_state=2))
    assert len(set(order)) == 1200
    assert set(order[:256]) < set(order[:512]) < set(order[:1024])
    assert any(int(name[1:]) >= 1100 for name in order[:256])
    rows.loc[0, "reason"] = "redundant_across_families_train"
    assert "x0" not in nested_order(rows)


def proxy_results(skills):
    return [{"budget": budget, "model": model, "skill_vs_train_mean": skill,
             "convergence_warning": False} for budget, skill in skills.items()
            for model in ("elastic_net", "shallow_boosting")]


def test_fold_local_choice_prefers_compact_within_tolerance_and_flags_no_gain():
    result = recommend(proxy_results({256: .099, 512: .1, 1024: .05}))
    assert result["budget"] == 256 and result["positive_mean_proxy_gain"]
    assert result["validated_for_neural_benchmark"] is False
    result = recommend(proxy_results({256: -.1, 512: -.01, 1024: -.009}))
    assert result["budget"] == 512
    assert result["status"] == "provisional_no_reliable_proxy_gain"
    with pytest.raises(ValueError, match="Exactly two"):
        recommend(proxy_results({256: .1})[:1])
    with pytest.raises(ValueError, match="No finite"):
        recommend(proxy_results({256: None}))


@pytest.mark.parametrize("kwargs", [{"threshold": 0}, {"max_rows": 5}, {"min_overlap": 2}])
def test_invalid_correlation_settings_refused(kwargs):
    x = np.ones((4, 1))
    with pytest.raises(ValueError):
        cross_family_filter(x, ranking(x), **kwargs)
