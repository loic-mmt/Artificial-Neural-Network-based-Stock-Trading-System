import numpy as np
from sklearn.linear_model import LinearRegression

from trading_system.training.pfe_proxy_audit import group_ablations, scores, standardize


def test_scaling_and_imputation_fit_train_only():
    tx, vx, mean, scale = standardize(np.array([[1., np.nan], [3., np.nan]]), np.array([[100., 10.], [np.nan, np.nan]]))
    np.testing.assert_equal(mean, [2., 0.])
    np.testing.assert_equal(scale, [1., 1.])
    np.testing.assert_equal(tx, [[-1., 0.], [1., 0.]])
    np.testing.assert_equal(vx, [[12., 10.], [0., 0.]])


def test_near_constant_diagnostic_cannot_explode_in_proxy_validation():
    _, val, _, _ = standardize(np.array([[1e-18], [2e-18], [3e-18]]), np.array([[5.]]))
    assert val[0, 0] == 12.


def test_r2_and_baseline_skill_are_distinct_and_negative_allowed():
    y = np.array([1., 2., 3.])
    result = scores(y, np.zeros(3), 0.)
    assert result["r2"] < 0
    assert result["skill_vs_train_mean"] == 0
    assert scores(y, y, 0.)["r2"] == 1


def test_group_neutralization_preserves_input_and_detects_informative_group():
    x = np.arange(100., dtype=np.float32).reshape(-1, 1)
    y = x[:, 0] * 2
    original = x.copy()
    model = LinearRegression().fit(x, y)
    result = group_ablations(model, x, y, {"signal": [0]}, 0., 1.)
    np.testing.assert_equal(x, original)
    assert result[0]["neutralized_minus_original_mse"] > 0
