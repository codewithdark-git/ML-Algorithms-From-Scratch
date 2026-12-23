"""Tests for Chapter 15, Exercise 3: Regression Metrics."""

import numpy as np
import pytest


def test_metrics_match_sklearn(solution) -> None:
    skm = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=50) * 3 + 1
    y_pred = y_true + rng.normal(size=50)
    assert solution.mean_absolute_error(y_true, y_pred) == pytest.approx(
        skm.mean_absolute_error(y_true, y_pred), rel=1e-12
    )
    assert solution.r_squared(y_true, y_pred) == pytest.approx(
        skm.r2_score(y_true, y_pred), rel=1e-12
    )
    mae, rmse, r2 = solution.regression_metrics(y_true, y_pred)
    assert rmse == pytest.approx(np.sqrt(skm.mean_squared_error(y_true, y_pred)), rel=1e-12)
    assert rmse >= mae


def test_hand_computed_values(solution) -> None:
    y_true = [1.0, 2.0, 3.0, 4.0]
    y_pred = [1.0, 3.0, 2.0, 4.0]
    assert solution.mean_absolute_error(y_true, y_pred) == pytest.approx(0.5)
    # SS_res = 2, SS_tot = 5
    assert solution.r_squared(y_true, y_pred) == pytest.approx(1 - 2 / 5)


def test_r_squared_reference_points(solution) -> None:
    y = np.array([2.0, 4.0, 6.0, 8.0])
    assert solution.r_squared(y, y) == 1.0
    assert solution.mean_absolute_error(y, y) == 0.0
    assert solution.r_squared(y, np.full(4, y.mean())) == pytest.approx(0.0)
    assert solution.r_squared(y, -y) < 0
    # Constant target: undefined ratio, sklearn convention.
    assert solution.r_squared([3.0, 3.0], [3.0, 3.0]) == 1.0
    assert solution.r_squared([3.0, 3.0], [2.0, 3.0]) == 0.0
    with pytest.raises(ValueError):
        solution.mean_absolute_error([1.0, 2.0], [1.0])


def test_linear_regression_pipeline_scores(solution) -> None:
    X, y, _ = solution.make_regression_data(n_samples=200, noise=1.0, random_state=1)
    res = solution.evaluate_linear_regression(X, y, n_iters=500)
    mae, rmse, r2 = res["test"]
    assert r2 > 0.95
    assert mae < 1.2  # noise std is 1, so MAE ~ 0.8
    assert abs(res["mean_baseline"][2]) < 0.1


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    assert hasattr(starter, "r_squared")


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    solution.main()
