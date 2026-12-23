"""Tests for Chapter 6, Exercise 4: Intercept Penalty Effect."""

import numpy as np
import pytest


def halves(solution, **kwargs):
    X, y = solution.make_offset_data(**kwargs)
    return X[:140], X[140:], y[:140], y[140:]


@pytest.mark.parametrize("lam", [0.01, 0.05, 0.5])
def test_intercepts_match_the_derivation(solution, lam) -> None:
    data = halves(solution)
    results = solution.compare_intercept_penalty(*data, lam=lam)
    mean = data[2].mean()
    assert results["unpenalized"]["intercept"] == pytest.approx(mean, rel=1e-9)
    assert results["penalized"]["intercept"] == pytest.approx(mean / (1 + 2 * lam), rel=1e-9)
    np.testing.assert_allclose(
        results["penalized"]["coef"], results["unpenalized"]["coef"], atol=1e-9
    )


def test_gradient_is_the_derivative_of_the_cost(solution) -> None:
    rng = np.random.default_rng(0)
    X, y = np.column_stack((np.ones(20), rng.normal(size=(20, 2)))), rng.normal(size=20)
    model, w, step = solution.RidgeWithInterceptPenalty(alpha=3.0), rng.normal(size=3), 1e-6
    numeric = [
        (model._compute_cost(X, y, w + step * e) - model._compute_cost(X, y, w - step * e))
        / (2 * step)
        for e in np.eye(3)
    ]
    np.testing.assert_allclose(model._compute_gradient(X, y, w), numeric, atol=1e-6)


def test_no_penalty_makes_the_versions_identical(solution) -> None:
    results = solution.compare_intercept_penalty(*halves(solution), lam=0.0)
    np.testing.assert_allclose(
        results["penalized"]["y_pred"], results["unpenalized"]["y_pred"], atol=1e-9
    )


def test_main_shows_worse_shifted_predictions(solution) -> None:
    results = solution.main()
    assert results["unpenalized"]["test_r2"] > 0.5
    assert results["penalized"]["test_r2"] < 0
    shift = results["penalized"]["y_pred"] - results["unpenalized"]["y_pred"]
    assert np.ptp(shift) < 1e-8 and shift.mean() < -4
    assert results["unpenalized"]["mean_error"] == pytest.approx(0, abs=0.5)
    assert results["penalized"]["mean_error"] < -4


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
