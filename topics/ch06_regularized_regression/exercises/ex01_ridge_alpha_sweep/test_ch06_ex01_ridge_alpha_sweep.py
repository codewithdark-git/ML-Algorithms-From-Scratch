"""Tests for Chapter 6, Exercise 1: Ridge Alpha Sweep."""

from pathlib import Path

import numpy as np
import pytest


def sweep(solution, lambdas):
    x, y = solution.make_cubic_data()
    x_eval = np.linspace(x.min(), x.max(), 50)
    return y, solution.fit_ridge_sweep(x, y, x_eval, lambdas)


def test_fit_minimizes_the_books_objective(solution) -> None:
    """The gradient of ||Xw + b - y||^2 / (2m) + lambda ||w||^2 is zero at the solution."""
    x, y = solution.make_cubic_data()
    X = solution.make_design(x)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    for row in solution.fit_ridge_sweep(x, y, x, (0.01, 1.0, 100.0)):
        errors = X @ row["coef"] + y.mean() - y
        gradient = X.T @ errors / len(y) + 2 * row["lam"] * row["coef"]
        np.testing.assert_allclose(gradient, 0.0, atol=1e-7)


def test_larger_lambda_shrinks_weights_and_training_fit(solution) -> None:
    _, rows = sweep(solution, solution.LAMBDAS)
    assert np.all(np.diff([row["coef_norm"] for row in rows]) < 0)
    assert np.all(np.diff([row["train_r2"] for row in rows]) < 0)


def test_extreme_lambdas(solution) -> None:
    """A huge penalty predicts the mean everywhere; no penalty fits the training data best."""
    y, (none, small, huge) = sweep(solution, (0.0, 0.01, 1e9))
    np.testing.assert_allclose(huge["curve"], y.mean(), atol=1e-4)
    assert none["train_r2"] > small["train_r2"]


def test_main_finds_where_ridge_underfits(solution) -> None:
    rows = {row["lam"]: row for row in solution.main()}
    assert list(rows) == [0.01, 0.1, 1.0, 10.0, 100.0]
    assert rows[1.0]["alpha"] == pytest.approx(60.0)  # 2 * 30 samples * lambda
    assert rows[1.0]["true_rmse"] > 2 * rows[0.01]["true_rmse"]
    assert rows[100.0]["train_r2"] < 0.1
    assert Path(solution.FIGURE_PATH).stat().st_size > 5_000


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
