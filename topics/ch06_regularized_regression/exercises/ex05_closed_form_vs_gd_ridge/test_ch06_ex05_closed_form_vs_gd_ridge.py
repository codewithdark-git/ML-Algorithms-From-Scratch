"""Tests for Chapter 6, Exercise 5: Closed-Form vs Gradient Descent for Ridge."""

import numpy as np
import pytest


def test_solvers_agree_after_convergence(solution) -> None:
    result = solution.compare_solvers(*solution.make_data(100))
    assert result["alpha"] == pytest.approx(10.0)  # 2 * 100 samples * 0.05
    assert result["max_coef_diff"] < 1e-8
    assert result["gd"].intercept_ == pytest.approx(result["closed"].intercept_, abs=1e-8)


def test_closed_form_solves_the_books_problem(solution) -> None:
    X, y = solution.make_data(80, n_features=4)
    lam = 0.3
    result = solution.compare_solvers(X, y, lam=lam, n_iters=1)
    # X is centered, so the intercept is mean(y) and the weights solve this system.
    expected = np.linalg.solve(X.T @ X / 80 + 2 * lam * np.eye(4), X.T @ (y - y.mean()) / 80)
    np.testing.assert_allclose(result["closed"].coef_, expected, atol=1e-10)
    assert result["closed"].intercept_ == pytest.approx(y.mean())


def test_stopping_early_is_less_accurate(solution) -> None:
    X, y = solution.make_data(100)
    differences = [
        solution.compare_solvers(X, y, n_iters=n)["max_coef_diff"] for n in (5, 20, 80)
    ]
    assert differences == sorted(differences, reverse=True)
    early = solution.compare_solvers(X, y, n_iters=5)
    assert early["gd_gradient"] > 1e-2 > 1e-8 > early["closed_gradient"]


def test_duplicate_columns_have_one_ridge_solution(solution) -> None:
    """X^T X is singular here, but the penalty makes the answer unique."""
    X, y = solution.make_data(50, n_features=2)
    result = solution.compare_solvers(X[:, [0, 0, 1]], y)
    assert result["closed"].coef_[0] == pytest.approx(result["closed"].coef_[1])
    assert result["max_coef_diff"] < 1e-8


def test_main_covers_both_sizes(solution) -> None:
    results = solution.main()
    assert {n_samples for n_samples, _ in results} == {100, 10_000}
    for n_samples in (100, 10_000):
        assert results[n_samples, 300]["max_coef_diff"] < 1e-8
        assert results[n_samples, 300]["closed_time"] > 0


def test_starter_shows_the_first_todo(starter) -> None:
    with pytest.raises(NotImplementedError, match="TODO 1"):
        starter.main()
