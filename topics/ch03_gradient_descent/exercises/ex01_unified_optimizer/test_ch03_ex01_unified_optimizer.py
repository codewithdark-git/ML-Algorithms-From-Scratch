"""Tests for Chapter 3, Exercise 1: Unified Optimizer."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_data(n_samples=120, n_features=3, seed=7)


@pytest.mark.parametrize("batch_size", [1, 16, None])
def test_matches_maintained_functions(solution, data, batch_size) -> None:
    X, y = data
    diff = solution.compare_with_maintained(X, y, batch_size, learning_rate=0.02, n_iters=5, seed=3)
    assert diff < 1e-10


def test_batch_descent_reaches_least_squares(solution, data) -> None:
    X, y = data
    w, cost = solution.gradient_descent(X, y, None, learning_rate=0.1, n_iters=500)
    np.testing.assert_allclose(w, solution.least_squares_weights(X, y), atol=1e-6)
    assert len(cost) == 500
    assert np.all(np.diff(cost) <= 1e-12)  # allow round-off once converged


def test_stochastic_variants_get_close_to_minimum(solution, data) -> None:
    X, y = data
    w_star = solution.least_squares_weights(X, y)
    for batch_size, lr in [(1, 0.01), (8, 0.05)]:
        w, _ = solution.gradient_descent(
            X, y, batch_size, learning_rate=lr, n_iters=40, random_state=0
        )
        assert np.linalg.norm(w - w_star) < 0.1


def test_batch_size_at_least_n_is_batch_descent(solution, data) -> None:
    X, y = data
    n = len(y)
    w_none, c_none = solution.gradient_descent(X, y, None, n_iters=10)
    for batch_size in (n, n + 50):
        w, c = solution.gradient_descent(X, y, batch_size, n_iters=10, random_state=1)
        np.testing.assert_allclose(w, w_none, rtol=0, atol=1e-10)
        np.testing.assert_allclose(c, c_none)


def test_row_order_does_not_change_the_full_batch_result(solution, data) -> None:
    X, y = data
    n = len(y)
    shuffled, _ = solution.gradient_descent(X, y, n, n_iters=50, random_state=1)
    in_order, _ = solution.gradient_descent(X, y, n, n_iters=50, shuffle=False)
    np.testing.assert_allclose(shuffled, in_order, rtol=0, atol=1e-10)
    # With one example per update the order does matter.
    sgd, _ = solution.gradient_descent(X, y, 1, n_iters=1, random_state=1)
    sgd_in_order, _ = solution.gradient_descent(X, y, 1, n_iters=1, shuffle=False)
    assert np.max(np.abs(sgd - sgd_in_order)) > 1e-4


def test_invalid_batch_size_is_rejected(solution, data) -> None:
    X, y = data
    with pytest.raises(ValueError, match="batch_size"):
        solution.gradient_descent(X, y, 0)


def test_first_batch_cost_is_cost_at_zero_weights(solution, data) -> None:
    X, y = data
    _, cost = solution.gradient_descent(X, y, None, n_iters=1)
    assert cost[0] == pytest.approx(np.mean(y**2) / 2)


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    X, y = starter.make_data(n_samples=20)
    assert X.shape == (20, 3)


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "max diff" in capsys.readouterr().out
