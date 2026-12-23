"""Tests for Chapter 3, Exercise 2: Effect of Shuffling."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def sorted_data(solution):
    return solution.make_sorted_data(n_samples=500, seed=1)


@pytest.fixture(scope="module")
def curves(solution, sorted_data):
    X, y = sorted_data
    return solution.sgd_cost_curves(X, y, learning_rate=0.05, n_epochs=5, seed=0)


def test_data_is_sorted_and_rows_stay_paired(solution, sorted_data) -> None:
    X, y = sorted_data
    assert np.all(np.diff(y) >= 0)
    # Each row still satisfies its own linear relation up to the noise level.
    residual = y - (1.0 + X @ np.array([2.0, -1.0]))
    assert np.std(residual) < 0.7


def test_full_cost_by_hand(solution) -> None:
    # Predictions 1 and 3 against 0 and 0: (1 + 9) / (2 * 2) = 2.5.
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert solution.full_cost(np.array([1.0, 2.0, 5.0]), X, np.zeros(2)) == pytest.approx(2.5)


def test_sorted_order_gives_much_worse_full_cost(solution, sorted_data, curves) -> None:
    X, y = sorted_data
    j_star = solution.optimal_cost(X, y)
    shuffled = curves["shuffled"]["full"][-1]
    unshuffled = curves["sorted"]["full"][-1]
    assert shuffled < 1.3 * j_star
    assert unshuffled > 2.0 * shuffled


@pytest.mark.parametrize("n_samples", [200, 500])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_effect_is_not_one_lucky_seed(solution, n_samples, seed) -> None:
    X, y = solution.make_sorted_data(n_samples=n_samples, seed=seed)
    j_star = solution.optimal_cost(X, y)
    c = solution.sgd_cost_curves(X, y, learning_rate=0.05, n_epochs=5, seed=0)
    # Mean excess over the least-squares cost; the ratio is above 25 for these seeds.
    excess = {name: np.mean(run["full"]) - j_star for name, run in c.items()}
    assert excess["shuffled"] > 0
    assert excess["sorted"] > 10 * excess["shuffled"]


def test_running_cost_hides_the_problem(curves) -> None:
    # The cost reported during a sorted epoch understates the full-data cost.
    assert curves["sorted"]["running"][-1] < 0.5 * curves["sorted"]["full"][-1]


def test_full_curve_ends_at_final_weights(solution, sorted_data, curves) -> None:
    X, y = sorted_data
    for c in curves.values():
        assert c["full"][-1] == pytest.approx(solution.full_cost(c["weights"], X, y), rel=1e-12)
        assert len(c["full"]) == len(c["running"]) == 5


def test_figure_is_written(solution, curves) -> None:
    path = solution.plot_cost_curves(curves, j_star=0.1)
    assert Path(path).is_file()


def test_starter_is_importable(starter) -> None:
    assert starter.__doc__
    X, y = starter.make_sorted_data(n_samples=30)
    assert np.all(np.diff(y) >= 0)


@pytest.mark.slow
def test_main_runs_end_to_end(solution) -> None:
    solution.main()
    assert Path(solution.FIGURE_PATH).is_file()
