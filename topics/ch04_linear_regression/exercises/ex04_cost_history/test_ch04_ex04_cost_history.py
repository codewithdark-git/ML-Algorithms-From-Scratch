"""Tests for Chapter 4, Exercise 4: Cost History."""

from pathlib import Path

import numpy as np
import pytest

import ml_from_scratch


@pytest.fixture(scope="module")
def data(solution):
    return solution.make_data()


def test_fit_returns_self_and_stores_one_cost_per_iteration(solution, data) -> None:
    model = solution.LinearRegression(learning_rate=0.1, n_iters=25)
    assert model.fit(*data) is model
    assert isinstance(model.cost_history_, list)
    assert len(model.cost_history_) == 25


def test_history_matches_the_maintained_class_shifted_by_one(solution, data) -> None:
    X, y = data
    ours = solution.LinearRegression(learning_rate=0.1, n_iters=50).fit(X, y)
    reference = ml_from_scratch.LinearRegression(learning_rate=0.1, n_iters=50).fit(X, y)
    np.testing.assert_allclose(ours.cost_history_[1:], reference.cost_history_[:-1], rtol=1e-12)
    np.testing.assert_allclose(ours.weights, reference.weights_, rtol=1e-12)
    np.testing.assert_allclose(ours.predict(X), reference.predict(X), rtol=1e-12)
    # The first entry is the cost of predicting zero for every house.
    assert ours.cost_history_[0] == pytest.approx(np.mean(y**2) / 2)


@pytest.mark.parametrize("learning_rate", [0.01, 0.1, 1.0])
def test_cost_falls_monotonically_at_a_stable_rate(solution, data, learning_rate) -> None:
    model = solution.LinearRegression(learning_rate=learning_rate, n_iters=500).fit(*data)
    assert solution.increases(model.cost_history_) == []
    assert model.cost_history_[-1] < 0.01 * model.cost_history_[0]


def test_a_falling_curve_need_not_have_converged(solution, data) -> None:
    """The last costs in the README: 3.677e8 at rate 0.01 against a minimum of 3.630e8."""
    last = [
        solution.LinearRegression(learning_rate=lr, n_iters=500).fit(*data).cost_history_[-1]
        for lr in (0.01, 1.0)
    ]
    np.testing.assert_allclose(last, [3.677e8, 3.630e8], rtol=1e-3)


def test_cost_rises_at_every_step_above_the_limit(solution, data) -> None:
    model = solution.LinearRegression(learning_rate=2.05, n_iters=20).fit(*data)
    assert solution.increases(model.cost_history_) == list(range(1, 20))


def test_refitting_starts_a_new_history(solution, data) -> None:
    model = solution.LinearRegression(learning_rate=0.1, n_iters=10)
    first = model.fit(*data).cost_history_
    second = model.fit(*data).cost_history_
    assert first == second
    assert len(second) == 10


def test_no_intercept_gives_zero_intercept(solution, data) -> None:
    X, y = data
    model = solution.LinearRegression(0.1, 200, fit_intercept=False).fit(X, y)
    assert model.intercept_ == 0.0
    assert model.coef_[0] == pytest.approx(X.ravel() @ y / (X.ravel() @ X.ravel()))


def test_increases_reports_the_later_index(solution) -> None:
    assert solution.increases([3.0, 2.0, 2.5, 1.0, 1.0]) == [2]


def test_starter_trains_but_has_no_history_yet(starter, capsys) -> None:
    starter.main()
    out = capsys.readouterr().out
    assert "Trained: intercept 432,076" in out
    assert "TODO" in out


@pytest.mark.slow
def test_main_runs_end_to_end(solution, capsys) -> None:
    solution.main()
    assert "monotonic" in capsys.readouterr().out
    assert Path(solution.FIGURE_PATH).is_file()
